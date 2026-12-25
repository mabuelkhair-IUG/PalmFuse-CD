# ---------- reliability statistics + PalmFuse v1 ----------
def _grad_mag(x):
    kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device).view(1, 1, 3, 3)
    return (F.conv2d(x, kx, padding=1).abs() + F.conv2d(x, kx.transpose(2, 3), padding=1).abs()).mean((1, 2, 3))

def rel_stats(x):
    B, _, H, W = x.shape
    win = torch.hann_window(H, device=x.device)[:, None] * torch.hann_window(W, device=x.device)[None, :]
    Fq = torch.fft.fftshift(torch.fft.fft2(x * win), dim=(-2, -1))
    mag, ph = Fq.abs()[:, 0], torch.angle(Fq)[:, 0]
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device) - H // 2, torch.arange(W, device=x.device) - W // 2, indexing="ij")
    r = torch.sqrt(yy.float() ** 2 + xx.float() ** 2) / (H / 2)
    mid, hi = ((r > 0.1) & (r <= 0.4)).float(), (r > 0.4).float()
    e = mag ** 2; tot = e.sum((1, 2)) + 1e-8
    flat = torch.exp((torch.log(mag + 1e-6) * mid).sum((1, 2)) / mid.sum()) / ((mag * mid).sum((1, 2)) / mid.sum() + 1e-8)
    def coh(d):
        w = mag * mag.roll(-1, dims=d)
        return torch.abs((w * torch.exp(1j * (ph.roll(-1, dims=d) - ph))).sum((1, 2))) / (w.sum((1, 2)) + 1e-8)
    return torch.stack([(e * mid).sum((1, 2)) / tot, (e * hi).sum((1, 2)) / tot, flat, coh(1), coh(2), _grad_mag(x)], 1)

class PalmFuse(nn.Module):
    def __init__(self, n_cls, emb=128, T=1.0):
        super().__init__()
        self.sp, self.mg, self.ph = SpatialNet(emb), FreqNet("mag", emb), FreqNet("phase", emb)
        self.heads = nn.ModuleList([CosFace(emb, n_cls) for _ in range(4)])
        self.bn = nn.BatchNorm1d(9, affine=False)
        self.gate = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 3))
        self.T = T
    def _gate(self, x, zs):
        with torch.autocast("cuda", enabled=False):
            z = [t.float().detach() for t in zs]
            agree = torch.stack([(z[0] * z[1]).sum(1), (z[0] * z[2]).sum(1), (z[1] * z[2]).sum(1)], 1)
            return F.softmax(self.gate(self.bn(torch.cat([rel_stats(x.float()), agree], 1))), dim=1)
    def _fuse(self, zs, w):
        return F.normalize(sum(w[:, i:i + 1] * zs[i].float() for i in range(3)), dim=1)
    def forward(self, x, return_w=False):
        zs = [self.sp(x), self.mg(x), self.ph(x)]; w = self._gate(x, zs)
        z = self._fuse(zs, w)
        return (z, w) if return_w else z
    def loss(self, x, y, lam=1.0):
        zs = [self.sp(x), self.mg(x), self.ph(x)]; w = self._gate(x, zs)
        ls = [F.cross_entropy(self.heads[i](zs[i].float(), y), y, reduction="none") for i in range(3)]
        lf = F.cross_entropy(self.heads[3](self._fuse(zs, w), y), y)
        tgt = F.softmax(-torch.stack(ls, 1).detach() / self.T, dim=1)
        kl = F.kl_div(torch.log(w + 1e-8), tgt, reduction="batchmean")
        return sum(l.mean() for l in ls) + lf + lam * kl

class PalmFuseU(PalmFuse):
    def _gate(self, x, zs): return torch.full((x.shape[0], 3), 1 / 3, device=x.device)

class SpatialL(nn.Module):
    def __init__(self, n_cls):
        super().__init__(); self.sp = SpatialNet(); self.head = CosFace(128, n_cls)
    def forward(self, x): return self.sp(x)
    def loss(self, x, y): return F.cross_entropy(self.head(self.sp(x).float(), y), y)

# ---------- acquisition-shift simulation + training ----------
def degrade(x):
    B = x.shape[0]; c = B // 2; d = (B - c) // 3; out = x.clone()
    s = float(np.random.uniform(0.8, 2.5)); k = int(2 * round(3 * s) + 1)
    ax = torch.arange(k, device=x.device).float() - k // 2
    g = torch.exp(-ax ** 2 / (2 * s * s)); g = g / g.sum()
    out[c:c + d] = F.conv2d(F.pad(x[c:c + d], (k // 2,) * 4, mode="reflect"), (g[:, None] * g[None, :])[None, None])
    out[c + d:c + 2 * d] = x[c + d:c + 2 * d] + torch.randn_like(x[c + d:c + 2 * d]) * float(np.random.uniform(0.2, 0.8))
    a = x[c + 2 * d:]
    if len(a):
        Fa, Fb = torch.fft.fft2(a), torch.fft.fft2(a[torch.randperm(len(a), device=x.device)])
        lam = float(np.random.uniform(0.3, 1.0))
        out[c + 2 * d:] = torch.fft.ifft2(((1 - lam) * Fa.abs() + lam * Fb.abs()) * torch.exp(1j * torch.angle(Fa))).real
    return (out - out.mean((1, 2, 3), keepdim=True)) / (out.std((1, 2, 3), keepdim=True) + 1e-6)

def train_gen(make_net, tr_ds, va_ds, epochs, ckpt, aug=True, bs=64, lr=1e-3):
    net = make_net(len(tr_ds.lab)).to(device)
    ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, drop_last=True)
    op = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=5e-4)
    sc = torch.optim.lr_scheduler.OneCycleLR(op, max_lr=lr, total_steps=epochs * len(ld))
    gs = torch.amp.GradScaler(); best = 0
    for ep in range(1, epochs + 1):
        net.train()
        for x, y in ld:
            x, y = x.to(device), y.to(device)
            if aug: x = degrade(x)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = net.loss(x, y)
            op.zero_grad(set_to_none=True)
            gs.scale(loss).backward(); gs.step(op); gs.update(); sc.step()
        if ep % 10 == 0:
            zv, yv = embed(net, va_ds); a, _ = fewshot(zv, yv, k=5, episodes=300)
            if a > best: best = a; torch.save(net.state_dict(), ckpt)
    net.load_state_dict(torch.load(ckpt)); print(f"   best val 5-shot: {best:.1f}%")
    return net

@torch.no_grad()
def embed_expert(net, ds, which):
    net.eval(); mod = [net.sp, net.mg, net.ph][which]; zs, ys = [], []
    for x, y in DataLoader(ds, batch_size=128):
        with torch.autocast("cuda", dtype=torch.float16):
            z = mod(x.to(device))
        zs.append(z.float().cpu()); ys.append(y)
    return torch.cat(zs), torch.cat(ys)

@torch.no_grad()
def gate_stats(net, ds):
    net.eval(); ws = []
    for x, _ in DataLoader(ds, batch_size=128):
        with torch.autocast("cuda", dtype=torch.float16):
            ws.append(net(x.to(device), return_w=True)[1].float().cpu())
    w = torch.cat(ws); return w.mean(0).numpy(), w.std(0).numpy()

# ---------- v2: local experts (log-Gabor via FFT) ----------
def make_bank(H, n_orient=4, wavelengths=(6, 12), sigma_f=0.55, ang_k=1.3):
    fy = torch.fft.fftfreq(H)[:, None].expand(H, H); fx = torch.fft.fftfreq(H)[None, :].expand(H, H)
    rad = torch.sqrt(fx ** 2 + fy ** 2); rad[0, 0] = 1.0
    theta = torch.atan2(fy, fx); bank = []
    for lam in wavelengths:
        f0 = 1.0 / lam
        radial = torch.exp(-(torch.log(rad / f0) ** 2) / (2 * np.log(sigma_f) ** 2)); radial[0, 0] = 0
        for o in range(n_orient):
            t0 = np.pi * o / n_orient
            d = torch.atan2(torch.sin(theta - t0), torch.cos(theta - t0))
            bank.append(radial * torch.exp(-(d ** 2) / (2 * (np.pi / n_orient / ang_k) ** 2)))
    return torch.stack(bank)

class LocalSpecFront(nn.Module):
    def __init__(self, mode, H=112):
        super().__init__(); self.mode = mode
        self.register_buffer("bank", make_bank(H))
        self.out_ch = self.bank.shape[0] * (1 if mode == "mag" else 2)
    def forward(self, x):
        r = torch.fft.ifft2(torch.fft.fft2(x) * self.bank[None])
        A = r.abs(); Am = A.mean((-2, -1), keepdim=True) + 1e-6
        if self.mode == "mag":
            return torch.log1p(A / Am)
        u = r / (A + 1e-6); conf = A / (A + 0.5 * Am)
        return torch.cat([u.real * conf, u.imag * conf], 1)

class LocalFreqNet(nn.Module):
    def __init__(self, mode, emb=128):
        super().__init__()
        self.front = LocalSpecFront(mode)
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(self.front.out_ch, 64, 3, 2, 1, bias=False)
        m.maxpool = nn.Identity(); m.fc = nn.Identity()
        self.body, self.proj = m, nn.Linear(512, emb)
    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            s = self.front(x.float())
        return F.normalize(self.proj(self.body(s)), dim=1)

class PalmFuse2(PalmFuse):
    def __init__(self, n_cls, emb=128, T=1.0):
        super().__init__(n_cls, emb, T)
        self.mg, self.ph = LocalFreqNet("mag", emb), LocalFreqNet("phase", emb)

class PalmFuse2U(PalmFuse2):
    def _gate(self, x, zs): return torch.full((x.shape[0], 3), 1 / 3, device=x.device)

# ---------- data ----------
data = {"11K": (tr11, va11, te11, 40), "THU": (tr_t, va_t, te_t, 100)}
all_ds = {"11K": PalmDS(s11, ROI_DIR / "11k"), "THU": PalmDS(sthu, ROI_DIR / "thu")}
print("models.py loaded")
