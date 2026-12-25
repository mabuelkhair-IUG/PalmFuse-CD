import copy
from sklearn.metrics import roc_curve

class LearnableGabor(nn.Module):
    def __init__(self, ksize=31, wavelengths=(6, 12), n_orient=4):
        super().__init__()
        th = [np.pi * o / n_orient for _ in wavelengths for o in range(n_orient)]
        lam = [float(l) for l in wavelengths for _ in range(n_orient)]
        self.theta = nn.Parameter(torch.tensor(th)); self.lam = nn.Parameter(torch.tensor(lam))
        self.sigma = nn.Parameter(0.56 * torch.tensor(lam)); self.gamma = nn.Parameter(torch.ones(len(th)))
        r = ksize // 2; self.ksize = ksize
        yy, xx = torch.meshgrid(torch.arange(-r, r + 1).float(), torch.arange(-r, r + 1).float(), indexing="ij")
        self.register_buffer("xx", xx); self.register_buffer("yy", yy)
        self.out_ch = len(th)
    def kernels(self):
        th, lam = self.theta[:, None, None], self.lam.abs()[:, None, None] + 1.0
        sg, gm = self.sigma.abs()[:, None, None] + 0.5, self.gamma.abs()[:, None, None] + 0.2
        x = self.xx[None] * torch.cos(th) + self.yy[None] * torch.sin(th)
        y = -self.xx[None] * torch.sin(th) + self.yy[None] * torch.cos(th)
        env = torch.exp(-(x ** 2 + (gm * y) ** 2) / (2 * sg ** 2)); c = 2 * np.pi * x / lam
        kr, ki = env * torch.cos(c), env * torch.sin(c)
        kr = kr - kr.mean((1, 2), keepdim=True)
        n = torch.sqrt((kr ** 2).sum((1, 2), keepdim=True) + (ki ** 2).sum((1, 2), keepdim=True)) + 1e-6
        return (kr / n)[:, None], (ki / n)[:, None]
    def forward(self, x):
        kr, ki = self.kernels(); p = self.ksize // 2
        A = torch.sqrt(F.conv2d(x, kr, padding=p) ** 2 + F.conv2d(x, ki, padding=p) ** 2 + 1e-8)
        return torch.log1p(A / (A.mean((-2, -1), keepdim=True) + 1e-6))

class LGNet(nn.Module):
    def __init__(self, emb=128):
        super().__init__()
        self.front = LearnableGabor()
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(self.front.out_ch, 64, 3, 2, 1, bias=False); m.maxpool = nn.Identity(); m.fc = nn.Identity()
        self.body, self.proj = m, nn.Linear(512, emb)
    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            s = self.front(x.float())
        return F.normalize(self.proj(self.body(s)), dim=1)

class PalmFuse2LG(nn.Module):
    def __init__(self, n_cls, emb=128):
        super().__init__()
        self.sp, self.mg = SpatialNet(emb), LGNet(emb)
        self.heads = nn.ModuleList([CosFace(emb, n_cls) for _ in range(3)])
    def forward(self, x): return F.normalize(self.sp(x).float() + self.mg(x).float(), dim=1)
    def loss(self, x, y):
        zs, zm = self.sp(x).float(), self.mg(x).float(); zf = F.normalize(zs + zm, dim=1)
        return sum(F.cross_entropy(h(z, y), y) for h, z in zip(self.heads, [zs, zm, zf]))

class PalmFuse2SS(nn.Module):
    def __init__(self, n_cls, emb=128):
        super().__init__()
        self.a, self.b = SpatialNet(emb), SpatialNet(emb)
        self.heads = nn.ModuleList([CosFace(emb, n_cls) for _ in range(3)])
    def forward(self, x): return F.normalize(self.a(x).float() + self.b(x).float(), dim=1)
    def loss(self, x, y):
        za, zb = self.a(x).float(), self.b(x).float(); zf = F.normalize(za + zb, dim=1)
        return sum(F.cross_entropy(h(z, y), y) for h, z in zip(self.heads, [za, zb, zf]))

def degrade_fact(x):
    out = x.clone(); n = len(x) // 2; a = x[:n]
    Fa, Fb = torch.fft.fft2(a), torch.fft.fft2(a[torch.randperm(n, device=x.device)])
    lam = float(np.random.uniform(0.0, 1.0))
    out[:n] = torch.fft.ifft2(((1 - lam) * Fa.abs() + lam * Fb.abs()) * torch.exp(1j * torch.angle(Fa))).real
    return (out - out.mean((1, 2, 3), keepdim=True)) / (out.std((1, 2, 3), keepdim=True) + 1e-6)

def train_gen(make_net, tr_ds, va_ds, epochs, ckpt, aug=True, bs=64, lr=1e-3):
    augf = degrade if aug is True else (aug if callable(aug) else None)
    net = make_net(len(tr_ds.lab)).to(device)
    ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, drop_last=True)
    op = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=5e-4)
    sc = torch.optim.lr_scheduler.OneCycleLR(op, max_lr=lr, total_steps=epochs * len(ld))
    gs = torch.amp.GradScaler(); best = 0
    for ep in range(1, epochs + 1):
        net.train()
        for x, y in ld:
            x, y = x.to(device), y.to(device)
            if augf: x = augf(x)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = net.loss(x, y)
            op.zero_grad(set_to_none=True)
            gs.scale(loss).backward(); gs.step(op); gs.update(); sc.step()
        if ep % 10 == 0:
            zv, yv = embed(net, va_ds); a, _ = fewshot(zv, yv, k=5, episodes=300)
            if a > best: best = a; torch.save(net.state_dict(), ckpt)
    net.load_state_dict(torch.load(ckpt)); print(f"   best val 5-shot: {best:.1f}%")
    return net

have = {t for _, _, t, _ in METHODS}
for entry, short_name in [(("Ensemble (spatial+spatial)", PalmFuse2SS, "pf2ss", True), "Ensemble\nS+S"),
                          (("Spatial + FACT-style amp-mix", SpatialL, "spfact", degrade_fact), "Spatial\n+FACT"),
                          (("PalmFuse (spatial+learnable Gabor)", PalmFuse2LG, "pf2lg", True), "PalmFuse\nS+LG")]:
    if entry[2] not in have: METHODS.append(entry); SHORT.append(short_name)

def adapt_bn(net, ds):
    net = copy.deepcopy(net)
    for m in net.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats(); m.momentum = None
    net.train()
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=128, shuffle=True):
            with torch.autocast("cuda", dtype=torch.float16):
                net(x.to(device))
    return net.eval()

def gp_split(y, seed=0):
    g = np.random.RandomState(seed); gal, pro = [], []
    for c in np.unique(y):
        idx = g.permutation(np.where(y == c)[0]); h = len(idx) // 2; gal += list(idx[:h]); pro += list(idx[h:])
    return np.array(gal), np.array(pro)

def eer_rank1(z, y):
    y = y.numpy(); gal, pro = gp_split(y); S = z[pro] @ z[gal].T; yp, yg = y[pro], y[gal]
    r1 = (torch.from_numpy(yg)[S.argmax(1)] == torch.from_numpy(yp)).float().mean().item() * 100
    fpr, tpr, _ = roc_curve((yp[:, None] == yg[None, :]).ravel(), S.numpy().ravel())
    fnr = 1 - tpr; i = np.nanargmin(np.abs(fnr - fpr)); return (fpr[i] + fnr[i]) / 2 * 100, r1

FE = SAVE / "results_final_eval.csv"
def final_eval(seeds):
    fe = pd.read_csv(FE) if FE.exists() else pd.DataFrame()
    for seed in seeds:
        for name, cls, tag, _ in METHODS:
            if len(fe) and ((fe.method == name) & (fe.seed == seed)).any(): continue
            if not all((SAVE / f"seed{seed}_{tag}_{s}.done").exists() for s in ("11K", "THU")): continue
            part = []
            for src in ("11K", "THU"):
                net = cls(len(data[src][0].lab)).to(device)
                net.load_state_dict(torch.load(SAVE / f"seed{seed}_{tag}_{src}.pt", map_location=device))
                for tgt in ("11K", "THU"):
                    cross = tgt != src; ds = all_ds[tgt] if cross else data[tgt][2]
                    for adapt in (("raw", "adabn") if cross else ("raw",)):
                        nt = adapt_bn(net, ds) if adapt == "adabn" else net
                        z, y = embed(nt, ds); e, r1 = eer_rank1(z, y)
                        part.append(dict(method=name, seed=seed, setting=f"{src}→{tgt}", adapt=adapt, EER=e, Rank1=r1,
                                         shot1=fewshot(z, y, 1, episodes=500)[0], shot5=fewshot(z, y, 5, episodes=500)[0]))
            fe = pd.concat([fe, pd.DataFrame(part)], ignore_index=True); fe.to_csv(FE, index=False); print("done:", seed, name)
    return fe

def final_tables(fe):
    order = [m for m, *_ in METHODS if m in set(fe.method)]; short = dict(zip([m for m, *_ in METHODS], SHORT))
    print("seeds per method:", fe.groupby("method").seed.nunique().to_dict())
    for metric in ("shot1", "shot5", "Rank1", "EER"):
        g = fe.groupby(["method", "adapt", "setting"])[metric].agg(["mean", "std"]).reset_index()
        g["cell"] = g["mean"].map("{:.1f}".format) + " ± " + g["std"].fillna(0).map("{:.1f}".format)
        t = g.pivot_table(index=["method", "adapt"], columns="setting", values="cell", aggfunc="first")
        t = t.reindex(columns=[s for s in ORDER if s in t.columns]).reindex(sorted(t.index, key=lambda i: (order.index(i[0]), i[1])))
        print(f"\n{metric}  (mean ± std over seeds)"); display(t)
        t.to_csv(FIG_DIR / f"table_final_{metric}.csv"); (FIG_DIR / f"table_final_{metric}.tex").write_text(t.to_latex())
    fig, axs = plt.subplots(2, 2, figsize=(14, 7))
    for r, metric in enumerate(("Rank1", "EER")):
        for c, s in enumerate(["11K→THU", "THU→11K"]):
            ax = axs[r, c]
            for j, adapt in enumerate(("raw", "adabn")):
                sub = fe[(fe.setting == s) & (fe.adapt == adapt)]; v = [sub[sub.method == m][metric] for m in order]
                ax.bar(np.arange(len(order)) + (j - 0.5) * 0.4, [x.mean() for x in v], 0.4, yerr=[x.std() for x in v], capsize=2, label=adapt)
            ax.set_xticks(range(len(order))); ax.set_xticklabels([short[m] for m in order], fontsize=6); ax.set_title(f"{s}: {metric} (%)")
    axs[0, 0].legend(frameon=False); plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_final_eval.pdf"); plt.savefig(FIG_DIR / "fig_final_eval.png", dpi=300); plt.show()
print("extras.py loaded | methods:", [t for _, _, t, _ in METHODS])
