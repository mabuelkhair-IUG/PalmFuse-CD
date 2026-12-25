import os, zipfile
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
import matplotlib.pyplot as plt
from IPython.display import display
from torch.utils.data import Dataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"
SAVE = Path("/content/drive/MyDrive/palmfuse")
ROI_DIR = Path("/content/data/roi")
if not (ROI_DIR / "split_11k.csv").exists():
    ROI_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SAVE / "roi_backup.zip") as f: f.extractall(ROI_DIR)

s11 = pd.read_csv(ROI_DIR / "split_11k.csv"); sthu = pd.read_csv(ROI_DIR / "split_thu.csv")

class PalmDS(Dataset):
    def __init__(self, df, img_dir, train=False, size=112):
        self.df = df.reset_index(drop=True)
        self.lab = {l: i for i, l in enumerate(sorted(self.df.palm_id.unique()))}
        self.y = torch.tensor([self.lab[l] for l in self.df.palm_id])
        imgs = [cv2.imread(str(Path(img_dir) / f"{n}.png"), cv2.IMREAD_GRAYSCALE) for n in self.df["name"]]
        self.x = torch.from_numpy(np.stack(imgs)).unsqueeze(1)
        self.train, self.size = train, size
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = self.x[i].float() / 255.0
        s, H = self.size, x.shape[-1]
        if self.train:
            t, l = np.random.randint(0, H - s + 1, 2)
            x = x[:, t:t + s, l:l + s]
            x = (x - 0.5) * np.random.uniform(0.8, 1.2) + 0.5 + np.random.uniform(-0.1, 0.1)
        else:
            o = (H - s) // 2
            x = x[:, o:o + s, o:o + s]
        return (x - x.mean()) / (x.std() + 1e-6), self.y[i]

def make_sets(df, folder):
    d = ROI_DIR / folder
    return (PalmDS(df[df.split == "train"], d, train=True), PalmDS(df[df.split == "val"], d), PalmDS(df[df.split == "test"], d))
tr11, va11, te11 = make_sets(s11, "11k")
tr_t, va_t, te_t = make_sets(sthu, "thu")

class SpatialNet(nn.Module):
    def __init__(self, emb=128):
        super().__init__()
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(1, 64, 3, 2, 1, bias=False); m.maxpool = nn.Identity(); m.fc = nn.Identity()
        self.body, self.proj = m, nn.Linear(512, emb)
    def forward(self, x): return F.normalize(self.proj(self.body(x)), dim=1)

class SpecFront(nn.Module):
    def __init__(self, mode): super().__init__(); self.mode = mode
    def forward(self, x):
        H, W = x.shape[-2:]
        win = torch.hann_window(H, device=x.device)[:, None] * torch.hann_window(W, device=x.device)[None, :]
        Fq = torch.fft.fftshift(torch.fft.fft2(x * win), dim=(-2, -1))
        ch = []
        if self.mode in ("mag", "both"):
            m = torch.log1p(Fq.abs())
            ch.append((m - m.mean((-2, -1), keepdim=True)) / (m.std((-2, -1), keepdim=True) + 1e-6))
        if self.mode in ("phase", "both"):
            ph = torch.angle(Fq); ch += [torch.cos(ph), torch.sin(ph)]
        return torch.cat(ch, 1)

class FreqNet(nn.Module):
    def __init__(self, mode, emb=128):
        super().__init__()
        self.front = SpecFront(mode)
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d({"mag": 1, "phase": 2, "both": 3}[mode], 64, 3, 2, 1, bias=False)
        m.maxpool = nn.Identity(); m.fc = nn.Identity()
        self.body, self.proj = m, nn.Linear(512, emb)
    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            s = self.front(x.float())
        return F.normalize(self.proj(self.body(s)), dim=1)

class CosFace(nn.Module):
    def __init__(self, emb, n_cls, s=30.0, m=0.2):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_cls, emb) * 0.01); self.s, self.m = s, m
    def forward(self, z, y):
        cos = z @ F.normalize(self.W, dim=1).t()
        return self.s * (cos - self.m * F.one_hot(y, cos.size(1)))

@torch.no_grad()
def embed(net, ds):
    net.eval(); zs, ys = [], []
    for x, y in DataLoader(ds, batch_size=128):
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(x.to(device))
        zs.append(z.float().cpu()); ys.append(y)
    return torch.cat(zs), torch.cat(ys)

def fewshot(z, y, k, n_way=20, episodes=1000, seed=0):
    g = np.random.RandomState(seed); yn = y.numpy()
    idx = {c: np.where(yn == c)[0] for c in np.unique(yn)}; classes = list(idx); accs = []
    for _ in range(episodes):
        cs = g.choice(classes, min(n_way, len(classes)), replace=False)
        protos, qs, ql = [], [], []
        for j, c in enumerate(cs):
            sel = g.choice(idx[c], k + 1, replace=False)
            protos.append(F.normalize(z[sel[:k]].mean(0), dim=0)); qs.append(z[sel[k]]); ql.append(j)
        pred = (torch.stack(qs) @ torch.stack(protos).t()).argmax(1)
        accs.append((pred == torch.tensor(ql)).float().mean().item())
    a = np.array(accs)
    return a.mean() * 100, 1.96 * a.std() / np.sqrt(len(a)) * 100

def train_model(make_net, tr_ds, va_ds, epochs, ckpt, bs=64, lr=1e-3):
    net = make_net().to(device); hd = CosFace(128, len(tr_ds.lab)).to(device)
    ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, drop_last=True)
    op = torch.optim.AdamW(list(net.parameters()) + list(hd.parameters()), lr=lr, weight_decay=5e-4)
    sc = torch.optim.lr_scheduler.OneCycleLR(op, max_lr=lr, total_steps=epochs * len(ld))
    gs = torch.amp.GradScaler(); best = 0
    for ep in range(1, epochs + 1):
        net.train(); hd.train()
        for x, y in ld:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(hd(net(x), y), y)
            op.zero_grad(set_to_none=True)
            gs.scale(loss).backward(); gs.step(op); gs.update(); sc.step()
        if ep % 10 == 0:
            zv, yv = embed(net, va_ds); a, _ = fewshot(zv, yv, k=5, episodes=300)
            if a > best: best = a; torch.save(net.state_dict(), ckpt)
    net.load_state_dict(torch.load(ckpt)); print(f"   best val 5-shot: {best:.1f}%")
    return net

# ---------- results and figures (saved to Drive) ----------
RES_CSV = SAVE / "results.csv"; FIG_DIR = SAVE / "figs"; FIG_DIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
ORDER = ["11K→11K", "THU→THU", "11K→THU", "THU→11K"]

def log_result(method, setting, accs):
    cols = ["method", "setting", "shot", "acc", "ci"]
    df = pd.read_csv(RES_CSV) if RES_CSV.exists() else pd.DataFrame(columns=cols)
    df = df[~((df.method == method) & (df.setting == setting))]
    new = pd.DataFrame([dict(method=method, setting=setting, shot=k, acc=m, ci=c) for k, (m, c) in accs.items()])
    pd.concat([df, new], ignore_index=True).to_csv(RES_CSV, index=False)

def eval_and_log(net, ds, method, setting):
    z, y = embed(net, ds)
    out = {k: fewshot(z, y, k) for k in (1, 3, 5)}
    log_result(method, setting, out); return out

if not RES_CSV.exists():      # spatial-only baseline numbers from the first development runs
    base = {"11K→11K": [(87.9, .4), (96.0, .3), (97.2, .2)], "11K→THU": [(42.7, .6), (53.4, .6), (55.7, .6)],
            "THU→THU": [(55.2, .6), (72.2, .6), (76.8, .6)], "THU→11K": [(59.7, .7), (70.6, .6), (73.4, .6)]}
    for s, v in base.items(): log_result("Spatial-only", s, dict(zip((1, 3, 5), v)))

def report():
    df = pd.read_csv(RES_CSV)
    settings = [s for s in ORDER if s in set(df.setting)]; methods = list(dict.fromkeys(df.method))
    df["cell"] = df.acc.map("{:.1f}".format) + " ± " + df.ci.map("{:.1f}".format)
    t = df.pivot_table(index="method", columns=["setting", "shot"], values="cell", aggfunc="first")
    t = t.reindex(columns=[s for s in ORDER if s in t.columns.get_level_values(0)], level=0)
    display(t); t.to_csv(FIG_DIR / "table_results.csv"); (FIG_DIR / "table_results.tex").write_text(t.to_latex())
    fig, axs = plt.subplots(1, len(settings), figsize=(3.4 * len(settings), 3.8), sharey=True, squeeze=False)
    for ax, s in zip(axs[0], settings):
        for m in methods:
            d = df[(df.setting == s) & (df.method == m)].sort_values("shot")
            if len(d): ax.errorbar(d.shot, d.acc, yerr=d.ci, marker="o", capsize=3, label=m)
        ax.set_title(s); ax.set_xticks([1, 3, 5]); ax.set_xlabel("shots per identity"); ax.set_ylim(0, 100)
    axs[0][0].set_ylabel("Accuracy (%)")
    h = {}
    for a in axs[0]:
        for hh, l in zip(*a.get_legend_handles_labels()): h[l] = hh
    fig.legend(h.values(), h.keys(), loc="lower center", ncol=min(len(h), 3), frameon=False, fontsize=8)
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    plt.savefig(FIG_DIR / "fig_curves.pdf"); plt.savefig(FIG_DIR / "fig_curves.png", dpi=300); plt.show()
    d5 = df[df.shot == 5]; w = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(2 * len(settings) + 3, 3.6))
    for i, m in enumerate(methods):
        dm = d5[d5.method == m].set_index("setting").reindex(settings)
        ax.bar(np.arange(len(settings)) + i * w, dm.acc, w, yerr=dm.ci, capsize=2, label=m)
    ax.set_xticks(np.arange(len(settings)) + w * (len(methods) - 1) / 2); ax.set_xticklabels(settings)
    ax.set_ylabel("5-shot accuracy (%)"); ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_methods_5shot.pdf", bbox_inches="tight"); plt.savefig(FIG_DIR / "fig_methods_5shot.png", dpi=300, bbox_inches="tight"); plt.show()

def spec_figure(imgs, names, fname):
    fig, axs = plt.subplots(len(imgs), 5, figsize=(11, 2.4 * len(imgs)), squeeze=False)
    titles = ["ROI", "log-magnitude", "phase", "phase-only recon.", "magnitude-only recon."]
    for r, (im, nm) in enumerate(zip(imgs, names)):
        x = torch.from_numpy(im).float() / 255; x = (x - x.mean()) / (x.std() + 1e-6)
        Fq = torch.fft.fft2(x); mag, ph = Fq.abs(), torch.angle(Fq)
        views = [(x, "gray"), (torch.log1p(torch.fft.fftshift(mag)), "magma"), (torch.fft.fftshift(ph), "twilight"),
                 (torch.fft.ifft2(torch.exp(1j * ph)).real, "gray"), (torch.fft.fftshift(torch.fft.ifft2(mag).real), "gray")]
        for c, (v, cm) in enumerate(views):
            axs[r, c].imshow(v.numpy(), cmap=cm); axs[r, c].axis("off")
            if r == 0: axs[r, c].set_title(titles[c], fontsize=9)
        axs[r, 0].text(-0.05, 0.5, nm, transform=axs[r, 0].transAxes, rotation=90, va="center", ha="right")
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{fname}.pdf"); plt.savefig(FIG_DIR / f"{fname}.png", dpi=300); plt.show()

print("setup OK | device:", device, "| 11K train/val/test:", len(tr11), len(va11), len(te11),
      "| THU train/val/test:", len(tr_t), len(va_t), len(te_t))
