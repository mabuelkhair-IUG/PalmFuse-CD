import random

class PalmFuse2SM(nn.Module):          # two experts: spatial + local Gabor amplitude (no phase)
    def __init__(self, n_cls, emb=128):
        super().__init__()
        self.sp, self.mg = SpatialNet(emb), LocalFreqNet("mag", emb)
        self.heads = nn.ModuleList([CosFace(emb, n_cls) for _ in range(3)])
    def forward(self, x):
        return F.normalize(self.sp(x).float() + self.mg(x).float(), dim=1)
    def loss(self, x, y):
        zs, zm = self.sp(x).float(), self.mg(x).float()
        zf = F.normalize(zs + zm, dim=1)
        return sum(F.cross_entropy(h(z, y), y) for h, z in zip(self.heads, [zs, zm, zf]))

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

METHODS = [("Spatial-only", SpatialL, "sp", False),
           ("Spatial + degradation", SpatialL, "spdeg", True),
           ("PalmFuse (spatial+amplitude)", PalmFuse2SM, "pf2sm", True),
           ("PalmFuse (spatial+amplitude+phase)", PalmFuse2U, "pf2u", True)]
SHORT = ["Spatial", "Spatial\n+deg.", "PalmFuse\nS+A", "PalmFuse\nS+A+P"]
SEEDS_CSV = SAVE / "results_seeds.csv"

def run_seed(seed):
    rows = []
    for name, cls, tag, aug in METHODS:
        for src in ("11K", "THU"):
            ck = SAVE / f"seed{seed}_{tag}_{src}.pt"; done = SAVE / f"seed{seed}_{tag}_{src}.done"
            if not done.exists():
                print(f"[seed {seed}] {name}: training on {src}")
                set_seed(seed * 100 + (0 if src == "11K" else 1))
                tr, va, _, ep = data[src]
                train_gen(cls, tr, va, ep, ck, aug=aug); done.touch()
            net = cls(len(data[src][0].lab)).to(device); net.load_state_dict(torch.load(ck, map_location=device))
            for tgt in ("11K", "THU"):
                ds = data[tgt][2] if tgt == src else all_ds[tgt]      # in-domain: test split | cross-dataset: all target palms
                z, y = embed(net, ds)
                for k in (1, 3, 5):
                    rows.append(dict(method=name, seed=seed, setting=f"{src}→{tgt}", shot=k, acc=fewshot(z, y, k)[0]))
    new = pd.DataFrame(rows)
    old = pd.read_csv(SEEDS_CSV) if SEEDS_CSV.exists() else pd.DataFrame(columns=new.columns)
    pd.concat([old[old.seed != seed], new], ignore_index=True).to_csv(SEEDS_CSV, index=False)

def seeds_report():
    df = pd.read_csv(SEEDS_CSV)
    print("seeds per method:", df.groupby("method").seed.nunique().to_dict())
    g = df.groupby(["method", "setting", "shot"]).acc.agg(["mean", "std"]).reset_index()
    g["cell"] = g["mean"].map("{:.1f}".format) + " ± " + g["std"].fillna(0).map("{:.1f}".format)
    tab = g.pivot_table(index="method", columns=["setting", "shot"], values="cell", aggfunc="first").reindex([m for m, *_ in METHODS])
    tab = tab.reindex(columns=[s for s in ORDER if s in tab.columns.get_level_values(0)], level=0)
    display(tab); tab.to_csv(FIG_DIR / "table_seeds.csv"); (FIG_DIR / "table_seeds.tex").write_text(tab.to_latex())

    p = df[df.shot == 5].pivot_table(index=["setting", "seed"], columns="method", values="acc")
    full, sa, sd = "PalmFuse (spatial+amplitude+phase)", "PalmFuse (spatial+amplitude)", "Spatial + degradation"
    out = {}
    for a_, b_ in [(full, sd), (sa, sd), (full, sa)]:
        d = (p[a_] - p[b_]).groupby("setting").agg(["mean", "std"]).round(2)
        out[f"{a_} − {b_}"] = d["mean"].astype(str) + " ± " + d["std"].fillna(0).astype(str)
    dd = pd.DataFrame(out).reindex([s for s in ORDER if s in p.index.get_level_values(0)])
    display(dd.T); dd.T.to_csv(FIG_DIR / "table_seeds_paired_diff.csv")

    a = df[df.shot == 5]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, s in zip(axs, ORDER):
        sub = a[a.setting == s]
        for i, (m, *_) in enumerate(METHODS):
            v = sub[sub.method == m].acc.values
            ax.bar(i, v.mean(), yerr=(v.std(ddof=1) if len(v) > 1 else 0), capsize=3, color=f"C{i}")
            ax.scatter([i] * len(v), v, c="k", s=10, zorder=3)
        ax.set_xticks(range(len(METHODS))); ax.set_xticklabels(SHORT, fontsize=7)
        ax.set_title(s); ax.set_ylim(sub.acc.min() - 8, min(100, sub.acc.max() + 4))
    axs[0].set_ylabel("5-shot accuracy (%)"); plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_seeds.pdf"); plt.savefig(FIG_DIR / "fig_seeds.png", dpi=300); plt.show()

print("seeds.py loaded")
