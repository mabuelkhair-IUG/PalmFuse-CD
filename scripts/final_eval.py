# Final model ("Ours") and the 5-seed comparison with paired t-tests.
# Run in Colab AFTER code/boot.py (it needs PalmFuse2SM, SpatialL, CCNetL, CompNetL,
# adapt_bn, embed, fewshot, eer_rank1, data, all_ds, all_f, te_f, SAVE, ...).
#
#   exec(open("scripts/final_eval.py").read())
#   fe = eval_5seeds(seeds=(1, 2, 3, 4, 5))
#   paired_tests(fe)
#
# Checkpoint names follow the Drive layout used in the paper:
#   seed{s}_{tag}_11K.pt / fx_seed{s}_{tag}_THU.pt   trained from scratch (THU = fixed crop)
#   pt_seed{s}_pf2sm_{src}.pt                        PalmFuse S+A with ImageNet init (used by "Ours")
#   bl_seed{s}_{ccnet|compnet}_{src}.pt              official baselines, our recipe
import torch, torchvision, numpy as np, pandas as pd
import torch.nn as nn, torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader


# ---------- generic expert: frozen ImageNet ResNet-18 ----------
class Generic(nn.Module):
    """Frozen ImageNet ResNet-18. Grey ROI copied to 3 channels, resized to 224, 512-d pooled feature."""
    def __init__(self):
        super().__init__()
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1"); m.fc = nn.Identity()
        self.m = m.eval()
        for p in self.m.parameters(): p.requires_grad = False
    def forward(self, x):
        x = F.interpolate(x.float(), size=224, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        return F.normalize(self.m(x), dim=1)

GEN = Generic().to(device)


def fuse(*zs):
    """Equal-weight fusion: L2-normalise each part, concatenate, L2-normalise.
    Cosine of the result = mean of the cosines of the parts."""
    return F.normalize(torch.cat([F.normalize(z.float(), dim=1) for z in zs], 1), dim=1)


# ---------- loading the trained models ----------
NETS = {  # key -> (class, checkpoint pattern per source)
    "sp":      (SpatialL,                     {"11K": "seed{s}_sp_11K.pt",       "THU": "fx_seed{s}_sp_THU.pt"}),
    "pf2sm":   (PalmFuse2SM,                  {"11K": "seed{s}_pf2sm_11K.pt",    "THU": "fx_seed{s}_pf2sm_THU.pt"}),
    "pf2sm_in": (lambda n: PT(PalmFuse2SM)(n), {"11K": "pt_seed{s}_pf2sm_11K.pt", "THU": "pt_seed{s}_pf2sm_THU.pt"}),
    "pf2ss":   (PalmFuse2SS,                  {"11K": "seed{s}_pf2ss_11K.pt",    "THU": "fx_seed{s}_pf2ss_THU.pt"}),
    "ccnet":   (CCNetL,                       {"11K": "bl_seed{s}_ccnet_11K.pt", "THU": "bl_seed{s}_ccnet_THU.pt"}),
    "compnet": (CompNetL,                     {"11K": "bl_seed{s}_compnet_11K.pt", "THU": "bl_seed{s}_compnet_THU.pt"}),
}

def ckname(key, seed, src): return NETS[key][1][src].format(s=seed)

def load_net(key, seed, src):
    cls = NETS[key][0]
    net = cls(len(SRC_DATA[src][0].lab)).to(device)
    net.load_state_dict(torch.load(ck(ckname(key, seed, src)), map_location=device))
    return net.eval()

# training sets as used for each source (THU = fixed crop)
SRC_DATA = {"11K": (data["11K"][0], data["11K"][1]), "THU": (tr_f, va_f)}
# evaluation sets: in-domain = test split, cross-dataset = all target palms
TEST = {"11K": data["11K"][2], "THU": te_f}
ALL = {"11K": all_ds["11K"], "THU": all_f}


# ---------- methods compared in the main table ----------
# each entry: list of (net key or "gen") whose embeddings are fused
METHODS_MAIN = {
    "Spatial-only":               ["sp"],
    "Spatial + generic":          ["sp", "gen"],
    "PalmFuse S+A (scratch)":     ["pf2sm"],
    "Ensemble (Spatial+Spatial)": ["pf2ss"],
    "Ours (final)":               ["pf2sm_in", "gen"],   # PalmFuse S+A with ImageNet init + frozen generic
    "CompNet":                    ["compnet"],
    "CCNet":                      ["ccnet"],
}

def embed_method(parts, seed, src, ds, cross):
    zs, y = [], None
    for p in parts:
        if p == "gen":
            z, y = embed(GEN, ds)                    # frozen: no AdaBN
        else:
            net = load_net(p, seed, src)
            has_bn = any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in net.modules())
            if cross and has_bn: net = adapt_bn(net, ds)   # AdaBN on unlabelled target images
            z, y = embed(net, ds)
        zs.append(z)
    return fuse(*zs), y


def eval_5seeds(seeds=(1, 2, 3, 4, 5), out=None):
    out = out or SAVE / "results_main_5seeds.csv"
    rows = []
    for seed in seeds:
        for name, parts in METHODS_MAIN.items():
            for src in ("11K", "THU"):
                for tgt in ("11K", "THU"):
                    cross = src != tgt
                    ds = ALL[tgt] if cross else TEST[tgt]
                    z, y = embed_method(parts, seed, src, ds, cross)
                    e, r1 = eer_rank1(z, y)
                    rows.append(dict(method=name, seed=seed, setting=f"{src}→{tgt}", EER=e, Rank1=r1,
                                     shot5=fewshot(z, y, 5, episodes=500)[0]))
            print("done:", seed, name)
        pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)


PAIRS = [("Ours (final)", "CCNet"), ("Ours (final)", "CompNet"), ("Ours (final)", "Spatial + generic"),
         ("PalmFuse S+A (scratch)", "Ensemble (Spatial+Spatial)"), ("PalmFuse S+A (scratch)", "Spatial-only")]

def paired_tests(fe, pairs=PAIRS, out=None):
    """Paired t-test over seeds for each setting and metric (shot5, Rank1, EER)."""
    out = out or SAVE / "results_stats_paired.csv"
    rows = []
    for A, B in pairs:
        for s in sorted(fe.setting.unique()):
            for m in ("shot5", "Rank1", "EER"):
                a = fe[(fe.method == A) & (fe.setting == s)].sort_values("seed")[m].values
                b = fe[(fe.method == B) & (fe.setting == s)].sort_values("seed")[m].values
                d = a - b; n = len(d)
                t = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                rows.append(dict(A=A, B=B, setting=s, metric=m, diff=round(d.mean(), 2),
                                 ci95=f"[{d.mean() - t:.2f}, {d.mean() + t:.2f}]",
                                 p=round(stats.ttest_rel(a, b).pvalue, 4), n=n))
    df = pd.DataFrame(rows); df.to_csv(out, index=False); return df


@torch.no_grad()
def inference_time(model, bs=64, reps=50, size=112):
    """ms per image on the current GPU, fp32."""
    model = model.eval(); x = torch.randn(bs, 1, size, size, device=device)
    for _ in range(10): model(x)
    torch.cuda.synchronize(); t = torch.cuda.Event(enable_timing=True); u = torch.cuda.Event(enable_timing=True)
    t.record()
    for _ in range(reps): model(x)
    u.record(); torch.cuda.synchronize()
    return t.elapsed_time(u) / reps / bs


def n_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only) / 1e6

print("final_eval.py loaded")
