# LUTBIO evaluation (test-only; no LUTBIO image is used for training or model selection).
# Run in Colab after code/boot.py and scripts/final_eval.py, with the ROIs made by scripts/lutbio_roi.py:
#   LUT_DIR = Path("/content/roi_lutbio")
#   exec(open("scripts/lutbio_eval.py").read())
#   lut = eval_lutbio(seeds=(1, 2, 3, 4, 5))
#
# Settings
#   {11K,THU} -> LUT-touch / LUT-touchless : 20-way 1-shot and 2-shot (500 episodes);
#       Rank-1 / EER with gallery = 1 image per identity (chosen with seed 0), probe = the other 2.
#   {11K,THU} -> LUT touch->touchless (cross-sensor): gallery = all contact images,
#       probe = all contactless images (and the reverse); AdaBN statistics from the probe part.
#   CompCode and the frozen ImageNet network need no training ("none" source).
import numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
from sklearn.metrics import roc_curve

lut = pd.read_csv(LUT_DIR / "roi_lutbio.csv"); lut = lut[lut.keep]
LUT = {p: PalmDS(lut[lut.part == p], LUT_DIR / p) for p in ("touch", "touchless")}


def gallery1(y, seed=0):
    g = np.random.RandomState(seed); gal, pro = [], []
    for c in np.unique(y):
        idx = g.permutation(np.where(y == c)[0]); gal.append(idx[0]); pro += list(idx[1:])
    return np.array(gal), np.array(pro)


def verify(zg, yg, zp, yp):
    S = (zp @ zg.T).float().numpy()
    r1 = (yg[S.argmax(1)] == yp).mean() * 100
    fpr, tpr, _ = roc_curve((yp[:, None] == yg[None, :]).ravel(), S.ravel())
    i = np.nanargmin(np.abs(1 - tpr - fpr)); return r1, (fpr[i] + 1 - tpr[i]) / 2 * 100


def lut_embed(parts, seed, src, ds, adapt_ds=None):
    """Like embed_method, but AdaBN statistics can come from another set (the probe part)."""
    zs, y = [], None
    for p in parts:
        if p == "gen":
            z, y = embed(GEN, ds)
        else:
            net = load_net(p, seed, src)
            if any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in net.modules()):
                net = adapt_bn(net, adapt_ds if adapt_ds is not None else ds)
            z, y = embed(net, ds)
        zs.append(z)
    return fuse(*zs), y


def eval_lutbio(seeds=(1, 2, 3, 4, 5), out=None):
    out = out or SAVE / "results_lutbio.csv"; rows = []
    methods = {k: v for k, v in METHODS_MAIN.items() if k != "Ensemble (Spatial+Spatial)"}
    runs = [(n, p, s, src) for n, p in methods.items() for s in seeds for src in ("11K", "THU")]
    runs += [("ImageNet (frozen)", ["gen"], 0, "none")]
    for name, parts, seed, src in runs:
        for part in ("touch", "touchless"):                          # within one LUTBIO part
            z, y = lut_embed(parts, seed, src, LUT[part]); yn = y.numpy()
            gal, pro = gallery1(yn); r1, e = verify(z[gal], yn[gal], z[pro], yn[pro])
            rows.append(dict(method=name, seed=seed, setting=f"{src}→LUT-{part}",
                             shot1=fewshot(z, y, 1, episodes=500)[0], shot2=fewshot(z, y, 2, episodes=500)[0],
                             Rank1=r1, EER=e))
        for g, p in (("touch", "touchless"), ("touchless", "touch")):  # cross-sensor
            zg, yg = lut_embed(parts, seed, src, LUT[g], adapt_ds=LUT[p])
            zp, yp = lut_embed(parts, seed, src, LUT[p], adapt_ds=LUT[p])
            r1, e = verify(zg, yg.numpy(), zp, yp.numpy())
            rows.append(dict(method=name, seed=seed, setting=f"{src}→LUT {g}→{p}", Rank1=r1, EER=e))
        print("done:", name, seed, src); pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)


class Flip(nn.Module):
    """Orientation check for the cross-sensor setting: flip the probe images only."""
    def __init__(self, net, kind): super().__init__(); self.net, self.kind = net, kind
    def forward(self, x):
        if self.kind == "hflip": x = x.flip(-1)
        elif self.kind == "vflip": x = x.flip(-2)
        elif self.kind == "rot180": x = x.flip(-1).flip(-2)
        return self.net(x)

print("lutbio_eval.py loaded | identities:", lut.palm_id.nunique(), "| images:", {k: len(v) for k, v in LUT.items()})
