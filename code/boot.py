import torch, shutil, glob, copy
from pathlib import Path
assert torch.cuda.is_available(), "No GPU found: Runtime > Change runtime type > T4 GPU > Save"
P = Path("/content/drive/MyDrive/palmfuse")
for f in ("setup.py", "models.py", "seeds.py", "extras.py"):
    if (P / f).exists(): exec(open(P / f).read(), globals())
import torch.nn.functional as F
from sklearn.metrics import roc_curve

# THU fixed-size crops
if (SAVE / "roi_thu_fixed.zip").exists() and not (ROI_DIR / "thu_fixed").exists():
    shutil.unpack_archive(str(SAVE / "roi_thu_fixed.zip"), str(ROI_DIR / "thu_fixed"))

# local copy of a checkpoint when needed (protects against Drive disconnections)
CK = Path("/content/ckpt"); CK.mkdir(exist_ok=True)
def ck(name):
    if not (CK / name).exists(): shutil.copy(SAVE / name, CK / name)
    return CK / name

def find_roi_csv(key):
    for base in (SAVE, ROI_DIR, ROI_DIR.parent):
        hits = glob.glob(str(Path(base) / "**" / f"roi_{key}.csv"), recursive=True)
        if hits: return hits[0]
    raise FileNotFoundError(f"roi_{key}.csv")

def adapt_bn(net, ds):
    net = copy.deepcopy(net)
    for m in net.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm): m.reset_running_stats(); m.momentum = None
    net.train()
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=128, shuffle=True):
            with torch.autocast("cuda", dtype=torch.float16): net(x.to(device))
    return net.eval()

def gp_split(y, seed=0):
    g = np.random.RandomState(seed); gal, pro = [], []
    for c in np.unique(y):
        idx = g.permutation(np.where(y == c)[0]); h = len(idx) // 2; gal += list(idx[:h]); pro += list(idx[h:])
    return np.array(gal), np.array(pro)

def eer_rank1(z, y):
    y = y.numpy(); gal, pro = gp_split(y); S = (z[pro] @ z[gal].T).float(); yp, yg = y[pro], y[gal]
    r1 = (yg[S.argmax(1).numpy()] == yp).mean() * 100
    fpr, tpr, _ = roc_curve((yp[:, None] == yg[None, :]).ravel(), S.numpy().ravel())
    i = np.nanargmin(np.abs(1 - tpr - fpr)); return (fpr[i] + 1 - tpr[i]) / 2 * 100, r1

print("Ready | GPU:", torch.cuda.get_device_name(0), "| methods:", len(METHODS),
      "| thu_fixed images:", len(list((ROI_DIR / "thu_fixed").glob("*.png"))))

# --- R3: THU fixed-size crop ---
if (ROI_DIR / "thu_fixed").exists():
    tr_f, va_f, te_f = make_sets(sthu, "thu_fixed")
    all_f = PalmDS(all_ds["THU"].df, ROI_DIR / "thu_fixed")
FX_TAGS = ("sp", "spdeg", "pf2sm", "pf2ss", "pf2u", "spfact", "pf2lg")
def train_queue(budget_min=14, seeds=(1, 2, 3)):
    import time; t0 = time.time(); M = {t: (n, c, a) for n, c, t, a in METHODS}
    todo = [(s, t) for s in seeds for t in FX_TAGS if not (SAVE / f"fx_seed{s}_{t}_THU.done").exists()]
    print("Remaining training runs:", len(todo))
    for s, t in todo:
        if time.time() - t0 > budget_min * 60:
            print("Time budget reached. Run train_queue() again to continue."); return
        n, c, a = M[t]; print(f"[seed {s}] {n}: training on THU (fixed crop)")
        set_seed(s * 100 + 1)
        local = CK / f"fx_seed{s}_{t}_THU.pt"
        train_gen(c, tr_f, va_f, data["THU"][3], local, aug=a)
        shutil.copy(local, SAVE / local.name); (SAVE / f"fx_seed{s}_{t}_THU.done").touch()
        print(f"   done ({(time.time() - t0) / 60:.1f} min since start of batch)")
    print("All training runs finished")

# --- P1: ImageNet init ---
IMNET_SD = torchvision.models.resnet18(weights="IMAGENET1K_V1").state_dict()
def init_imagenet(model, verbose=False):
    for m in model.modules():
        if isinstance(m, torchvision.models.ResNet):
            r = m.load_state_dict({k: v for k, v in IMNET_SD.items() if not k.startswith(("conv1.", "fc."))}, strict=False)
            w = IMNET_SD["conv1.weight"].sum(1, keepdim=True)
            w = F.adaptive_avg_pool2d(w, m.conv1.kernel_size) * (49 / (m.conv1.kernel_size[0] * m.conv1.kernel_size[1]))
            cin = m.conv1.in_channels
            with torch.no_grad(): m.conv1.weight.copy_(w.repeat(1, cin, 1, 1).to(m.conv1.weight) / cin)
            if verbose: print("ResNet loaded | in_ch:", cin, "| missing:", r.missing_keys)
    return model
def PT(cls):
    class P(cls):
        def __init__(self, *a, **k): super().__init__(*a, **k); init_imagenet(self)
    P.__name__ = "PT_" + cls.__name__; return P

PT_TAGS = ("sp", "pf2sm")
def train_queue_pt(budget_min=14, seeds=(1, 2, 3)):
    import time; t0 = time.time(); M = {t: (n, c, a) for n, c, t, a in METHODS}
    SRC = {"11K": (data["11K"][0], data["11K"][1], data["11K"][3]), "THU": (tr_f, va_f, data["THU"][3])}
    todo = [(s, t, src) for s in seeds for t in PT_TAGS for src in ("11K", "THU")
            if not (SAVE / f"pt_seed{s}_{t}_{src}.done").exists()]
    print("Remaining training runs:", len(todo))
    for s, t, src in todo:
        if time.time() - t0 > budget_min * 60:
            print("Time budget reached. Run train_queue_pt() again to continue."); return
        n, c, a = M[t]; tr, va, ep = SRC[src]
        print(f"[seed {s}] {n} (ImageNet init): training on {src}")
        set_seed(s * 100 + (0 if src == "11K" else 1))
        local = CK / f"pt_seed{s}_{t}_{src}.pt"
        train_gen(PT(c), tr, va, ep, local, aug=a)
        shutil.copy(local, SAVE / local.name); (SAVE / f"pt_seed{s}_{t}_{src}.done").touch()
        print(f"   done ({(time.time() - t0) / 60:.1f} min since start of batch)")
    print("All training runs finished")

# --- CN: official baselines (CCNet TIFS'23, CompNet SPL'21) trained with our recipe ---
import importlib.util, subprocess
for _url, _d in (("https://github.com/Zi-YuanYang/CCNet", "/content/CCNet"), ("https://github.com/xuliangcs/compnet", "/content/compnet")):
    if not Path(_d).exists(): subprocess.run(["git", "clone", "-q", _url, _d])
def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
_cc = _load("ccnet_official", "/content/CCNet/models/ccnet.py")
_cp = _load("compnet_official", "/content/compnet/CompNet/models/compnet.py")

class OffNet(nn.Module):
    def __init__(self, n_cls, kind):
        super().__init__()
        self.net = _cc.ccnet(n_cls, 0.8) if kind == "ccnet" else _cp.compnet(n_cls)   # 0.8 = default com_weight of the official code
        D = 2048 if kind == "ccnet" else 512
        self.drop = nn.Dropout(0.5 if kind == "ccnet" else 0.25)                     # same dropout as the official code
        self.head = CosFace(D, n_cls)
    def emb(self, x):
        with torch.autocast("cuda", enabled=False):
            return self.net.getFeatureCode(F.interpolate(x.float(), size=128, mode="bilinear", align_corners=False))
    def forward(self, x): return self.emb(x)
    def loss(self, x, y): return F.cross_entropy(self.head(self.drop(self.emb(x)), y), y)
class CCNetL(OffNet):
    def __init__(self, n_cls): super().__init__(n_cls, "ccnet")
class CompNetL(OffNet):
    def __init__(self, n_cls): super().__init__(n_cls, "compnet")
BL_NETS = {"ccnet": ("CCNet (TIFS'23)", CCNetL), "compnet": ("CompNet (SPL'21)", CompNetL)}

def train_queue_bl(budget_min=14, seeds=(1, 2, 3)):
    import time; t0 = time.time()
    SRC = {"11K": (data["11K"][0], data["11K"][1], data["11K"][3]), "THU": (tr_f, va_f, data["THU"][3])}
    todo = [(s, t, src) for s in seeds for t in BL_NETS for src in ("11K", "THU")
            if not (SAVE / f"bl_seed{s}_{t}_{src}.done").exists()]
    print("Remaining training runs:", len(todo))
    for s, t, src in todo:
        if time.time() - t0 > budget_min * 60:
            print("Time budget reached. Run train_queue_bl() again to continue."); return
        n, c = BL_NETS[t]; tr, va, ep = SRC[src]
        print(f"[seed {s}] {n}: training on {src}")
        set_seed(s * 100 + (0 if src == "11K" else 1))
        local = CK / f"bl_seed{s}_{t}_{src}.pt"
        train_gen(c, tr, va, ep, local, aug=True)
        shutil.copy(local, SAVE / local.name); (SAVE / f"bl_seed{s}_{t}_{src}.done").touch()
        print(f"   done ({(time.time() - t0) / 60:.1f} min since start of batch)")
    print("All training runs finished")

# --- R5: 256-px resolution for THU (THU→THU only) ---
if (SAVE / "roi_thu_fixed256.zip").exists() and not (ROI_DIR / "thu_fixed256").exists():
    shutil.unpack_archive(str(SAVE / "roi_thu_fixed256.zip"), str(ROI_DIR / "thu_fixed256"))
if (ROI_DIR / "thu_fixed256").exists():
    _d = ROI_DIR / "thu_fixed256"
    tr256 = PalmDS(sthu[sthu.split == "train"], _d, train=True, size=224)
    va256 = PalmDS(sthu[sthu.split == "val"], _d, size=224)
    te256 = PalmDS(sthu[sthu.split == "test"], _d, size=224)
R5_TAGS = ("sp", "pf2sm")
def train_queue_256(budget_min=14, seeds=(1, 2, 3)):
    import time; t0 = time.time(); M = {t: (n, c, a) for n, c, t, a in METHODS}
    todo = [(s, t) for s in seeds for t in R5_TAGS if not (SAVE / f"r256_seed{s}_{t}_THU.done").exists()]
    print("Remaining training runs:", len(todo))
    for s, t in todo:
        if time.time() - t0 > budget_min * 60:
            print("Time budget reached. Run train_queue_256() again to continue."); return
        n, c, a = M[t]; print(f"[seed {s}] {n}: training on THU @256")
        set_seed(s * 100 + 1)
        local = CK / f"r256_seed{s}_{t}_THU.pt"
        train_gen(c, tr256, va256, data["THU"][3], local, aug=a)
        shutil.copy(local, SAVE / local.name); (SAVE / f"r256_seed{s}_{t}_THU.done").touch()
        print(f"   done ({(time.time() - t0) / 60:.1f} min since start of batch)")
    print("All training runs finished")
