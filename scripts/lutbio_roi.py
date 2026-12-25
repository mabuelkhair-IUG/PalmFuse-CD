# Palm ROI extraction for LUTBIO (test-only database).
# Rule fixed before any evaluation (see the paper): the 11K-style contactless rule, re-implemented.
#   grey -> Otsu (hand darker than the white background) -> largest component, holes closed
#   -> distance transform (image border = background) -> centre = argmax, r = max distance
#   -> square crop of side 2*0.7*r (replicate padding) -> 128x128 (area interpolation) -> PNG
# A crop fails if no hand component is found or if its half-size < 0.5 * median half-size of its part.
# Only identities with all 3 valid images in BOTH parts are kept.
#
# LUTBIO images are NOT distributed with this repository. Request the database from its authors,
# extract it yourself, then run:
#   python lutbio_roi.py --src /path/to/LUTBIO --out /path/to/roi_lutbio
# Expected layout: {src}/palm_touch/*.jpg and {src}/plam_touchless/*.jpg (folder names as distributed).
import argparse
from pathlib import Path
import cv2, numpy as np, pandas as pd

K = 0.7          # crop half-size relative to the max inscribed radius (same as 11K)
SIZE = 128
PARTS = {"touch": "palm_touch", "touchless": "plam_touchless"}


def palm_roi(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)   # hand = 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2: return None, 0.0
    m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = 0                                # border = background
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(np.argmax(d), d.shape); r = float(d[cy, cx])
    h = int(round(K * r))
    if h < 4: return None, 0.0
    pad = cv2.copyMakeBorder(g, h, h, h, h, cv2.BORDER_REPLICATE)
    crop = pad[cy:cy + 2 * h, cx:cx + 2 * h]
    roi = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return roi, h / max(g.shape)


def ident(name):
    return name.split("_")[0].replace("\ufeff", "")


def main(src, out):
    out = Path(out); rows = []
    for part, folder in PARTS.items():
        (out / part).mkdir(parents=True, exist_ok=True)
        for f in sorted((Path(src) / folder).glob("*.jpg")):
            roi, half = palm_roi(cv2.imread(str(f)))
            name = f"{part}_{f.stem.replace(chr(0xfeff), '')}"
            if roi is not None: cv2.imwrite(str(out / part / f"{name}.png"), roi)
            rows.append(dict(name=name, part=part, palm_id=ident(f.stem), half=half, found=roi is not None))
    df = pd.DataFrame(rows)
    med = df[df.found].groupby("part").half.median()
    df["ok"] = df.found & (df.half >= 0.5 * df.part.map(med))
    good = df[df.ok].groupby(["palm_id", "part"]).size().unstack(fill_value=0)
    keep = good[(good.get("touch", 0) == 3) & (good.get("touchless", 0) == 3)].index
    df["keep"] = df.ok & df.palm_id.isin(keep)
    df.to_csv(out / "roi_lutbio.csv", index=False)
    print("failed crops:", (~df.ok).groupby(df.part).sum().to_dict(),
          "| identities kept:", len(keep), "| images kept:", df.keep.groupby(df.part).sum().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); main(a.src, a.out)
