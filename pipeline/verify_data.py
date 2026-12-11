"""Step 1b — Verify the output of prepare_data BEFORE zipping work.zip and handing it to P2.

Checks (every split: base, pool, dev, test):
  counts      #images == #label .txt == #rows in meta/images_<split>.csv, no missing image / label file
  images      a random sample opens with PIL (Image.verify -> no corrupt JPEG) and has size == config.image_size
  labels      every line = 5 values, cls in 0..n_classes-1, cx cy w h in (0, 1]
  geometry    boxes rebuilt from the YOLO .txt match meta/boxes_<split>.csv (pixel xyxy, < 0.05 px)
  overlap     no file name shared by two splits (base / pool / dev / test)
  yaml        yolo/base.yaml and yolo/test.yaml exist

Also renders <work_dir>/meta/sample_boxes_check.jpg: a grid of images from the daytime / night / rain_snow /
has_rare slices with boxes drawn FROM THE YOLO .txt FILES (not the raw JSON) -> eyeball that the conversion is right.

Exit code 0 = every check passed, 1 = at least one failed.

Usage:  python -m pipeline.verify_data [--config configs/project.yaml] [--sample 200] [--full-images] [--grid 12]
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.common import Paths, class_names, load_config, slice_mask

SPLITS = ("base", "pool", "dev", "test")
GRID_SLICES = ("daytime", "night", "rain_snow", "has_rare")
GEOM_TOL_PX = 0.05
PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
           (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 190)]


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, bool, str]] = []

    def add(self, split: str, check: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((split, check, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {split:<5} {check:<10} {detail}")
        return ok

    @property
    def ok(self) -> bool:
        return all(r[2] for r in self.rows)


def _examples(items, k: int = 5) -> str:
    items = sorted(items)
    return ", ".join(items[:k]) + (f" … (+{len(items) - k})" if len(items) > k else "")


# ----------------------------------------------------------------------------- label parsing
def read_labels(lbl_dir: Path, names: list[str], n_classes: int) -> tuple[pd.DataFrame, list[str]]:
    """Parse the YOLO .txt of every image name. Returns (boxes, list of problems)."""
    rows, problems = [], []
    for name in names:
        f = lbl_dir / (Path(name).stem + ".txt")
        if not f.exists():
            continue                                       # reported by the count check
        for ln, line in enumerate(f.read_text().splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            where = f"{f.name}:{ln}"
            if len(parts) != 5:
                problems.append(f"{where} has {len(parts)} values")
                continue
            try:
                c = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                problems.append(f"{where} not numeric")
                continue
            if not 0 <= c < n_classes:
                problems.append(f"{where} cls={c}")
            if not all(0.0 < v <= 1.0 for v in (x, y, w, h)):
                problems.append(f"{where} coords {x:.4f} {y:.4f} {w:.4f} {h:.4f} outside (0, 1]")
            rows.append((name, ln, c, x, y, w, h))
    df = pd.DataFrame(rows, columns=["name", "line", "cls", "cx", "cy", "w", "h"])
    return df, problems


def yolo_to_xyxy(df: pd.DataFrame, W: int, H: int) -> pd.DataFrame:
    out = df.copy()
    out["x1"], out["x2"] = (df.cx - df.w / 2) * W, (df.cx + df.w / 2) * W
    out["y1"], out["y2"] = (df.cy - df.h / 2) * H, (df.cy + df.h / 2) * H
    return out


# ----------------------------------------------------------------------------- checks
def check_split(paths: Paths, cfg, split: str, rep: Report, rng: np.random.Generator, sample: int | None,
                drop_empty: bool) -> pd.DataFrame | None:
    from PIL import Image

    W, H = cfg["image_size"]
    img_dir, lbl_dir = paths.split_images_dir(split), paths.yolo / "labels" / split
    csv = paths.images_csv(split)
    if not (img_dir.is_dir() and lbl_dir.is_dir() and csv.exists()):
        rep.add(split, "exists", False, f"missing {img_dir} / {lbl_dir} / {csv}")
        return None
    meta = pd.read_csv(csv)
    names = meta["name"].tolist()
    imgs = {p.name for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    lbls = {p.stem for p in lbl_dir.glob("*.txt")}

    # counts
    miss_img = set(names) - imgs
    miss_lbl = {n for n in names if Path(n).stem not in lbls}
    extra = imgs - set(names)
    ok = not miss_img and not miss_lbl and not extra and len(imgs) == len(lbls) == len(meta)
    detail = f"images={len(imgs)} labels={len(lbls)} csv={len(meta)}"
    if miss_img:
        detail += f" | missing images: {_examples(miss_img)}"
    if miss_lbl:
        detail += f" | missing labels: {_examples(miss_lbl)}"
    if extra:
        detail += f" | images not in csv: {_examples(extra)}"
    rep.add(split, "counts", ok, detail)

    # images: PIL verify + size
    present = sorted(set(names) & imgs)
    pick = present if sample is None or sample >= len(present) else \
        [present[i] for i in rng.choice(len(present), size=sample, replace=False)]
    bad, wrong_size = [], []
    for n in pick:
        p = img_dir / n
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:                      # verify() leaves the file unusable -> reopen
                if im.size != (W, H):
                    wrong_size.append(f"{n} {im.size[0]}x{im.size[1]}")
        except Exception as e:                             # noqa: BLE001 — any decode error = corrupt
            bad.append(f"{n} ({type(e).__name__})")
    detail = f"{len(pick)}/{len(present)} checked, size {W}x{H}"
    if bad:
        detail += f" | corrupt: {_examples(bad)}"
    if wrong_size:
        detail += f" | wrong size: {_examples(wrong_size)}"
    rep.add(split, "images", not bad and not wrong_size, detail)

    # labels: format + ranges
    yolo, problems = read_labels(lbl_dir, names, len(class_names(cfg)))
    empty = sorted(set(present) - set(yolo["name"])) if drop_empty else []
    detail = f"{len(yolo)} boxes in {yolo['name'].nunique()} files"
    if problems:
        detail += f" | {len(problems)} bad lines: {_examples(problems, 3)}"
    if empty:
        detail += f" | {len(empty)} empty label files although drop_empty=true: {_examples(empty)}"
    rep.add(split, "labels", not problems and not empty, detail)

    # geometry: YOLO txt -> pixels must equal meta/boxes_<split>.csv (same order inside each image)
    bcsv = paths.boxes_csv(split)
    if bcsv.exists():
        ref = pd.read_csv(bcsv)
        ref = ref[ref["name"].isin(set(names))].copy()
        ref["k"] = ref.groupby("name").cumcount()
        got = yolo_to_xyxy(yolo, W, H)
        got["k"] = got.groupby("name").cumcount()
        m = ref.merge(got, on=["name", "k"], how="outer", suffixes=("_ref", ""), indicator=True)
        unmatched = int((m["_merge"] != "both").sum())
        both = m[m["_merge"] == "both"]
        err = float(np.abs(both[["x1", "y1", "x2", "y2"]].to_numpy() -
                           both[["x1_ref", "y1_ref", "x2_ref", "y2_ref"]].to_numpy()).max()) if len(both) else 0.0
        cls_bad = int((both["cls"] != both["cls_ref"]).sum())
        ok = unmatched == 0 and cls_bad == 0 and err < GEOM_TOL_PX
        rep.add(split, "geometry", ok, f"boxes csv={len(ref)} txt={len(got)} unmatched={unmatched} "
                                       f"cls_mismatch={cls_bad} max_err={err:.4f}px (tol {GEOM_TOL_PX})")
    else:
        rep.add(split, "geometry", False, f"missing {bcsv}")
    return yolo.assign(split=split)


def check_overlap(paths: Paths, rep: Report) -> None:
    names = {}
    for s in SPLITS:
        f = paths.images_csv(s)
        names[s] = set(pd.read_csv(f)["name"]) if f.exists() else set()
    total = 0
    for a, b in combinations(SPLITS, 2):
        n = len(names[a] & names[b])
        total += n
        if n:
            rep.add("all", "overlap", False, f"{a} & {b} = {n}: {_examples(names[a] & names[b])}")
    if total == 0:
        rep.add("all", "overlap", True, "0 shared file names across base / pool / dev / test")


# ----------------------------------------------------------------------------- visual grid
def render_grid(paths: Paths, cfg, yolo: pd.DataFrame, n: int, rng: np.random.Generator) -> Path | None:
    from PIL import Image, ImageDraw, ImageFont

    names_c = class_names(cfg)
    W, H = cfg["image_size"]
    meta = pd.concat([pd.read_csv(paths.images_csv(s)).assign(split=s) for s in SPLITS
                      if paths.images_csv(s).exists()], ignore_index=True)
    meta = meta[meta["name"].isin(set(yolo["name"]))]
    slices = cfg.get("slices") or {}
    chosen, used = [], set()
    per = max(1, n // len(GRID_SLICES))
    for sl in GRID_SLICES:
        if sl not in slices:
            continue
        cand = meta[slice_mask(meta, slices[sl]) & ~meta["name"].isin(used)]
        for i in rng.permutation(len(cand))[:per]:
            r = cand.iloc[i]
            chosen.append((sl, r["split"], r["name"]))
            used.add(r["name"])
    if not chosen:
        return None

    tw, th, cols = 640, 360, 4
    rows = (len(chosen) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, th * rows), (20, 20, 20))
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:                                      # Pillow < 10.1
        font = ImageFont.load_default()
    ok_rows = yolo["cls"].between(0, len(names_c) - 1) & (yolo["w"] > 0) & (yolo["h"] > 0)  # bad lines: reported above
    by_name = {k: v for k, v in yolo[ok_rows].groupby("name")}
    for i, (sl, split, name) in enumerate(chosen):
        try:
            im = Image.open(paths.image_path(split, name)).convert("RGB")
        except Exception:                                  # noqa: BLE001 — corrupt image: reported above
            continue
        ow, oh = im.size                                   # de-normalise with the REAL image size
        sx, sy = tw / ow, th / oh
        im = im.resize((tw, th))
        d = ImageDraw.Draw(im)
        boxes = by_name.get(name, yolo.iloc[:0])
        for b in yolo_to_xyxy(boxes, ow, oh).itertuples():
            col = PALETTE[b.cls % len(PALETTE)]
            box = [b.x1 * sx, b.y1 * sy, b.x2 * sx, b.y2 * sy]
            d.rectangle(box, outline=col, width=2)
            d.text((box[0] + 2, max(0, box[1] - 15)), names_c[b.cls], fill=col, font=font)
        d.rectangle([0, 0, tw, 20], fill=(0, 0, 0))
        d.text((4, 3), f"{sl} | {split} | {name} | {len(boxes)} boxes", fill=(255, 255, 255), font=font)
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
    out = paths.meta / "sample_boxes_check.jpg"
    sheet.save(out, quality=90)
    return out


# ----------------------------------------------------------------------------- main
def run(cfg: dict, sample: int | None = 200, grid: int = 12) -> bool:
    paths = Paths(cfg)
    rng = np.random.default_rng(cfg["seed"])
    rep = Report()
    print(f"[verify] work_dir = {paths.work}")
    yolo_all = []
    for s in SPLITS:
        y = check_split(paths, cfg, s, rep, rng, sample, bool(cfg["split"].get("drop_empty", True)))
        if y is not None:
            yolo_all.append(y)
    check_overlap(paths, rep)
    for y in ("base.yaml", "test.yaml"):
        rep.add("all", "yaml", (paths.yolo / y).exists(), str(paths.yolo / y))

    grid_path = None
    if yolo_all:
        grid_path = render_grid(paths, cfg, pd.concat(yolo_all, ignore_index=True), grid, rng)
    rep.add("all", "grid", grid_path is not None and grid_path.exists(),
            str(grid_path) if grid_path else "no image could be drawn")

    n_fail = sum(not r[2] for r in rep.rows)
    print("\n" + "=" * 70)
    if rep.ok:
        print(f"VERIFY PASSED - {len(rep.rows)} checks OK. Safe to zip work.zip and hand off to P2.")
    else:
        print(f"VERIFY FAILED - {n_fail}/{len(rep.rows)} checks failed. Do NOT hand off work.zip:")
        for s, c, ok, d in rep.rows:
            if not ok:
                print(f"  - {s} / {c}: {d}")
    print("=" * 70)
    return rep.ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--sample", type=int, default=200, help="images per split opened with PIL (default 200)")
    ap.add_argument("--full-images", action="store_true", help="open EVERY image with PIL (slow, ~10 min)")
    ap.add_argument("--grid", type=int, default=12, help="images in sample_boxes_check.jpg")
    a = ap.parse_args()
    ok = run(load_config(a.config), None if a.full_images else a.sample, a.grid)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
