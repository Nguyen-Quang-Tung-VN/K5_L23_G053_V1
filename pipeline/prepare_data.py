"""Step 1 — BDD100K JSON -> YOLO dataset, stratified split into base / pool / dev / test + metadata.

Outputs (under work_dir):
  yolo/images/{base,pool,dev,test}/*.jpg   (symlink / hardlink / copy)
  yolo/labels/{split}/*.txt                (YOLO: cls cx cy w h, normalised)
  yolo/base.yaml, yolo/test.yaml           (Ultralytics data files)
  meta/images_{split}.csv                  (1 row/image: timeofday, weather, scene, n_boxes, n_small, has_rare, n_<class>)
  meta/boxes_{split}.csv                   (1 row/box: name, cls, x1..y2, area, occluded, truncated)
  meta/split_summary.csv                   (distribution of every split -> proves stratification)
  meta/data_selection_report.md            (Vietnamese report: source, filters, split protocol, rationale, checks)

Usage:  python -m pipeline.prepare_data [--config configs/project.yaml] [--overwrite] [--no-check-images]
                                        [--export-doc]   # also copy the report to docs/03b_chon_du_lieu_va_ly_do.md
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from pipeline.common import ROOT, Paths, all_slices, class_col, class_names, load_config, write_data_yaml

SPLITS = ("base", "pool", "dev", "test")
REPORT_NAME = "data_selection_report.md"
EXPORT_DOC = ROOT / "docs" / "03b_chon_du_lieu_va_ly_do.md"


# ----------------------------------------------------------------------------- locating raw data
def find_labels(paths: Paths, split: str) -> Path:
    """Label source for 'train' / 'val'. Accepts the 3 BDD100K label layouts (see config)."""
    given = paths.labels_train if split == "train" else paths.labels_val
    if given and given != "auto":
        p = Path(given) if Path(given).is_absolute() else paths.bdd_root / given
        if not p.exists():
            raise SystemExit(f"label path not found: {p}")
        return p
    for pattern in (f"det_{split}.json", f"bdd100k_labels_images_{split}.json"):
        hits = sorted(paths.bdd_root.rglob(pattern))
        if hits:
            return hits[0]
    for d in sorted(paths.bdd_root.rglob(split)):
        if d.is_dir() and d.parent.name == "100k" and "labels" in d.parts and any(d.glob("*.json")):
            return d
    raise SystemExit(f"No BDD100K {split} labels found under {paths.bdd_root}. "
                     f"Expected det_{split}.json, bdd100k_labels_images_{split}.json or labels/100k/{split}/*.json")


def find_images(paths: Paths, split: str) -> Path:
    """Image folder for 'train' / 'val': images/100k/{split} or 100k/{split} (how bdd100k_images_100k.zip unpacks)."""
    given = paths.images_train if split == "train" else paths.images_val
    if given.is_dir() and any(given.glob("*.jpg")):
        return given
    hits = [d for d in sorted(paths.bdd_root.rglob(split))
            if d.is_dir() and d.parent.name == "100k" and any(d.glob("*.jpg"))]
    if hits:
        hits.sort(key=lambda d: "images" not in d.parts)      # prefer images/100k/{split} when both exist
        return hits[0]
    raise SystemExit(f"No BDD100K {split} images found under {paths.bdd_root} "
                     f"(expected images/100k/{split}/*.jpg or 100k/{split}/*.jpg)")


def label_format(src: Path) -> str:
    if src.is_dir():
        return "legacy 2018 — mỗi ảnh 1 file JSON (`labels/100k/{split}/*.json`)"
    if src.name.startswith("det_"):
        return "Detection 2020 (`det_20`) — bản mới nhất"
    if src.name.startswith("bdd100k_labels_images_"):
        return "legacy 2018 — 1 file JSON (`bdd100k_labels_images_{split}.json`)"
    return "không rõ (đường dẫn cấu hình tay)"


def load_frames(src: Path) -> list[dict]:
    """Normalise any BDD label layout to [{'name': 'x.jpg', 'attributes': {...}, 'labels': [...]}]."""
    if src.is_dir():
        raw = []
        for f in tqdm(sorted(src.glob("*.json")), desc=f"read {src.name} labels"):
            with open(f, encoding="utf-8") as fh:
                raw.append(json.load(fh))
    else:
        with open(src, encoding="utf-8") as fh:
            raw = json.load(fh)
    frames = []
    for fr in raw:
        labels = fr.get("labels")
        if labels is None and fr.get("frames"):           # per-image format: frames[0].objects
            labels = fr["frames"][0].get("objects") or []
        name = fr["name"] if str(fr["name"]).endswith(".jpg") else f"{fr['name']}.jpg"
        frames.append({"name": name, "attributes": fr.get("attributes") or {}, "labels": labels or []})
    return frames


# ----------------------------------------------------------------------------- parsing
def parse_bdd(src: Path, cfg, stats: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`stats` (optional) is filled with filter counts for the data selection report."""
    names = class_names(cfg)
    cls_index = {n: i for i, n in enumerate(names)}
    aliases = cfg.get("category_aliases") or {}
    W, H = cfg["image_size"]
    min_box = cfg["split"]["min_box_size"]
    frames = load_frames(src)
    print(f"[labels] {src} -> {len(frames)} frames")

    n_labels = n_no_box = n_small = 0
    raw_cats, alias_used, ignored = Counter(), Counter(), Counter()
    img_rows, box_rows = [], []
    for fr in frames:
        name = fr["name"]
        a = fr.get("attributes") or {}
        img_rows.append({"name": name, "timeofday": a.get("timeofday", "undefined"),
                         "weather": a.get("weather", "undefined"), "scene": a.get("scene", "undefined")})
        for lb in fr.get("labels") or []:
            n_labels += 1
            raw = lb.get("category")
            c = aliases.get(raw, raw)
            b = lb.get("box2d")
            if not b:                                       # lanes / drivable areas: no box
                n_no_box += 1
                continue
            raw_cats[raw] += 1
            if c not in cls_index:
                ignored[str(raw)] += 1
                continue
            if raw != c:
                alias_used[f"{raw} → {c}"] += 1
            x1, y1 = max(0.0, float(b["x1"])), max(0.0, float(b["y1"]))
            x2, y2 = min(float(W), float(b["x2"])), min(float(H), float(b["y2"]))
            if x2 - x1 < min_box or y2 - y1 < min_box:
                n_small += 1
                continue
            la = lb.get("attributes") or {}
            box_rows.append({"name": name, "cls": cls_index[c], "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "area": (x2 - x1) * (y2 - y1),
                             "occluded": bool(la.get("occluded", False)),
                             "truncated": bool(la.get("truncated", False))})
    images = pd.DataFrame(img_rows).drop_duplicates("name")
    boxes = pd.DataFrame(box_rows, columns=["name", "cls", "x1", "y1", "x2", "y2", "area", "occluded", "truncated"])
    if stats is not None:
        stats.update({"src": str(src), "format": label_format(src), "n_frames": len(frames),
                      "n_dup": len(frames) - len(images), "n_labels": n_labels, "n_no_box2d": n_no_box,
                      "raw_cats": raw_cats, "alias_used": alias_used, "ignored": ignored,
                      "n_small_dropped": n_small, "n_boxes_kept": len(boxes)})
    return add_image_stats(images, boxes, cfg), boxes


def add_image_stats(images: pd.DataFrame, boxes: pd.DataFrame, cfg) -> pd.DataFrame:
    names = class_names(cfg)
    rare = [names.index(c) for c in cfg["rare_classes"]]
    g = boxes.groupby("name")
    stats = pd.DataFrame({
        "n_boxes": g.size(),
        "n_small": g["area"].apply(lambda a: int((a < cfg["small_area"]).sum())),
        "n_occluded": g["occluded"].sum().astype(int),
    })
    counts = boxes.pivot_table(index="name", columns="cls", aggfunc="size", fill_value=0)
    for i, n in enumerate(names):
        stats[class_col(n)] = counts[i] if i in counts.columns else 0
    stats["has_rare"] = stats[[class_col(names[i]) for i in rare]].sum(axis=1) > 0
    out = images.merge(stats, left_on="name", right_index=True, how="left")
    num_cols = [c for c in stats.columns if c != "has_rare"]
    out[num_cols] = out[num_cols].fillna(0).astype(int)
    out["has_rare"] = out["has_rare"].eq(True)              # NaN (image without boxes) -> False
    return out


# ----------------------------------------------------------------------------- sampling
def stratified_take(df: pd.DataFrame, n: int, keys: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Sample exactly n rows, proportional per stratum (largest-remainder rounding)."""
    if n is None or n >= len(df):
        return df.copy()
    strata = df.groupby(keys).indices
    sizes = np.array([len(v) for v in strata.values()], dtype=float)
    quota = sizes * n / sizes.sum()
    take = np.floor(quota).astype(int)
    for i in np.argsort(-(quota - take))[: n - take.sum()]:
        take[i] += 1
    picked = []
    for (idx, k) in zip(strata.values(), take):
        if k > 0:
            picked.extend(rng.choice(idx, size=k, replace=False))
    return df.iloc[np.sort(picked)].copy()


# ----------------------------------------------------------------------------- writing
def place(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        return
    if mode == "symlink":
        try:
            os.symlink(src, dst)
            return
        except OSError:
            mode = "copy"
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_split(paths: Paths, cfg, split: str, images: pd.DataFrame, boxes: pd.DataFrame, src_dir: Path,
                check_images: bool) -> None:
    W, H = cfg["image_size"]
    img_dir, lbl_dir = paths.split_images_dir(split), paths.yolo / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    by_name = {k: v for k, v in boxes.groupby("name")}
    mode = cfg["split"]["link_mode"]
    for name in tqdm(images["name"], desc=f"write {split}"):
        if check_images:
            place(src_dir / name, img_dir / name, mode)
        lines = []
        b = by_name.get(name)
        if b is not None:
            cx = (b.x1 + b.x2) / 2 / W
            cy = (b.y1 + b.y2) / 2 / H
            bw = (b.x2 - b.x1) / W
            bh = (b.y2 - b.y1) / H
            lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in zip(b.cls, cx, cy, bw, bh)]
        (lbl_dir / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    paths.meta.mkdir(parents=True, exist_ok=True)
    images.to_csv(paths.images_csv(split), index=False)
    boxes[boxes["name"].isin(set(images["name"]))].to_csv(paths.boxes_csv(split), index=False)


def split_summary(splits: dict[str, pd.DataFrame], cfg) -> pd.DataFrame:
    rows = []
    for s, df in splits.items():
        rows.append({"split": s, "group": "n_images", "key": "", "value": len(df)})
        for col in ("timeofday", "weather", "scene"):
            for k, v in df[col].value_counts(normalize=True).items():
                rows.append({"split": s, "group": col, "key": k, "value": round(float(v), 4)})
        for n in class_names(cfg):
            rows.append({"split": s, "group": "boxes", "key": n, "value": int(df[class_col(n)].sum())})
        rows.append({"split": s, "group": "share", "key": "has_rare", "value": round(float(df["has_rare"].mean()), 4)})
        rows.append({"split": s, "group": "mean", "key": "n_small", "value": round(float(df["n_small"].mean()), 2)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _n(x) -> str:
    return f"{int(x):,}".replace(",", ".")


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def write_report(paths: Paths, cfg, splits: dict[str, pd.DataFrame], summary: pd.DataFrame, info: dict) -> Path:
    """Vietnamese Markdown report of how the data was selected and split, with the actual numbers."""
    sc, names = cfg["split"], class_names(cfg)
    tr, va = info["train"], info["val"]
    keys = sc["stratify_by"]
    train_ref = info["train_usable"]
    k = int(cfg.get("budget_k", 0) or 0)
    L = [f"# Báo cáo chọn và chia dữ liệu — BDD100K", "",
         f"Tạo tự động bởi `pipeline/prepare_data.py` lúc {datetime.now():%Y-%m-%d %H:%M}. "
         f"Seed = **{cfg['seed']}**. Mọi con số dưới đây đọc từ dữ liệu thật đã chạy, không chép tay.", ""]

    # 1. source & preprocessing
    L += ["## 1. Nguồn dữ liệu và tiền xử lý", ""]
    def rel(src: str) -> str:
        p = Path(src)
        return f"`{p.relative_to(paths.bdd_root).as_posix() if p.is_relative_to(paths.bdd_root) else p.as_posix()}`"
    L += _table(["Tập gốc", "File nhãn đã đọc (trong BDD_ROOT)", "Định dạng"],
                [["BDD train", rel(tr["src"]), tr["format"]], ["BDD val", rel(va["src"]), va["format"]]])
    if "det_20" not in tr["format"]:
        L += ["", "> **Cảnh báo:** đang dùng nhãn 2018 (cũ). BDD100K khuyên dùng `det_20` "
                  "(`notebooks/00_download_bdd100k.ipynb`), rồi chạy lại với `--overwrite`."]
    L += ["", f"**{len(names)} class mục tiêu** (thứ tự = class id YOLO): "
          + ", ".join(f"{i} `{n}`" for i, n in enumerate(names)) + ".", ""]
    aliases = cfg.get("category_aliases") or {}
    alias_rows = [[f"`{a}` → `{b}`", _n(tr["alias_used"].get(f"{a} → {b}", 0)), _n(va["alias_used"].get(f"{a} → {b}", 0))]
                  for a, b in aliases.items()]
    L += ["**Đổi tên class (định dạng nhãn cũ):**", ""] + _table(["Alias", "Box train", "Box val"], alias_rows) + [""]
    ign = sorted(set(tr["ignored"]) | set(va["ignored"]))
    if ign:
        L += [f"**Category bị bỏ qua** (không thuộc {len(names)} class):", ""]
        L += _table(["Category", "Box train", "Box val"],
                    [[f"`{c}`", _n(tr["ignored"].get(c, 0)), _n(va["ignored"].get(c, 0))] for c in ign]) + [""]
    L += _table(["Lọc box", "Train", "Val"], [
        ["Nhãn đọc được (mọi loại)", _n(tr["n_labels"]), _n(va["n_labels"])],
        ["Không có `box2d` (làn đường, vùng lái…) → bỏ", _n(tr["n_no_box2d"]), _n(va["n_no_box2d"])],
        [f"Category ngoài {len(names)} class → bỏ", _n(sum(tr["ignored"].values())), _n(sum(va["ignored"].values()))],
        [f"ADAS ROI filter: cạnh < `min_box_size` = {sc['min_box_size']} px (sau khi cắt về khung {cfg['image_size'][0]}×{cfg['image_size'][1]}, áp dụng đồng nhất train & val) → bỏ",
         _n(tr["n_small_dropped"]), _n(va["n_small_dropped"])],
        ["**Box giữ lại**", f"**{_n(tr['n_boxes_kept'])}**", f"**{_n(va['n_boxes_kept'])}**"]])
    miss = (lambda d: _n(d["n_missing"])) if info["check_images"] else (lambda d: "không kiểm tra")
    empty = (lambda d: _n(d["n_empty"])) if sc["drop_empty"] else (lambda d: "không lọc")
    L += ["", "**Lọc ảnh** (val = nguồn của D_test):", ""] + _table(["Bước", "Train", "Val"], [
        ["Frame trong file nhãn", _n(tr["n_frames"]), _n(va["n_frames"])],
        ["Trùng tên → bỏ", _n(tr["n_dup"]), _n(va["n_dup"])],
        ["Không có file ảnh trên đĩa → bỏ", miss(tr), miss(va)],
        [f"Không còn box nào thuộc {len(names)} class (`drop_empty: {str(sc['drop_empty']).lower()}`) → bỏ", empty(tr), empty(va)],
        ["**Ảnh dùng được**", f"**{_n(tr['n_usable'])}**", f"**{_n(va['n_usable'])}**"]]) + [""]

    # 2. split protocol
    n_strata = train_ref.groupby(keys).ngroups
    used = sc["n_base"] + sc["n_pool"] + sc["n_dev"]
    L += ["## 2. Giao thức chia 4 bộ", "",
          f"- **Lấy mẫu phân tầng** theo `{' × '.join(keys)}` ({n_strata} tầng có trong train). Mỗi tầng được số ảnh "
          f"tỷ lệ với kích thước của nó; phần lẻ làm tròn theo phương pháp phần dư lớn nhất (largest remainder) "
          f"nên tổng luôn đúng bằng số yêu cầu. Trong mỗi tầng chọn ngẫu nhiên không hoàn lại.",
          f"- **Thứ tự lấy, không hoàn lại:** D_base → D_pool (từ phần còn lại) → D_dev (từ phần còn lại), "
          f"cùng một bộ sinh số ngẫu nhiên `numpy.default_rng({cfg['seed']})` → chạy lại cho đúng cùng kết quả.",
          f"- **D_test** = BDD val chính thức "
          + ("(toàn bộ ảnh dùng được). " if sc["n_test"] is None else f"(lấy phân tầng {_n(sc['n_test'])} ảnh). ")
          + "Nhãn tập test 20k của BDD không công khai nên dùng val làm test.",
          f"- Train dùng {_n(used)} / {_n(len(train_ref))} ảnh dùng được; {_n(len(train_ref) - used)} ảnh còn lại không dùng.",
          "", "**Kiểm tra tách rời** (số ảnh trùng tên giữa từng cặp bộ):", ""]
    L += _table(["Cặp", "Ảnh trùng"], [[f"{a} ∩ {b}", _n(v)] for (a, b), v in info["overlaps"].items()])
    L += ["", f"Tổng trùng = **{sum(info['overlaps'].values())}**. Ba bộ đầu lấy từ BDD train, D_test từ BDD val "
              "(hai nguồn tách rời ngay từ gốc).", ""]

    # 3. rationale
    test = splits["test"]
    masks = all_slices(test, cfg)
    union = cfg.get("test_hard_union") or []
    n_pool = len(splits["pool"])
    if k and n_pool >= 2 * k:
        pool_why = (f"Đào chỉ là inference nên rẻ. Pool / ngân sách K = {_n(n_pool)} / {_n(k)} = **{n_pool / k:.1f}×** "
                    f"→ chỉ giữ phần khó nhất, \"top khó\" mới thật sự sắc. Sau vòng 1 còn {_n(n_pool - k)} ảnh cho vòng 2.")
    elif k:
        pool_why = (f"**Cảnh báo:** Pool / K = {_n(n_pool)} / {_n(k)} = {n_pool / k:.1f}× (< 2×) → tập \"khó\" gần như "
                    f"là cả pool, không còn chọn lọc. Tăng `n_pool` hoặc giảm `budget_k`.")
    else:
        pool_why = "`budget_k` chưa đặt trong config."
    L += ["## 3. Lý do chọn số lượng và định nghĩa lát cắt", ""]
    L += _table(["Bộ", "Số ảnh", "Vai trò", "Vì sao con số này"], [
        ["D_base", _n(len(splits["base"])), "Train baseline",
         f"Đủ để `{cfg['baseline']['model']}` ra baseline tử tế nhưng chưa bão hoà → còn nhiều lỗi để đào. Quá nhỏ thì model sai khắp nơi, "
         "\"ảnh khó\" ≈ ngẫu nhiên; quá lớn thì ít lỗi, tỷ lệ nhãn nhiễu trong tập khó cao."],
        ["D_pool", _n(n_pool), "Mỏ đào ảnh khó", pool_why],
        ["D_dev", _n(len(splits["dev"])), "Early stopping, chọn siêu tham số",
         "Đủ ổn định cho early stopping, nhỏ để val mỗi epoch nhanh. Không dùng để chấm điểm cuối."],
        ["D_test", _n(len(test)), "Chấm điểm cuối",
         "Chấm điểm chỉ là inference → dùng hết val cho số liệu ổn định, so được với công bố. Không bao giờ đào trên tập này."],
        ["K (`budget_k`)", _n(k), "Số ảnh mỗi thí nghiệm fine-tune",
         f"Cố định giữa mọi thí nghiệm (E0–E5) để so công bằng; = {_pct(k / n_pool) if n_pool else '—'} pool."]])
    rows = [[f"`{s}`", _n(masks[s].sum()), _pct(masks[s].mean())] for s in union]
    rows.append(["**D_test_hard** = " + " ∪ ".join(f"`{s}`" for s in union),
                 f"**{_n(masks['test_hard'].sum())}**", f"**{_pct(masks['test_hard'].mean())}**"])
    L += ["", "**D_test_hard — lọc theo metadata, không theo lỗi của baseline:**", ""]
    L += _table(["Lát cắt trên D_test", "Số ảnh", "% D_test"], rows)
    L += ["", "Nếu lọc D_test_hard theo ảnh baseline làm sai, mọi model sau đó đều \"tăng\" trên tập này chỉ do "
              "hồi quy về trung bình (ảnh bị chọn vì baseline xui, lần sau tự khá hơn) → số liệu bị thổi phồng. "
              "Lọc theo metadata (thời điểm, thời tiết, có class hiếm) thì tập cố định trước khi train, "
              "như nhau cho mọi model.", ""]

    # 4. verification tables
    order = list(SPLITS)
    def piv(group: str, keys_: list[str] | None = None, fmt=_pct, ref: pd.Series | None = None) -> list[str]:
        d = summary[summary["group"] == group].pivot_table(index="key", columns="split", values="value", aggfunc="first")
        d = d.reindex(columns=order)
        if keys_ is not None:
            d = d.reindex(keys_).fillna(0)
        hdr = ["", *(["train dùng được"] if ref is not None else []), *order]
        out = [[f"`{key}`", *([_pct(ref.get(key, 0))] if ref is not None else []), *[fmt(v) for v in row]]
               for key, row in d.iterrows()]
        return _table(hdr, out)
    tod_ref = train_ref["timeofday"].value_counts(normalize=True)
    wea_ref = train_ref["weather"].value_counts(normalize=True)
    strata_ref = train_ref.groupby(keys).size() / len(train_ref)
    dev_pp = max(float((s.groupby(keys).size() / len(s)).reindex(strata_ref.index).fillna(0).sub(strata_ref).abs().max())
                 for name, s in splits.items() if name != "test")
    L += ["## 4. Kiểm chứng phân phối (từ `split_summary.csv`)", ""]
    L += _table(["", *order], [["Số ảnh", *[_n(len(splits[s])) for s in order]],
                               ["% có class hiếm (`has_rare`)", *[_pct(splits[s]["has_rare"].mean()) for s in order]],
                               ["Trung bình số vật nhỏ / ảnh (`n_small`)", *[f"{splits[s]['n_small'].mean():.2f}" for s in order]]])
    L += ["", "**% theo thời điểm (`timeofday`):**", ""] + piv("timeofday", ref=tod_ref)
    L += ["", "**% theo thời tiết (`weather`)** — `rainy`, `snowy` là edge case chính:", ""] + piv("weather", ref=wea_ref)
    L += ["", f"Độ lệch lớn nhất của tỷ lệ một tầng `{' × '.join(keys)}` giữa D_base/D_pool/D_dev và train dùng được: "
              f"**{100 * dev_pp:.2f} điểm %** → ba bộ cùng phân phối với BDD train.", ""]
    L += ["**Số box theo class:**", ""] + piv("boxes", keys_=names, fmt=_n)
    L += ["", f"ADAS ROI filter: giữ box có cả `width >= {sc['min_box_size']}` và `height >= {sc['min_box_size']}` px "
              f"(áp dụng đồng nhất cho cả train và val để tránh lệch phân phối). "
              f"Class hiếm dùng cho `has_rare`: {', '.join(f'`{c}`' for c in cfg['rare_classes'])}. "
              f"Vật nhỏ = box có diện tích < {cfg['small_area']} px² (dưới 32×32, chuẩn COCO).", ""]

    paths.meta.mkdir(parents=True, exist_ok=True)
    out = paths.meta / REPORT_NAME
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


# ----------------------------------------------------------------------------- main
def run(cfg: dict, overwrite: bool = False, check_images: bool = True,
        export_doc: bool = False) -> dict[str, pd.DataFrame]:
    paths = Paths(cfg)
    sc = cfg["split"]
    if paths.yolo.exists() and any(paths.yolo.iterdir()):
        if not overwrite:
            raise SystemExit(f"{paths.yolo} already exists. Use --overwrite to rebuild.")
        shutil.rmtree(paths.yolo)
        shutil.rmtree(paths.meta, ignore_errors=True)

    rng = np.random.default_rng(cfg["seed"])
    info = {"train": {}, "val": {}, "check_images": check_images}
    tr_img, tr_box = parse_bdd(find_labels(paths, "train"), cfg, info["train"])
    va_img, va_box = parse_bdd(find_labels(paths, "val"), cfg, info["val"])
    for k, df in (("train", tr_img), ("val", va_img)):
        info[k]["n_unique"] = len(df)

    if check_images:
        paths.images_train, paths.images_val = find_images(paths, "train"), find_images(paths, "val")
        print(f"[images] train={paths.images_train} val={paths.images_val}")
        on_disk_tr = set(os.listdir(paths.images_train))
        on_disk_va = set(os.listdir(paths.images_val))
        info["train"]["n_missing"] = int((~tr_img["name"].isin(on_disk_tr)).sum())
        info["val"]["n_missing"] = int((~va_img["name"].isin(on_disk_va)).sum())
        tr_img = tr_img[tr_img["name"].isin(on_disk_tr)]
        va_img = va_img[va_img["name"].isin(on_disk_va)]
    if sc["drop_empty"]:
        info["train"]["n_empty"] = int((tr_img["n_boxes"] == 0).sum())
        info["val"]["n_empty"] = int((va_img["n_boxes"] == 0).sum())
        tr_img = tr_img[tr_img["n_boxes"] > 0]
        va_img = va_img[va_img["n_boxes"] > 0]
    info["train"]["n_usable"], info["val"]["n_usable"] = len(tr_img), len(va_img)
    info["train_usable"] = tr_img
    print(f"train frames usable: {len(tr_img)} | val frames usable: {len(va_img)}")

    keys = sc["stratify_by"]
    need = sc["n_base"] + sc["n_pool"] + sc["n_dev"]
    if need > len(tr_img):
        raise SystemExit(f"Requested {need} train images but only {len(tr_img)} available.")
    base = stratified_take(tr_img, sc["n_base"], keys, rng)
    rest = tr_img[~tr_img["name"].isin(base["name"])]
    pool = stratified_take(rest, sc["n_pool"], keys, rng)
    rest = rest[~rest["name"].isin(pool["name"])]
    dev = stratified_take(rest, sc["n_dev"], keys, rng)
    test = stratified_take(va_img, sc["n_test"], keys, rng)
    splits = {"base": base, "pool": pool, "dev": dev, "test": test}

    # disjointness check
    sets = {k: set(v["name"]) for k, v in splits.items() if k != "test"}
    overlap = sum(len(sets[a] & sets[b]) for a in sets for b in sets if a < b)
    assert overlap == 0, "train-derived splits overlap!"
    all_sets = {k: set(v["name"]) for k, v in splits.items()}
    info["overlaps"] = {(a, b): len(all_sets[a] & all_sets[b])
                        for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    print("split sizes:", {k: len(v) for k, v in splits.items()}, "| overlap = 0")

    for s, df in splits.items():
        src = paths.images_val if s == "test" else paths.images_train
        write_split(paths, cfg, s, df, va_box if s == "test" else tr_box, src, check_images)

    write_data_yaml(paths.yolo / "base.yaml", cfg, "images/base", "images/dev")
    write_data_yaml(paths.yolo / "test.yaml", cfg, "images/base", "images/test")
    summary = split_summary(splits, cfg)
    summary.to_csv(paths.meta / "split_summary.csv", index=False)
    report = write_report(paths, cfg, splits, summary, info)
    print(f"[report] {report}")
    if export_doc:
        EXPORT_DOC.write_text(report.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[report] exported -> {EXPORT_DOC}")
    print(f"done -> {paths.work}")
    return splits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-check-images", action="store_true", help="skip image existence check/linking")
    ap.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"], help="override split.link_mode")
    ap.add_argument("--export-doc", action="store_true", help=f"also write the report to {EXPORT_DOC.relative_to(ROOT)}")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.link_mode:
        cfg["split"]["link_mode"] = a.link_mode
    run(cfg, overwrite=a.overwrite, check_images=not a.no_check_images, export_doc=a.export_doc)


if __name__ == "__main__":
    main()
