"""Render the top-N hard images (GT vs predictions) so humans can check label noise.

Colours: green = GT found, yellow = GT missed (FN), red = false positive, orange = wrong class.
Outputs runs/round_r/mining/review/NNNN_<name>.jpg and review_sheet.csv (fill column label_issue: y/n).

Usage:  python -m pipeline.review --round 1 [--top 200]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from pipeline.common import Paths, class_names, load_config

COLORS = {"tp": (0, 200, 0), "tp_loose": (0, 200, 0), "fn": (255, 220, 0),
          "fp_bg": (255, 40, 40), "fp_dup": (255, 40, 40), "fp_cls": (255, 140, 0)}


def draw(img: Image.Image, gt: pd.DataFrame, pr: pd.DataFrame, names: list[str]) -> Image.Image:
    d = ImageDraw.Draw(img)
    for r in gt.itertuples():
        d.rectangle([r.x1, r.y1, r.x2, r.y2], outline=COLORS[r.status], width=3 if r.status == "fn" else 2)
        if r.status == "fn":
            d.text((r.x1 + 2, r.y1 + 2), f"MISS {names[r.cls]}", fill=COLORS["fn"])
    for r in pr[~pr["status"].isin(["tp", "tp_loose"])].itertuples():
        d.rectangle([r.x1, r.y1, r.x2, r.y2], outline=COLORS[r.status], width=2)
        d.text((r.x1 + 2, max(0, r.y1 - 12)), f"{r.status} {names[r.cls]} {r.conf:.2f}", fill=COLORS[r.status])
    return img


def render(cfg: dict, rnd: int, top: int | None = None, mdir: Path | None = None) -> pd.DataFrame:
    paths = Paths(cfg)
    mdir = mdir if mdir is not None else (paths.round_dir(rnd) / "mining")
    top = top or cfg["mining"]["review_top_n"]
    scores = pd.read_csv(mdir / "hard_scores.csv").head(top)
    gt = pd.read_csv(mdir / "gt_errors.csv.gz")
    pr = pd.read_csv(mdir / "pred_errors.csv.gz")
    keep = set(scores["name"])
    gt, pr = gt[gt["name"].isin(keep)], pr[pr["name"].isin(keep)]
    gtg, prg = dict(tuple(gt.groupby("name"))), dict(tuple(pr.groupby("name")))
    out = mdir / "review"
    out.mkdir(parents=True, exist_ok=True)
    names = class_names(cfg)
    empty_g, empty_p = gt.iloc[:0], pr.iloc[:0]
    for r in scores.itertuples():
        src = paths.image_path("pool", r.name)
        if not src.exists():
            continue
        img = Image.open(src).convert("RGB")
        draw(img, gtg.get(r.name, empty_g), prg.get(r.name, empty_p), names).save(out / f"{r.rank:04d}_{r.name}", quality=85)
    sheet = scores[["rank", "name", "hard_score", "timeofday", "weather", "n_boxes", "n_fn", "n_fp", "n_clsconf"]].copy()
    sheet["label_issue"] = ""   # điền y / n khi xem ảnh
    sheet["note"] = ""
    sheet_path = out / "review_sheet.csv"
    if not sheet_path.exists():  # never overwrite human annotations
        sheet.to_csv(sheet_path, index=False)
    print(f"[review] rendered {len(scores)} images -> {out}")
    return sheet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--top", type=int)
    a = ap.parse_args()
    render(load_config(a.config), a.round, a.top)


if __name__ == "__main__":
    main()
