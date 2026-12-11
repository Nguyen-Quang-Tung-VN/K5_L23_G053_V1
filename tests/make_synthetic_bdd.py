"""Create a tiny fake BDD100K (same folder layout + JSON format) for testing the pipeline without the real data.

Usage:  python tests/make_synthetic_bdd.py OUT_DIR [--train 400 --val 120]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

CATS = ["pedestrian", "car", "truck", "bus", "traffic sign", "other vehicle"]  # 'other vehicle' must be filtered out
CAT_P = np.array([15, 45, 5, 3, 25, 2.0])
TIMES, TIME_P = ["daytime", "night", "dawn/dusk"], [0.52, 0.40, 0.08]
WEATHER, WEATHER_P = ["clear", "overcast", "rainy", "snowy", "partly cloudy", "undefined"], [.55, .12, .08, .08, .07, .10]


OLD_NAMES = {"pedestrian": "person"}


def make(root: Path, split: str, n: int, rng: np.random.Generator, fmt: str = "det20") -> None:
    img_dir = root / "images" / "100k" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(n):
        name = f"{split}_{i:05d}.jpg"
        tod = rng.choice(TIMES, p=TIME_P)
        shade = 40 if tod == "night" else 170
        Image.new("RGB", (1280, 720), (shade, shade, shade + 10)).save(img_dir / name, quality=50)
        labels = []
        for k in range(int(rng.integers(0, 25))):
            w, h = float(rng.uniform(6, 300)), float(rng.uniform(6, 250))
            x, y = float(rng.uniform(0, 1280 - w)), float(rng.uniform(0, 720 - h))
            labels.append({"id": str(k), "category": str(rng.choice(CATS, p=CAT_P / CAT_P.sum())),
                           "attributes": {"occluded": bool(rng.random() < .3), "truncated": bool(rng.random() < .1)},
                           "box2d": {"x1": x, "y1": y, "x2": x + w, "y2": y + h}})
        fr = {"name": name, "attributes": {"weather": str(rng.choice(WEATHER, p=WEATHER_P)), "timeofday": str(tod),
                                           "scene": "city street"}, "timestamp": 10000}
        if fmt != "det20":
            for lb in labels:
                lb["category"] = OLD_NAMES.get(lb["category"], lb["category"])
        if fmt == "perimage":
            fr = {"name": name[:-4], "attributes": fr["attributes"],
                  "frames": [{"timestamp": 10000, "objects": labels}]}
        elif labels:
            fr["labels"] = labels
        frames.append(fr)
    if fmt == "det20":
        lbl = root / "labels" / "det_20"
        lbl.mkdir(parents=True, exist_ok=True)
        (lbl / f"det_{split}.json").write_text(json.dumps(frames))
    elif fmt == "release":
        lbl = root / "labels"
        lbl.mkdir(parents=True, exist_ok=True)
        (lbl / f"bdd100k_labels_images_{split}.json").write_text(json.dumps(frames))
    else:
        lbl = root / "labels" / "100k" / split
        lbl.mkdir(parents=True, exist_ok=True)
        for fr in frames:
            (lbl / f"{fr['name']}.json").write_text(json.dumps(fr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=400)
    ap.add_argument("--val", type=int, default=120)
    ap.add_argument("--format", choices=["det20", "release", "perimage"], default="det20")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    make(Path(a.out), "train", a.train, rng, a.format)
    make(Path(a.out), "val", a.val, rng, a.format)
    print("synthetic BDD ->", a.out)


if __name__ == "__main__":
    main()
