"""Step 2 — Train the YOLO26 baseline on D_base (val = D_dev).

Output: runs/baseline/train/weights/best.pt
Usage:  python -m pipeline.train_baseline [--epochs N] [--batch B] [--resume]
        --batch 16 on a T4 (16 GB) or after CUDA out-of-memory; --resume keeps the batch of the interrupted run.
"""
from __future__ import annotations

import argparse

from pipeline.common import Paths, load_config


def run(cfg: dict, epochs: int | None = None, resume: bool = False, **overrides):
    from ultralytics import YOLO

    paths = Paths(cfg)
    b = cfg["baseline"]
    project = paths.runs / "baseline"
    if resume:
        last = project / "train" / "weights" / "last.pt"
        return YOLO(str(last)).train(resume=True)
    args = dict(data=str(paths.yolo / "base.yaml"), epochs=epochs or b["epochs"], imgsz=b["imgsz"],
                batch=b["batch"], optimizer=b["optimizer"], patience=b["patience"], workers=b["workers"],
                cache=b["cache"], seed=cfg["seed"], project=str(project), name="train", exist_ok=True)
    args.update(overrides)
    model = YOLO(b["model"])
    model.train(**args)
    print(f"[baseline] best weights -> {paths.baseline_weights()}")
    return paths.baseline_weights()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int, help="override baseline.batch (T4 / OOM -> 16)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    run(load_config(a.config), a.epochs, a.resume, **({"batch": a.batch} if a.batch else {}))


if __name__ == "__main__":
    main()
