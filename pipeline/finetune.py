"""Step 5 — Fine-tune from the previous model on one experiment's data.yaml.

Output: runs/round_r/<exp>/train/weights/best.pt
Usage:  python -m pipeline.finetune --round 1 --exp E3_mix70 --init runs/baseline/train/weights/best.pt [--resume]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.common import Paths, load_config


def exp_weights(paths: Paths, rnd: int, exp: str) -> Path:
    return paths.round_dir(rnd) / exp / "train" / "weights" / "best.pt"


def run(cfg: dict, rnd: int, exp: str, init_weights, resume: bool = False, **overrides) -> Path:
    from ultralytics import YOLO

    paths = Paths(cfg)
    f = cfg["finetune"]
    exp_dir = paths.round_dir(rnd) / exp
    if resume:
        YOLO(str(exp_dir / "train" / "weights" / "last.pt")).train(resume=True)
        return exp_weights(paths, rnd, exp)
    args = dict(data=str(exp_dir / "data.yaml"), epochs=f["epochs"], imgsz=f["imgsz"], batch=f["batch"],
                optimizer=f["optimizer"], lr0=f["lr0"], lrf=f["lrf"], warmup_epochs=f["warmup_epochs"],
                close_mosaic=f["close_mosaic"], patience=f["patience"], workers=f["workers"],
                seed=cfg["seed"], project=str(exp_dir), name="train", exist_ok=True)
    for k in ("freeze", "cos_lr", "warmup_bias_lr", "mosaic"):
        if f.get(k) is not None:
            args[k] = f[k]
    args.update(overrides)
    YOLO(str(init_weights)).train(**args)
    w = exp_weights(paths, rnd, exp)
    print(f"[finetune] {exp} -> {w}")
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--init", required=True, help="weights to start from")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    run(load_config(a.config), a.round, a.exp, a.init, a.resume)


if __name__ == "__main__":
    main()
