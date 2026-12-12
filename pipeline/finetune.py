"""Step 5 — Fine-tune from the previous model on one experiment's data.yaml.

Output: runs/round_r/<exp>/train/weights/best.pt
Usage:  python -m pipeline.finetune --round 1 --exp E3_mix70 --init runs/baseline/train/weights/best.pt [--resume]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from pipeline.common import Paths, load_config


def exp_weights(paths: Paths, rnd: int, exp: str) -> Path:
    return paths.round_dir(rnd) / exp / "train" / "weights" / "best.pt"


def _local_train_project(exp_dir: Path, rnd: int, exp: str) -> Path | None:
    """Train locally in /content/work when exp_dir is on Google Drive to avoid FUSE duplicate folders."""
    work = Path("/content/work")
    if exp_dir.as_posix().startswith("/content/drive/") and work.is_dir():
        return work / "runs" / f"round_{rnd}" / exp
    return None


def run(cfg: dict, rnd: int, exp: str, init_weights, resume: bool = False, **overrides) -> Path:
    from ultralytics import YOLO

    paths = Paths(cfg)
    f = cfg["finetune"]
    exp_dir = paths.round_dir(rnd) / exp
    local_dir = _local_train_project(exp_dir, rnd, exp)
    train_project = local_dir if local_dir is not None else exp_dir
    local_train = train_project / "train"
    drive_train = exp_dir / "train"

    train_project.mkdir(parents=True, exist_ok=True)
    try:
        last_pt = local_train / "weights" / "last.pt"
        if resume and local_dir is not None and (drive_train / "weights" / "last.pt").exists():
            shutil.copytree(drive_train, local_train, dirs_exist_ok=True)
        if resume and last_pt.exists():
            YOLO(str(last_pt)).train(resume=True)
        else:
            if resume:
                print(f"[finetune] {last_pt} not found; starting fresh from {init_weights}")
            data_yaml = (local_dir / "data.yaml") if (local_dir is not None and (local_dir / "data.yaml").exists()) else (exp_dir / "data.yaml")
            args = dict(data=str(data_yaml), epochs=f["epochs"], imgsz=f["imgsz"], batch=f["batch"],
                        optimizer=f["optimizer"], lr0=f["lr0"], lrf=f["lrf"], warmup_epochs=f["warmup_epochs"],
                        close_mosaic=f["close_mosaic"], patience=f["patience"], workers=f["workers"],
                        seed=cfg["seed"], project=str(train_project), name="train", exist_ok=True)
            for k in ("freeze", "cos_lr", "warmup_bias_lr", "mosaic"):
                if f.get(k) is not None:
                    args[k] = f[k]
            args.update(overrides)
            YOLO(str(init_weights)).train(**args)
    finally:
        if local_dir is not None and local_train.exists():
            shutil.copytree(local_train, drive_train, dirs_exist_ok=True)
            print(f"[finetune] synced {local_train} -> {drive_train}")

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
