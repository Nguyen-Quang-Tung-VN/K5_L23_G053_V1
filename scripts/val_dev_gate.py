"""Validation Gate on independent D_dev (2,000 images) to cross-check model rankings
without relying on D_test for model/winner selection.

Evaluates all available `best.pt` weights on D_dev and compares rank order against D_test
using `cfg['winner_metric']` (`mAP50` on V1).

Output:
  runs/diagnostics/dev_validation_gate.csv

Usage:
  python scripts/val_dev_gate.py [--batch 8] [--workers 2]
"""
from __future__ import annotations

import argparse
import gc
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.common import Paths, collect_results, is_active_exp_dir, load_config, names_yaml_dict  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    from ultralytics import YOLO, settings

    for k in ("wandb", "mlflow", "tensorboard", "clearml", "comet", "dvc", "raytune"):
        if k in settings:
            settings.update({k: False})

    cfg = load_config(a.config)
    primary = str(cfg.get("winner_metric", "mAP50"))
    paths = Paths(cfg)
    out_dir = paths.runs / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_proj = Path(tempfile.mkdtemp(prefix="dev_gate_"))
    dev_yaml = tmp_proj / "_dev_val_gate.yaml"
    data_spec = {
        "path": str(paths.yolo),
        "train": str(paths.split_images_dir("base").as_posix()),
        "val": str(paths.split_images_dir("dev").as_posix()),
        "names": names_yaml_dict(cfg),
    }
    dev_yaml.write_text(yaml.safe_dump(data_spec, sort_keys=False, allow_unicode=True), encoding="utf-8")

    found: dict[tuple[int, str], Path] = {}
    if paths.baseline_weights().exists():
        found[(0, "baseline")] = paths.baseline_weights()
    for base_runs in [paths.runs, Path("/content/work/runs")]:
        if not base_runs.is_dir():
            continue
        for w in sorted(base_runs.glob("round_*/*/train/weights/best.pt")):
            rnd = int(w.parents[3].name.split("_")[1])
            exp = w.parents[2].name
            if is_active_exp_dir(exp):
                found[(rnd, exp)] = w
    models: list[tuple[int, str, Path]] = [(r, e, p) for (r, e), p in sorted(found.items())]

    res_df = collect_results(paths)
    test_map = {}
    if not res_df.empty:
        sub = res_df[res_df["slice"] == "all"]
        for r in sub.itertuples():
            test_map[(int(r.round), str(r.exp))] = (round(float(r.mAP) * 100, 2), round(float(r.mAP50) * 100, 2))

    rows = []
    for rnd, exp, wpath in models:
        lbl = "Baseline" if rnd == 0 else f"R{rnd} {exp}"
        print(f"[dev_gate] validating {lbl} on D_dev: {wpath}")
        m = YOLO(str(wpath))
        metrics = m.val(
            data=str(dev_yaml),
            split="val",
            imgsz=cfg["eval"]["imgsz"],
            batch=a.batch,
            workers=a.workers,
            plots=False,
            save_json=False,
            project=str(tmp_proj),
            name=f"r{rnd}_{exp}",
            exist_ok=True,
            verbose=False,
        )
        dev_m = round(float(metrics.box.map) * 100.0, 2)
        dev_m50 = round(float(metrics.box.map50) * 100.0, 2)
        tm, tm50 = test_map.get((rnd, exp), (float("nan"), float("nan")))
        rows.append({
            "round": rnd,
            "exp": exp,
            "label": lbl,
            "dev_mAP50": dev_m50,
            "dev_mAP": dev_m,
            "test_mAP50": tm50,
            "test_mAP": tm,
        })
        print(f"  -> {lbl:24s} | D_dev mAP50={dev_m50:.2f}% (mAP={dev_m:.2f}%) | D_test mAP50={tm50:.2f}% (mAP={tm:.2f}%)")
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not rows:
        print("[dev_gate] no weights found.")
        return

    dev_col = "dev_mAP50" if primary == "mAP50" else "dev_mAP"
    test_col = "test_mAP50" if primary == "mAP50" else "test_mAP"
    df = pd.DataFrame(rows).sort_values(dev_col, ascending=False).reset_index(drop=True)
    df.insert(0, "rank_dev", range(1, len(df) + 1))
    df["rank_test"] = df[test_col].rank(ascending=False, method="min").astype("Int64")
    df["top1_agree"] = (df["rank_dev"] == 1) & (df["rank_test"] == 1)

    out_csv = out_dir / "dev_validation_gate.csv"
    tmp_csv = tmp_proj / "dev_validation_gate.csv"
    df.to_csv(tmp_csv, index=False)
    shutil.copyfile(tmp_csv, out_csv)
    shutil.rmtree(tmp_proj, ignore_errors=True)
    print(f"\n=== D_DEV VALIDATION GATE SUMMARY ({primary}) -> {out_csv} ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
