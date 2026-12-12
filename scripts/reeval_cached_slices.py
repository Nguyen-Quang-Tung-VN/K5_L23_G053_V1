"""Re-evaluate already-predicted models on D_test using cached preds_test.csv.gz (ZERO GPU needed).

Populates new slices (such as `test_normal`) retroactively into every existing
`eval/metrics_rows.csv`, `eval/metrics.json`, and `runs/results.csv`.

Usage:
  python scripts/reeval_cached_slices.py [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import evaluate, finetune  # noqa: E402
from pipeline.common import Paths, collect_results, is_active_exp_dir, load_config  # noqa: E402


def discover_cached_evals(paths: Paths) -> list[tuple[int, str, Path]]:
    items: list[tuple[int, str, Path]] = []
    b = paths.runs / "baseline" / "eval" / "preds_test.csv.gz"
    if b.exists():
        items.append((0, "baseline", b))
    for rdir in sorted(paths.runs.glob("round_*")):
        try:
            rnd = int(rdir.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        for p in sorted(rdir.glob("*/eval/preds_test.csv.gz")):
            if is_active_exp_dir(p.parent.parent.name):
                items.append((rnd, p.parent.parent.name, p))
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--force", action="store_true", help="re-accumulate even if test_normal already exists")
    a = ap.parse_args()

    cfg = load_config(a.config)
    paths = Paths(cfg)
    items = discover_cached_evals(paths)
    if not items:
        raise SystemExit(f"No cached preds_test.csv.gz found under {paths.runs}")

    for rnd, exp, pred_f in items:
        mcsv = pred_f.parent / "metrics_rows.csv"
        if mcsv.exists() and not a.force:
            cur = pd.read_csv(mcsv)
            if "test_normal" in set(cur["slice"]):
                print(f"[skip] R{rnd} {exp}: already has test_normal")
                continue
        w = paths.baseline_weights() if rnd == 0 else finetune.exp_weights(paths, rnd, exp)
        print(f"[reeval] R{rnd} {exp} from cached {pred_f.name} (CPU only)...")
        evaluate.run(cfg, w, rnd, exp, repredict=False)

    df = collect_results(paths)
    if not df.empty:
        piv = df[df["slice"].isin(["all", "test_hard", "test_normal"])].pivot_table(
            index=["round", "exp"], columns="slice", values=["mAP50", "mAP"]
        ) * 100.0
        print("\n=== UPDATED SUMMARY (%, with test_normal) ===")
        print(piv.round(2).to_string())


if __name__ == "__main__":
    main()
