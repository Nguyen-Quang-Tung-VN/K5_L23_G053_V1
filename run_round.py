"""One command = one round of the hard-example loop.

    mine -> build -> review -> train -> eval -> winner -> significance

Examples:
  python run_round.py --round 1                                   # whole round, all experiments
  python run_round.py --round 1 --steps mine,build,review         # one person prepares data for everyone
  python run_round.py --round 1 --steps train,eval --exp E2_hard100   # each Colab account trains one exp
  python run_round.py --round 1 --steps train,eval --exp E1_random --batch 16 --chunk 200   # T4 (16 GB)
  python run_round.py --round 1 --steps winner,significance       # pick the best config + 95% CIs
  python run_round.py --round 2                                   # starts from round-1 winner, skips used images
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import pandas as pd

from pipeline import build_mix, evaluate, finetune, mine, review, significance
from pipeline.common import Paths, collect_results, find_run_file, find_winner_file, load_config, read_list

ALL_STEPS = ["mine", "build", "review", "train", "eval", "winner", "significance"]


def read_winner(paths: Paths, rnd: int) -> dict:
    f = find_winner_file(paths, rnd)
    if f is None:
        raise SystemExit(f"{paths.round_dir(rnd) / 'winner.json'} not found — run `python run_round.py --round {rnd} --steps winner` first.")
    return json.loads(f.read_text(encoding="utf-8"))


def init_weights(paths: Paths, rnd: int) -> Path:
    if rnd == 1:
        return paths.baseline_weights()
    w = read_winner(paths, rnd - 1)
    p = Path(w["weights"])
    if p.exists():
        return p
    fallback = find_run_file(paths, f"round_{rnd - 1}", w["exp"], "train", "weights", "best.pt")
    return fallback if fallback.exists() else p


def used_images(paths: Paths, rnd: int) -> set[str]:
    """Pool images already consumed by the winning experiment of every earlier round."""
    used = set()
    for r in range(1, rnd):
        w = read_winner(paths, r)
        used |= set(read_list(find_run_file(paths, f"round_{r}", w["exp"], "new_images.txt")))
    return used


def round_experiments(cfg, paths: Paths, rnd: int) -> list[str]:
    exps = (cfg["rounds"].get(rnd) or {}).get("experiments") or ["auto"]
    if exps == ["auto"]:
        return [read_winner(paths, rnd - 1)["exp"]]
    return exps


def pick_winner(cfg, paths: Paths, rnd: int) -> dict:
    df = collect_results(paths)
    metric, sl = cfg["winner_metric"], cfg["winner_slice"]
    controls = [e for e, v in cfg["experiments"].items() if v.get("control")]  # E0 adds no data -> never "wins"
    cand = df[(df["round"] == rnd) & (df["slice"] == sl) & ~df["exp"].isin(controls)]
    cand = cand.sort_values(metric, ascending=False)
    if cand.empty:
        raise SystemExit(f"No eval results for round {rnd}.")
    best = cand.iloc[0]
    view_slices = [s for s in ["all", "test_hard", "test_normal"] if s in set(df["slice"])]
    view = df[(df["round"].isin([0, rnd])) & (df["slice"].isin(view_slices))]
    print(view.pivot_table(index="exp", columns="slice", values=["mAP50", "mAP"]).round(4))
    w = {"round": rnd, "exp": best["exp"], "weights": best["weights"], "metric": metric, "slice": sl,
         "value": float(best[metric])}
    out_f = paths.round_dir(rnd) / "winner.json"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    work = Path("/content/work")
    if out_f.as_posix().startswith("/content/drive/") and work.is_dir():
        tmp_f = work / "runs" / f"round_{rnd}" / "winner.json"
        tmp_f.parent.mkdir(parents=True, exist_ok=True)
        tmp_f.write_text(json.dumps(w, indent=2), encoding="utf-8")
        shutil.copyfile(tmp_f, out_f)
    else:
        out_f.write_text(json.dumps(w, indent=2), encoding="utf-8")
    print(f"[winner] round {rnd}: {w}")
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--steps", default=",".join(ALL_STEPS))
    ap.add_argument("--exp", help="comma-separated subset of experiments (for parallel Colab accounts)")
    ap.add_argument("--init", help="override init weights")
    ap.add_argument("--resume", action="store_true", help="resume an interrupted fine-tune")
    ap.add_argument("--batch", type=int, help="override finetune.batch (T4 / CUDA OOM -> 16); ignored by --resume")
    ap.add_argument("--chunk", type=int, help="override eval.chunk = images per predict call in mine/eval "
                                              "(T4 / low RAM -> 200)")
    ap.add_argument("--workers", type=int, help="override finetune.workers (Windows low pagefile -> 0)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.batch:
        cfg["finetune"]["batch"] = a.batch
    if a.chunk:
        cfg["eval"]["chunk"] = a.chunk
    if a.workers is not None:
        cfg["finetune"]["workers"] = a.workers
    paths = Paths(cfg)
    rnd = a.round
    rcfg = (cfg.get("rounds") or {}).get(rnd) or {}
    for k in ("lr0", "epochs", "patience", "batch", "imgsz", "close_mosaic", "mosaic"):
        if rcfg.get(k) is not None and not (k == "batch" and a.batch):
            cfg["finetune"][k] = rcfg[k]
    steps = [s.strip() for s in a.steps.split(",")]
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; choose from {ALL_STEPS}")
    exps = round_experiments(cfg, paths, rnd)
    if a.exp:
        exps = [e for e in exps if e in a.exp.split(",")] or a.exp.split(",")
    w0 = Path(a.init) if a.init else init_weights(paths, rnd)
    print(f"=== round {rnd} | init={w0} | experiments={exps} | steps={steps} | "
          f"imgsz={cfg['finetune']['imgsz']} lr0={cfg['finetune']['lr0']} epochs={cfg['finetune']['epochs']} | "
          f"finetune.batch={cfg['finetune']['batch']} eval.chunk={cfg['eval'].get('chunk', 1000)}")

    def _free_mem():
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    if "mine" in steps:
        mine.run(cfg, rnd, weights=w0, exclude=used_images(paths, rnd))
        _free_mem()
    if "build" in steps:
        scores_f = paths.round_dir(rnd) / "mining" / "hard_scores.csv"
        if not scores_f.exists():
            local_sc = Path("/content/work/runs") / f"round_{rnd}" / "mining" / "hard_scores.csv"
            if local_sc.exists():
                scores_f = local_sc
        scores = pd.read_csv(scores_f)
        for e in exps:
            build_mix.build(cfg, rnd, e, scores)
    if "review" in steps:
        review.render(cfg, rnd)
    if "train" in steps:
        for e in exps:
            finetune.run(cfg, rnd, e, w0, resume=a.resume)
            _free_mem()
    if "eval" in steps:
        for e in exps:
            w_eval = find_run_file(paths, f"round_{rnd}", e, "train", "weights", "best.pt")
            evaluate.run(cfg, w_eval, rnd, e)
            _free_mem()
    if "winner" in steps:
        pick_winner(cfg, paths, rnd)
    if "significance" in steps:
        significance.run(cfg, rnd)


if __name__ == "__main__":
    main()
