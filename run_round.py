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
import json
from pathlib import Path

import pandas as pd

from pipeline import build_mix, evaluate, finetune, mine, review, significance
from pipeline.common import Paths, collect_results, load_config, read_list

ALL_STEPS = ["mine", "build", "review", "train", "eval", "winner", "significance"]


def read_winner(paths: Paths, rnd: int) -> dict:
    f = paths.round_dir(rnd) / "winner.json"
    if not f.exists():
        raise SystemExit(f"{f} not found — run `python run_round.py --round {rnd} --steps winner` first.")
    return json.loads(f.read_text())


def init_weights(paths: Paths, rnd: int) -> Path:
    return paths.baseline_weights() if rnd == 1 else Path(read_winner(paths, rnd - 1)["weights"])


def exp_init_weights(cfg: dict, paths: Paths, rnd: int, exp: str, override_init: str | None = None) -> Path:
    if override_init:
        return Path(override_init)
    init_exp = (cfg["experiments"].get(exp) or {}).get("init_exp")
    if init_exp:
        return paths.runs / init_exp / "train" / "weights" / "best.pt"
    return init_weights(paths, rnd)


def used_images(paths: Paths, rnd: int) -> set[str]:
    """Pool images already consumed by the winning experiment of every earlier round."""
    used = set()
    for r in range(1, rnd):
        w = read_winner(paths, r)
        used |= set(read_list(paths.round_dir(r) / w["exp"] / "new_images.txt"))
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
    exps = round_experiments(cfg, paths, rnd)
    cand = df[(df["round"] == rnd) & (df["slice"] == sl) & df["exp"].isin(exps) & ~df["exp"].isin(controls)]
    cand = cand.sort_values(metric, ascending=False)
    if cand.empty:
        raise SystemExit(f"No eval results for round {rnd}.")
    best = cand.iloc[0]
    view = df[(df["round"].isin([0, rnd])) & (df["exp"].isin(["baseline", *exps])) & (df["slice"].isin(["all", "test_hard"]))]
    print(view.pivot_table(index="exp", columns="slice", values=["mAP50", "mAP"]).round(4))
    w = {"round": rnd, "exp": best["exp"], "weights": best["weights"], "metric": metric, "slice": sl,
         "value": float(best[metric])}
    (paths.round_dir(rnd) / "winner.json").write_text(json.dumps(w, indent=2))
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
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.batch:
        cfg["finetune"]["batch"] = a.batch
    if a.chunk:
        cfg["eval"]["chunk"] = a.chunk
    paths = Paths(cfg)
    rnd = a.round
    steps = [s.strip() for s in a.steps.split(",")]
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; choose from {ALL_STEPS}")
    exps = round_experiments(cfg, paths, rnd)
    if a.exp:
        exps = [e for e in exps if e in a.exp.split(",")] or a.exp.split(",")
    print(f"=== round {rnd} | experiments={exps} | steps={steps} | "
          f"finetune.batch={cfg['finetune']['batch']} eval.chunk={cfg['eval'].get('chunk', 1000)} ===")

    if "mine" in steps:
        need_mine = [e for e in exps if cfg["experiments"][e]["source"] in ("hard", "uncertainty")]
        has_custom = any(cfg["experiments"][e].get("mining_tag") or cfg["experiments"][e].get("init_exp")
                         or cfg["experiments"][e].get("exclude_exp") for e in exps)
        if has_custom:
            seen: dict[tuple, str] = {}
            for e in need_mine:
                ec = cfg["experiments"][e]
                key = (ec.get("init_exp"), ec.get("exclude_exp"), ec.get("mining_tag"))
                if key in seen:
                    continue
                seen[key] = e
                w_m = exp_init_weights(cfg, paths, rnd, e, a.init)
                excl = (set(read_list(paths.runs / ec["exclude_exp"] / "new_images.txt"))
                        if ec.get("exclude_exp") else used_images(paths, rnd))
                m_dir = (paths.round_dir(rnd) / f"mining_{ec['mining_tag']}") if ec.get("mining_tag") else None
                mine.run(cfg, rnd, weights=w_m, exclude=excl, out_dir=m_dir)
        elif need_mine or not has_custom:
            w0 = exp_init_weights(cfg, paths, rnd, exps[0], a.init)
            mine.run(cfg, rnd, weights=w0, exclude=used_images(paths, rnd))
    if "build" in steps:
        for e in exps:
            build_mix.build(cfg, rnd, e)
    if "review" in steps:
        tags = list(dict.fromkeys(cfg["experiments"][e].get("mining_tag") for e in exps
                                  if cfg["experiments"][e]["source"] in ("hard", "uncertainty")))
        for tag in (tags or [None]):
            review.render(cfg, rnd, mdir=(paths.round_dir(rnd) / f"mining_{tag}") if tag else None)
    if "train" in steps:
        for e in exps:
            w_e = exp_init_weights(cfg, paths, rnd, e, a.init)
            finetune.run(cfg, rnd, e, w_e, resume=a.resume)
    if "eval" in steps:
        for e in exps:
            evaluate.run(cfg, finetune.exp_weights(paths, rnd, e), rnd, e)
    if "winner" in steps:
        pick_winner(cfg, paths, rnd)
    if "significance" in steps:
        significance.run(cfg, rnd)


if __name__ == "__main__":
    main()
