"""Step 7 — Is the difference real? Paired bootstrap confidence intervals for mAP on D_test.

Resample TEST IMAGES with replacement (same resample for every model -> paired), recompute COCO
mAP@0.5:0.95 for each model, and report the 95% CI of the difference  exp - reference.
If the CI does not contain 0 the difference is unlikely to come from which test images we happened to have.

Note: this measures uncertainty from the TEST SET, not from training randomness (seed). For seed variance,
train the same experiment twice under two names and compare (see docs/04).

Exact COCO matching is reused: COCOeval.evaluate() runs ONCE per model; every resample only re-weights the
per-image match results and re-does the precision/recall accumulation (101-point interpolation, IoU .50:.95,
area=all, maxDets=eval.max_det) — same formula as pycocotools.accumulate.

Inputs : runs/baseline/eval/preds_test.csv.gz, runs/round_r/<exp>/eval/preds_test.csv.gz
Outputs: runs/round_r/significance/bootstrap_ci.csv   (slice, exp, reference, mAP, delta, ci_low, ci_high, p, significant)
         runs/round_r/significance/bootstrap_ci.md    (same, readable — paste into the report)

Usage:  python -m pipeline.significance --round 1 [--n-boot 1000]
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.common import Paths, all_slices, class_names, find_run_file, find_winner_file, is_active_exp_dir, load_config, load_preds, load_split
from pipeline.evaluate import build_coco_gt, quiet

REC_THRS = np.linspace(0.0, 1.0, 101)


# ----------------------------------------------------------------------------- per-model match tables
class MatchTable:
    """Per class: detections sorted by score with their image index and TP/FP flags at 10 IoU thresholds."""

    def __init__(self, coco_gt, name2id: dict, preds: pd.DataFrame, n_classes: int, max_det: int):
        from pycocotools.cocoeval import COCOeval

        p = preds[preds["name"].isin(name2id)]
        arr = np.column_stack([p["name"].map(name2id), p["x1"], p["y1"], p["x2"] - p["x1"], p["y2"] - p["y1"],
                               p["conf"], p["cls"] + 1]).astype(float)
        with quiet():
            dt = coco_gt.loadRes(arr) if len(arr) else coco_gt.loadRes(np.zeros((0, 7)))
            E = COCOeval(coco_gt, dt, "bbox")
            E.params.maxDets = [max_det]
            E.params.areaRng, E.params.areaRngLbl = [[0, 1e10]], ["all"]   # only area=all is needed -> 4x faster
            E.evaluate()
        img_ids = list(E.params.imgIds)
        I = len(img_ids)
        self.n_images = I
        self.img_index = {i: k for k, i in enumerate(img_ids)}
        self.classes = []
        for k in range(n_classes):
            npos = np.zeros(I)
            sc, im, tp, fp = [], [], [], []
            for i in range(I):
                e = E.evalImgs[k * I + i]
                if e is None:
                    continue
                gi = np.asarray(e["gtIgnore"], dtype=bool)
                npos[i] = (~gi).sum()
                d = len(e["dtScores"])
                if d == 0:
                    continue
                dm = np.asarray(e["dtMatches"])[:, :d] > 0
                di = np.asarray(e["dtIgnore"])[:, :d].astype(bool)
                sc.append(np.asarray(e["dtScores"]))
                im.append(np.full(d, i))
                tp.append((dm & ~di).T)
                fp.append((~dm & ~di).T)
            if sc:
                sc, im = np.concatenate(sc), np.concatenate(im)
                tp, fp = np.concatenate(tp).astype(np.float32), np.concatenate(fp).astype(np.float32)
                order = np.argsort(-sc, kind="mergesort")          # same tie-break as pycocotools
                im, tp, fp = im[order], tp[order], fp[order]
                last = np.flatnonzero(tp.any(axis=1))              # trailing FPs never change AP -> drop
                cut = last[-1] + 1 if last.size else 0
                im, tp, fp = im[:cut], tp[:cut], fp[:cut]
            else:
                im, tp, fp = np.zeros(0, int), np.zeros((0, 10), np.float32), np.zeros((0, 10), np.float32)
            self.classes.append((npos, im, tp, fp))

    def score(self, w: np.ndarray, metric: str = "mAP") -> float:
        """COCO mAP (IoU .50:.95), mAP50 (IoU .50), or mAP75 (IoU .75) with image weights w."""
        if metric == "mAP50":
            t_indices = (0,)
        elif metric == "mAP75":
            t_indices = (5,)
        else:
            t_indices = None
        aps = []
        for npos, im, tp, fp in self.classes:
            n = float(np.dot(w, npos))
            if n <= 0:
                continue                                           # class absent from sample -> skipped (like COCO)
            if len(im) == 0:
                aps.append(0.0)
                continue
            m = w[im][:, None]
            # float64 like pycocotools: float32 recall can land on the other side of a 0.01 recall threshold
            tpc = np.cumsum(tp * m, axis=0, dtype=np.float64)
            fpc = np.cumsum(fp * m, axis=0, dtype=np.float64)
            rc = tpc / n
            pr = tpc / (tpc + fpc + np.spacing(1))
            pr = np.maximum.accumulate(pr[::-1], axis=0)[::-1]     # precision envelope
            ap_t = []
            for t in (t_indices if t_indices is not None else range(tp.shape[1])):
                idx = np.searchsorted(rc[:, t], REC_THRS, side="left")
                q = np.where(idx < len(rc), pr[np.minimum(idx, len(rc) - 1), t], 0.0)
                ap_t.append(q.mean())
            aps.append(float(np.mean(ap_t)))
        return float(np.mean(aps)) if aps else float("nan")

    def mAP(self, w: np.ndarray) -> float:
        """mAP@0.5:0.95 with image weights w (counts from the resample; 0 = image not in sample)."""
        return self.score(w, "mAP")


# ----------------------------------------------------------------------------- discovery
def find_models(cfg, paths: Paths, rnd: int) -> dict[str, Path]:
    """name -> preds_test.csv.gz for: baseline, previous-round winner, every exp of this round."""
    models = {}
    f = paths.runs / "baseline" / "eval" / "preds_test.csv.gz"
    if f.exists():
        models["baseline"] = f
    if rnd > 1:
        wf = find_winner_file(paths, rnd - 1)
        if wf is not None:
            w = json.loads(wf.read_text(encoding="utf-8"))
            f = find_run_file(paths, f"round_{rnd - 1}", w["exp"], "eval", "preds_test.csv.gz")
            if f.exists():
                models[f"R{rnd - 1}_{w['exp']}"] = f
    for root_r in [paths.round_dir(rnd), Path("/content/work/runs") / f"round_{rnd}"]:
        if root_r.is_dir():
            for f in sorted(root_r.glob("*/eval/preds_test.csv.gz")):
                if is_active_exp_dir(f.parent.parent.name):
                    models[f.parent.parent.name] = f
    return models


# ----------------------------------------------------------------------------- main
def run(cfg: dict, rnd: int, n_boot: int | None = None, slices: list[str] | None = None,
        preds: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    paths = Paths(cfg)
    scfg = cfg.get("significance") or {}
    metric = cfg.get("winner_metric", "mAP")
    n_boot = int(n_boot or scfg.get("n_boot", 1000))
    drive_out = paths.round_dir(rnd) / "significance"
    work = Path("/content/work")
    local_out = (work / "runs" / f"round_{rnd}" / "significance") if (
        drive_out.as_posix().startswith("/content/drive/") and work.is_dir()
    ) else None
    out = local_out if local_out is not None else drive_out
    out.mkdir(parents=True, exist_ok=True)

    images, boxes = load_split(paths, "test")
    coco_gt, name2id = build_coco_gt(images, boxes, cfg)
    if preds is None:
        preds = {k: load_preds(f) for k, f in find_models(cfg, paths, rnd).items()}
    if len(preds) < 2:
        raise SystemExit(f"need >= 2 evaluated models for round {rnd}, found {list(preds)}")

    prev_pref = f"R{rnd - 1}_"
    refs = [r for r in scfg.get("reference", ["E1_random", "baseline"]) if r in preds]
    refs += [k for k in preds if k.startswith(prev_pref)]
    exps = [k for k in preds if k != "baseline" and not k.startswith(prev_pref)]
    print(f"[significance] round {rnd}: models={list(preds)} refs={refs} n_boot={n_boot}")

    t0 = time.time()
    tables = {k: MatchTable(coco_gt, name2id, p, len(class_names(cfg)), cfg["eval"]["max_det"])
              for k, p in preds.items()}
    print(f"[significance] COCO matching done in {time.time() - t0:.0f}s")

    any_t = next(iter(tables.values()))
    masks = all_slices(images, cfg)
    slices = slices or scfg.get("slices", ["all", "test_hard"])
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for s in [s for s in slices if s in masks]:
        idx = np.array([any_t.img_index[name2id[n]] for n in images.loc[masks[s], "name"]])
        if len(idx) == 0:
            continue
        w0 = np.zeros(any_t.n_images)
        w0[idx] = 1
        point = {k: t.score(w0, metric) for k, t in tables.items()}
        point_map = {k: t.score(w0, "mAP") for k, t in tables.items()}
        boot = {k: np.empty(n_boot) for k in tables}
        t0 = time.time()
        for b in range(n_boot):
            w = np.bincount(rng.choice(idx, size=len(idx), replace=True), minlength=any_t.n_images).astype(float)
            for k, t in tables.items():
                boot[k][b] = t.score(w, metric)
        print(f"[significance] slice={s} ({len(idx)} images, {metric}): {n_boot} resamples in {time.time() - t0:.0f}s")
        for e in exps:
            lo_m, hi_m = np.nanpercentile(boot[e], [2.5, 97.5])
            for r in refs:
                if r == e:
                    continue
                d = boot[e] - boot[r]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                rows.append({"round": rnd, "slice": s, "n_images": len(idx), "exp": e, "reference": r,
                             "metric": metric,
                             metric: point[e], f"{metric}_ci_low": lo_m, f"{metric}_ci_high": hi_m,
                             f"{metric}_ref": point[r],
                             "mAP": point_map[e], "mAP_ref": point_map[r],
                             "delta": point[e] - point[r], "ci_low": lo, "ci_high": hi,
                             "p_le_0": float(np.mean(d <= 0)),     # one-sided bootstrap p for "exp > ref"
                             "significant": bool(lo > 0 or hi < 0), "n_boot": n_boot})
    df = pd.DataFrame(rows)
    df.to_csv(out / "bootstrap_ci.csv", index=False)

    # sanity: point estimates should equal evaluate.py's metric (same matching, same formula)
    res_f = paths.results_csv
    if res_f.exists() and len(df):
        res = pd.read_csv(res_f)
        chk = df[["slice", "exp", metric]].drop_duplicates().merge(
            res[res["round"] == rnd][["slice", "exp", metric]], on=["slice", "exp"], suffixes=("", "_eval"))
        if len(chk):
            print(f"[significance] max |{metric} - evaluate.py {metric}| = {(chk[metric] - chk[f'{metric}_eval']).abs().max():.5f}")

    lines = [f"# Paired bootstrap — round {rnd} ({n_boot} resamples of D_test images, 95% CI)", "",
             f"Metric: **{metric}**. Δ = {metric}(exp) − {metric}(ref), in points ×100. ✔ = CI excludes 0.", "",
             f"| slice | exp | ref | {metric} exp | {metric} ref | Δ | 95% CI | p(Δ≤0) | |", "|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        val_e = getattr(r, metric)
        val_r = getattr(r, f"{metric}_ref")
        lines.append(f"| {r.slice} | {r.exp} | {r.reference} | {val_e * 100:.2f} | {val_r * 100:.2f} | "
                     f"{r.delta * 100:+.2f} | [{r.ci_low * 100:+.2f}, {r.ci_high * 100:+.2f}] | {r.p_le_0:.3f} | "
                     f"{'✔' if r.significant else ''} |")
    (out / "bootstrap_ci.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if local_out is not None and local_out.exists():
        drive_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_out, drive_out, dirs_exist_ok=True, copy_function=shutil.copyfile)
        print(f"[significance] synced {local_out} -> {drive_out}")
    if len(df):
        print(df[df["slice"] == df["slice"].iloc[0]][["exp", "reference", "delta", "ci_low", "ci_high",
                                                      "significant"]].round(4).to_string(index=False))
    print(f"[significance] -> {drive_out / 'bootstrap_ci.csv'}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--n-boot", type=int)
    ap.add_argument("--slices", help="comma-separated, default from config")
    a = ap.parse_args()
    run(load_config(a.config), a.round, a.n_boot, a.slices.split(",") if a.slices else None)


if __name__ == "__main__":
    main()
