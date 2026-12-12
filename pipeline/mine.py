"""Step 3 — Mine hard examples: run the current model on D_pool and score every image.

Outputs (runs/round_r/mining/):
  preds_pool.csv.gz    raw predictions (conf >= pred_conf_save), cached
  hard_scores.csv      1 row/image, sorted by hard_score desc (+ tags timeofday, weather, has_rare...)
                       also unc_score = LABEL-FREE uncertainty score (predictions only, used by E5)
  gt_errors.csv.gz     every GT box with status (tp / tp_loose / fn)
  pred_errors.csv.gz   every prediction >= conf_thr with status (tp / fp_bg / fp_cls / fp_dup ...)
  mining_summary.json  error counts, FN rate per class, class weights

Usage:  python -m pipeline.mine --round 1 --weights runs/baseline/train/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.common import (Paths, class_names, load_config, load_preds, load_split, mining_class_weights,
                             predict_images, read_list, save_preds)
from pipeline.matching import analyze

TAG_COLS = ["name", "timeofday", "weather", "scene", "n_boxes", "n_small", "n_occluded", "has_rare"]


def compute_hard_scores(images: pd.DataFrame, gt: pd.DataFrame, preds: pd.DataFrame, w_c: np.ndarray,
                        mcfg: dict, small_area: float = 1024.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    gt_out, pr_out = analyze(gt, preds, mcfg["conf_thr"], mcfg["iou_match"], mcfg["iou_good"],
                             names=images["name"])
    w_gt = w_c[gt_out["cls"].to_numpy()].copy()
    small_boost = float(mcfg.get("small_fn_boost", 0.0))
    occ_boost = float(mcfg.get("occluded_fn_boost", 0.0))
    if small_boost and "area" in gt_out.columns:
        w_gt *= 1.0 + small_boost * (gt_out["area"].to_numpy(float) < small_area)
    if occ_boost and "occluded" in gt_out.columns:
        w_gt *= 1.0 + occ_boost * gt_out["occluded"].to_numpy(bool)
    gt_out["w"] = w_gt

    w_pr = w_c[pr_out["cls"].to_numpy()].copy()
    fp_noise_conf = float(mcfg.get("fp_noise_conf", 1.01))
    fp_noise_scale = float(mcfg.get("fp_noise_scale", 1.0))
    is_hi_fp = (pr_out["status"].to_numpy() == "fp_bg") & (pr_out["conf"].to_numpy(float) >= fp_noise_conf)
    if fp_noise_scale < 1.0:
        w_pr = np.where(is_hi_fp, w_pr * fp_noise_scale, w_pr)
    pr_out["w"] = w_pr

    def agg(df, statuses, label):
        d = df[df["status"].isin(statuses)].groupby("name")["w"].agg(["size", "sum"])
        return d.rename(columns={"size": f"n_{label}", "sum": f"w_{label}"})

    parts = [agg(gt_out, ["fn"], "fn"), agg(gt_out, ["tp_loose"], "loose"),
             agg(pr_out, ["fp_bg", "fp_dup"], "fp"), agg(pr_out, ["fp_cls"], "clsconf")]
    sc = images[[c for c in TAG_COLS if c in images.columns]].set_index("name")
    for p in parts:
        sc = sc.join(p, how="left")
    hi_fp_cnt = pr_out[is_hi_fp].groupby("name").size().rename("n_fp_hi")
    sc = sc.join(hi_fp_cnt, how="left").fillna(0)
    for c in [c for c in sc.columns if c.startswith("n_") and c not in ("n_boxes", "n_small", "n_occluded")]:
        sc[c] = sc[c].astype(int)

    raw = (mcfg["fn_weight"] * sc["w_fn"] + mcfg["fp_weight"] * sc["w_fp"]
           + mcfg["cls_conf_weight"] * sc["w_clsconf"] + mcfg["loc_weight"] * sc["w_loose"])
    frame_min = int(mcfg.get("fp_noise_frame_min", 0) or 0)
    frame_scale = float(mcfg.get("fp_noise_frame_scale", 1.0))
    if frame_min > 0 and frame_scale < 1.0:
        noisy_frame = (sc["n_fp_hi"] >= frame_min) & (sc["n_fn"] == 0)
        raw = np.where(noisy_frame, raw * frame_scale, raw)
    sc["raw_score"] = raw
    sc["hard_score"] = raw / np.sqrt(np.maximum(sc["n_boxes"], 1)) if mcfg["normalize"] == "sqrt_gt" else raw
    sc = sc.sort_values("hard_score", ascending=False).reset_index()
    sc.insert(1, "rank", np.arange(1, len(sc) + 1))
    return sc, gt_out, pr_out


def uncertainty_scores(names: pd.Series, preds: pd.DataFrame, w_c: np.ndarray, mcfg: dict) -> pd.Series:
    """Label-free hardness: what a real deployment can compute on UNLABELLED images.

    Each prediction with conf >= unc_conf_min adds w_c * 4*conf*(1-conf)  (peaks at conf=0.5 = model unsure).
    Normalised by sqrt(#confident predictions) like hard_score is by sqrt(#GT), so crowded images do not
    win just by having many boxes. Uses NO ground truth.
    """
    lo = float(mcfg.get("unc_conf_min", 0.10))
    p = preds[(preds["conf"] >= lo) & preds["name"].isin(set(names))]
    c = p["conf"].to_numpy()
    u = pd.Series(w_c[p["cls"].to_numpy().astype(int)] * 4 * c * (1 - c), index=p.index)
    raw = u.groupby(p["name"]).sum()
    n_conf = p[p["conf"] >= mcfg["conf_thr"]].groupby("name").size()
    out = raw / np.sqrt(np.maximum(n_conf.reindex(raw.index).fillna(0), 1))
    return out.reindex(names).fillna(0.0).rename("unc_score")


def summarize(gt_out, pr_out, w_c, cfg) -> dict:
    names = class_names(cfg)
    per_cls = gt_out.groupby("cls")["status"].apply(lambda s: float((s == "fn").mean()))
    return {
        "n_gt": int(len(gt_out)), "n_pred_at_conf_thr": int(len(pr_out)),
        "gt_status": gt_out["status"].value_counts().to_dict(),
        "pred_status": pr_out["status"].value_counts().to_dict(),
        "fn_rate_per_class": {names[int(k)]: round(v, 4) for k, v in per_cls.items()},
        "class_weights": {n: round(float(w), 4) for n, w in zip(names, w_c)},
        "class_weight_power": cfg["mining"]["class_weight_power"],
        "class_weight_cap": cfg["mining"].get("class_weight_cap"),
    }


def _local_mining_dir(drive_dir: Path, rnd: int) -> Path | None:
    """Write mining artifacts locally in /content/work when target is on Google Drive to avoid FUSE OSError."""
    work = Path("/content/work")
    if drive_dir.as_posix().startswith("/content/drive/") and work.is_dir():
        return work / "runs" / f"round_{rnd}" / "mining"
    return None


def run(cfg: dict, rnd: int, weights=None, exclude: set | None = None, preds: pd.DataFrame | None = None,
        repredict: bool = False) -> pd.DataFrame:
    paths = Paths(cfg)
    mcfg, ecfg = cfg["mining"], cfg["eval"]
    drive_dir = paths.round_dir(rnd) / "mining"
    local_dir = _local_mining_dir(drive_dir, rnd)
    out = local_dir if local_dir is not None else drive_dir
    out.mkdir(parents=True, exist_ok=True)

    images, gt = load_split(paths, "pool")
    exclude = exclude or set()
    images = images[~images["name"].isin(exclude)].reset_index(drop=True)
    print(f"[mine] round {rnd}: pool images = {len(images)} (excluded {len(exclude)})")

    pred_file = out / "preds_pool.csv.gz"
    drive_pred = drive_dir / "preds_pool.csv.gz"
    try:
        if preds is None:
            if pred_file.exists() and not repredict:
                preds = load_preds(pred_file)
            elif local_dir is not None and drive_pred.exists() and not repredict:
                shutil.copyfile(drive_pred, pred_file)
                preds = load_preds(pred_file)
            else:
                if weights is None:
                    raise ValueError("weights required to predict on pool")
                img_paths = [paths.image_path("pool", n) for n in images["name"]]
                preds = predict_images(weights, img_paths, imgsz=ecfg["imgsz"], conf=mcfg["pred_conf_save"],
                                       max_det=ecfg["max_det"], batch=ecfg["batch"], chunk=ecfg.get("chunk", 1000))
                save_preds(preds, pred_file)
        else:
            save_preds(preds, pred_file)

        _, base_boxes = load_split(paths, "base")
        w_c = mining_class_weights(base_boxes, cfg)
        scores, gt_out, pr_out = compute_hard_scores(images, gt, preds, w_c, mcfg, small_area=cfg["small_area"])
        scores["unc_score"] = uncertainty_scores(scores["name"], preds, w_c, mcfg).to_numpy()

        scores.to_csv(out / "hard_scores.csv", index=False)
        gt_out.to_csv(out / "gt_errors.csv.gz", index=False, compression="gzip")
        pr_out.to_csv(out / "pred_errors.csv.gz", index=False, compression="gzip")
        summary = summarize(gt_out, pr_out, w_c, cfg)
        summary.update({"round": rnd, "weights": str(weights), "n_pool_images": int(len(images)),
                        # how well the label-free score finds the same images as the label-based one
                        "spearman_unc_vs_hard": round(float(scores["unc_score"].corr(scores["hard_score"],
                                                                                    method="spearman")), 4)})
        (out / "mining_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        if local_dir is not None and local_dir.exists():
            drive_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(local_dir, drive_dir, dirs_exist_ok=True, copy_function=shutil.copyfile)
            print(f"[mine] synced {local_dir} -> {drive_dir}")

    print(f"[mine] top-5 hard:\n{scores.head(5)[['name', 'hard_score', 'n_fn', 'n_fp', 'timeofday']]}")
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--exclude", help="txt file with image names to skip")
    ap.add_argument("--repredict", action="store_true")
    a = ap.parse_args()
    run(load_config(a.config), a.round, a.weights, set(read_list(Path(a.exclude))) if a.exclude else None,
        repredict=a.repredict)


if __name__ == "__main__":
    main()
