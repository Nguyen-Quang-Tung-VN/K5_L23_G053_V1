"""Step 6 — Evaluate a model on D_test: COCO mAP overall, per slice, per class, + edge-case impact.

Outputs (<run_dir>/eval/):
  preds_test.csv.gz       cached predictions
  metrics_rows.csv        1 row per slice: mAP, mAP50, mAP75, APs/m/l, AR, ap_<class>...  (-> runs/results.csv)
  metrics.json            same, nested
  error_breakdown.json    counts of fn / tp_loose / fp_bg / fp_cls / fp_dup at conf_thr
  recall_breakdown.csv    recall per class x size x occluded x timeofday
  edge_case_impact.csv    which edge cases cost the most mAP (sorted)

Usage:
  python -m pipeline.evaluate --weights runs/baseline/train/weights/best.pt --round 0 --exp baseline
  python -m pipeline.evaluate --weights runs/round_1/E3_mix70/train/weights/best.pt --round 1 --exp E3_mix70
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.common import (Paths, all_slices, class_names, collect_results, load_config, load_preds,
                             load_split, predict_images, save_preds)
from pipeline.matching import analyze

METRIC_KEYS = ["mAP", "mAP50", "mAP75", "APs", "APm", "APl", "AR"]


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


# ----------------------------------------------------------------------------- COCO
def build_coco_gt(images: pd.DataFrame, boxes: pd.DataFrame, cfg):
    from pycocotools.coco import COCO

    W, H = cfg["image_size"]
    name2id = {n: i + 1 for i, n in enumerate(images["name"])}
    b = boxes[boxes["name"].isin(name2id)]
    anns = [{"id": k, "image_id": name2id[r.name], "category_id": int(r.cls) + 1,
             "bbox": [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1], "area": (r.x2 - r.x1) * (r.y2 - r.y1), "iscrowd": 0}
            for k, r in enumerate(b.itertuples(), 1)]
    coco = COCO()
    coco.dataset = {"images": [{"id": i, "file_name": n, "width": W, "height": H} for n, i in name2id.items()],
                    "annotations": anns,
                    "categories": [{"id": i + 1, "name": n} for i, n in enumerate(class_names(cfg))]}
    with quiet():
        coco.createIndex()
    return coco, name2id


def coco_eval_slices(coco_gt, name2id, preds: pd.DataFrame, slices: dict[str, list[int]], n_classes: int,
                     max_det: int = 300) -> dict:
    """Run COCOeval once on all images, then re-accumulate for each slice of image ids."""
    from pycocotools.cocoeval import COCOeval

    nan_row = {**{k: 0.0 for k in METRIC_KEYS}, "per_class": [0.0] * n_classes, "per_class_50": [0.0] * n_classes}
    p = preds[preds["name"].isin(name2id)]
    if len(p) == 0:                                    # model predicted nothing: zero scores, same schema
        return {s: {**nan_row, "n_images": len(ids)} for s, ids in slices.items()}
    arr = np.column_stack([p["name"].map(name2id), p["x1"], p["y1"], p["x2"] - p["x1"], p["y2"] - p["y1"],
                           p["conf"], p["cls"] + 1]).astype(float)
    with quiet():
        dt = coco_gt.loadRes(arr)
        E = COCOeval(coco_gt, dt, "bbox")
        E.params.maxDets = [1, 10, max_det]
        E.evaluate()
    all_ids = list(E._paramsEval.imgIds)
    out = {}
    for sname, ids in slices.items():
        keep = set(ids)
        p_slice = copy.deepcopy(E.params)
        # pycocotools indexes evalImgs by position -> keep the full order, blank out ids not in slice
        p_slice.imgIds = [i if i in keep else -1 for i in all_ids]
        with quiet():
            E.accumulate(p_slice)
        # compute from the arrays directly: summarize() hard-codes maxDets=100 for some stats
        prec = E.eval["precision"]  # [T, R, K, A, M]  A: all, small, medium, large ; M: last = max_det
        rec = E.eval["recall"]      # [T, K, A, M]

        def mean_valid(x):
            x = x[x > -1]
            return float(x.mean()) if x.size else float("nan")

        s = [mean_valid(prec[:, :, :, 0, -1]), mean_valid(prec[0, :, :, 0, -1]), mean_valid(prec[5, :, :, 0, -1]),
             mean_valid(prec[:, :, :, 1, -1]), mean_valid(prec[:, :, :, 2, -1]), mean_valid(prec[:, :, :, 3, -1]),
             0, 0, mean_valid(rec[:, :, 0, -1])]
        per_class, per_class_50 = [], []
        for k in range(n_classes):
            v = prec[:, :, k, 0, -1]
            v = v[v > -1]
            per_class.append(float(v.mean()) if v.size else float("nan"))
            v50 = prec[0, :, k, 0, -1]
            v50 = v50[v50 > -1]
            per_class_50.append(float(v50.mean()) if v50.size else float("nan"))
        out[sname] = {"mAP": s[0], "mAP50": s[1], "mAP75": s[2], "APs": s[3], "APm": s[4], "APl": s[5],
                      "AR": s[8], "per_class": per_class, "per_class_50": per_class_50, "n_images": len(ids)}
    return out


# ----------------------------------------------------------------------------- analysis
def size_bucket(area: pd.Series) -> pd.Series:
    return pd.cut(area, [0, 32 ** 2, 96 ** 2, np.inf], labels=["small", "medium", "large"], right=False)


def recall_breakdown(gt_out: pd.DataFrame, images: pd.DataFrame, cfg) -> pd.DataFrame:
    names = class_names(cfg)
    g = gt_out.merge(images[["name", "timeofday", "weather"]], on="name", how="left")
    g["found"] = g["status"].isin(["tp", "tp_loose"])
    g["size"] = size_bucket(g["area"]).astype(str)
    g["class"] = g["cls"].map(dict(enumerate(names)))
    rows = []
    for dim in ["class", "size", "occluded", "truncated", "timeofday", "weather"]:
        for key, sub in g.groupby(dim, observed=True):
            rows.append({"dim": dim, "key": str(key), "n_boxes": len(sub), "share": len(sub) / len(g),
                         "recall": sub["found"].mean()})
    return pd.DataFrame(rows)


def edge_case_impact(metrics: dict, rec: pd.DataFrame, images_n: int, cfg) -> pd.DataFrame:
    names = class_names(cfg)
    primary = cfg.get("winner_metric", "mAP50")
    if primary not in metrics["all"]:
        primary = "mAP"
    rows = []
    m_all = metrics["all"][primary]
    for s, m in metrics.items():
        if s == "all" or m["n_images"] == 0:
            continue
        share = m["n_images"] / images_n
        rows.append({"type": "image_slice", "edge_case": s, "metric": primary, "value": m[primary],
                     "reference": m_all, "share": share, "impact": (m_all - m[primary]) * share})
    pc_key = "per_class_50" if primary == "mAP50" and "per_class_50" in metrics["all"] else "per_class"
    pc_metric = "AP50" if pc_key == "per_class_50" else "AP"
    pcs = np.array(metrics["all"][pc_key], dtype=float)
    valid = ~np.isnan(pcs)
    mean_ap = pcs[valid].mean() if valid.any() else 0.0
    for n, ap in zip(names, pcs):
        if np.isnan(ap):
            continue
        rows.append({"type": "class", "edge_case": n, "metric": pc_metric, "value": ap, "reference": mean_ap,
                     "share": 1 / valid.sum(), "impact": (mean_ap - ap) / valid.sum()})
    r_all = rec.loc[rec["dim"] == "class"].eval("recall * n_boxes").sum() / rec.loc[rec["dim"] == "class", "n_boxes"].sum()
    for r in rec[rec["dim"].isin(["size", "occluded", "truncated", "timeofday", "weather"])].itertuples():
        rows.append({"type": f"box_{r.dim}", "edge_case": f"{r.dim}={r.key}", "metric": "recall@conf_thr",
                     "value": r.recall, "reference": r_all, "share": r.share, "impact": (r_all - r.recall) * r.share})
    return pd.DataFrame(rows).sort_values("impact", ascending=False).reset_index(drop=True)


def _local_eval_dir(drive_dir: Path, rnd: int, exp: str) -> Path | None:
    """Write eval artifacts locally in /content/work when target is on Google Drive to avoid FUSE OSError."""
    work = Path("/content/work")
    if drive_dir.as_posix().startswith("/content/drive/") and work.is_dir():
        sub = "baseline" if rnd == 0 else f"round_{rnd}/{exp}"
        return work / "runs" / sub / "eval"
    return None


# ----------------------------------------------------------------------------- main
def run(cfg: dict, weights, rnd: int, exp: str, preds: pd.DataFrame | None = None, out_dir: Path | None = None,
        repredict: bool = False) -> dict:
    paths = Paths(cfg)
    ecfg, mcfg = cfg["eval"], cfg["mining"]
    names = class_names(cfg)
    drive_dir = out_dir if out_dir is not None else (
        (paths.runs / "baseline" / "eval") if rnd == 0 else (paths.round_dir(rnd) / exp / "eval")
    )
    local_dir = _local_eval_dir(drive_dir, rnd, exp)
    work_dir = local_dir if local_dir is not None else drive_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    images, boxes = load_split(paths, "test")
    pred_file = work_dir / "preds_test.csv.gz"
    drive_pred = drive_dir / "preds_test.csv.gz"
    try:
        if preds is None:
            if pred_file.exists() and not repredict:
                preds = load_preds(pred_file)
            elif local_dir is not None and drive_pred.exists() and not repredict:
                shutil.copyfile(drive_pred, pred_file)
                preds = load_preds(pred_file)
            else:
                preds = predict_images(weights, [paths.image_path("test", n) for n in images["name"]],
                                       imgsz=ecfg["imgsz"], conf=ecfg["conf"], max_det=ecfg["max_det"],
                                       batch=ecfg["batch"], chunk=ecfg.get("chunk", 1000))
                save_preds(preds, pred_file)
        else:
            save_preds(preds, pred_file)  # keep a copy: pipeline.significance needs every model's test predictions

        coco_gt, name2id = build_coco_gt(images, boxes, cfg)
        masks = all_slices(images, cfg)
        slice_ids = {s: [name2id[n] for n in images.loc[m, "name"]] for s, m in masks.items()}
        metrics = coco_eval_slices(coco_gt, name2id, preds, slice_ids, len(names), ecfg["max_det"])

        rows = []
        for s, m in metrics.items():
            row = {"round": rnd, "exp": exp, "slice": s, "n_images": m["n_images"], **{k: m[k] for k in METRIC_KEYS}}
            row.update({f"ap_{n.replace(' ', '_')}": v for n, v in zip(names, m["per_class"])})
            row.update({f"ap50_{n.replace(' ', '_')}": v for n, v in zip(names, m["per_class_50"])})
            row["weights"] = str(weights)
            rows.append(row)
        pd.DataFrame(rows).to_csv(work_dir / "metrics_rows.csv", index=False)
        (work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

        gt_out, pr_out = analyze(boxes, preds, mcfg["conf_thr"], mcfg["iou_match"], mcfg["iou_good"])
        breakdown = {"gt": gt_out["status"].value_counts().to_dict(), "pred": pr_out["status"].value_counts().to_dict(),
                     "conf_thr": mcfg["conf_thr"]}
        (work_dir / "error_breakdown.json").write_text(json.dumps(breakdown, indent=2))
        rec = recall_breakdown(gt_out, images, cfg)
        rec.to_csv(work_dir / "recall_breakdown.csv", index=False)
        impact = edge_case_impact(metrics, rec, len(images), cfg)
        impact.to_csv(work_dir / "edge_case_impact.csv", index=False)
    finally:
        if local_dir is not None and local_dir.exists():
            drive_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(local_dir, drive_dir, dirs_exist_ok=True, copy_function=shutil.copyfile)
            print(f"[eval] synced {local_dir} -> {drive_dir}")

    collect_results(paths)
    a, h, n = metrics["all"], metrics.get("test_hard", {}), metrics.get("test_normal", {})
    print(f"[eval] {exp} (round {rnd}): mAP50={a['mAP50']:.4f} mAP={a['mAP']:.4f} | "
          f"test_hard mAP50={h.get('mAP50', float('nan')):.4f} mAP={h.get('mAP', float('nan')):.4f} | "
          f"test_normal mAP50={n.get('mAP50', float('nan')):.4f} mAP={n.get('mAP', float('nan')):.4f}")
    print("[eval] top edge cases by impact:\n", impact.head(8)[["type", "edge_case", "value", "impact"]])
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--repredict", action="store_true")
    a = ap.parse_args()
    run(load_config(a.config), a.weights, a.round, a.exp, repredict=a.repredict)


if __name__ == "__main__":
    main()
