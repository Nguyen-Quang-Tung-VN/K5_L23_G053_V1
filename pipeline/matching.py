"""Match predictions to ground truth per image and label every box with an error type.

GT status   : tp | tp_loose (IoU in [iou_match, iou_good)) | fn
Pred status : tp | tp_loose | fp_cls (on a GT of another class) | fp_dup (on an already-matched GT) | fp_bg
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_image(gt_xyxy, gt_cls, pr_xyxy, pr_cls, pr_conf, iou_match=0.5, iou_good=0.75):
    n_gt, n_pr = len(gt_cls), len(pr_cls)
    gt_status = np.full(n_gt, "fn", dtype=object)
    gt_iou = np.zeros(n_gt)
    gt_conf = np.zeros(n_gt)
    pr_status = np.full(n_pr, "fp_bg", dtype=object)
    if n_pr == 0 or n_gt == 0:
        return gt_status, gt_iou, gt_conf, pr_status
    ious = iou_matrix(pr_xyxy, gt_xyxy)  # (n_pr, n_gt)
    matched = np.zeros(n_gt, dtype=bool)
    for i in np.argsort(-pr_conf, kind="stable"):
        same = gt_cls == pr_cls[i]
        cand = np.where(same & ~matched, ious[i], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= iou_match:
            matched[j] = True
            st = "tp" if cand[j] >= iou_good else "tp_loose"
            gt_status[j], gt_iou[j], gt_conf[j], pr_status[i] = st, cand[j], pr_conf[i], st
        elif np.max(np.where(~same, ious[i], 0.0), initial=0.0) >= iou_match:
            pr_status[i] = "fp_cls"
        elif np.max(np.where(same, ious[i], 0.0), initial=0.0) >= iou_match:
            pr_status[i] = "fp_dup"
    return gt_status, gt_iou, gt_conf, pr_status


def analyze(gt: pd.DataFrame, preds: pd.DataFrame, conf_thr=0.3, iou_match=0.5, iou_good=0.75,
            names=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label every GT box and every prediction (conf >= conf_thr) over a set of images.

    names: images to analyse (default: all images that appear in gt or preds).
    Returns (gt_out with status/iou/conf columns, pred_out with status column).
    """
    preds = preds[preds["conf"] >= conf_thr]
    if names is not None:
        names = set(names)
        gt = gt[gt["name"].isin(names)]
        preds = preds[preds["name"].isin(names)]
    gt = gt.reset_index(drop=True)
    preds = preds.reset_index(drop=True)
    g_idx = gt.groupby("name").indices
    p_idx = preds.groupby("name").indices
    cols = ["x1", "y1", "x2", "y2"]
    G, P = gt[cols].to_numpy(float), preds[cols].to_numpy(float)
    gc, pc, pf = gt["cls"].to_numpy(), preds["cls"].to_numpy(), preds["conf"].to_numpy(float)

    gs = np.full(len(gt), "fn", dtype=object)
    gi, gf = np.zeros(len(gt)), np.zeros(len(gt))
    ps = np.full(len(preds), "fp_bg", dtype=object)
    empty = np.array([], dtype=int)
    for name in set(g_idx) | set(p_idx):
        a, b = g_idx.get(name, empty), p_idx.get(name, empty)
        s, i, f, st = match_image(G[a], gc[a], P[b], pc[b], pf[b], iou_match, iou_good)
        gs[a], gi[a], gf[a], ps[b] = s, i, f, st
    gt_out = gt.assign(status=gs, iou=gi, match_conf=gf)
    pred_out = preds.assign(status=ps)
    return gt_out, pred_out
