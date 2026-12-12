"""Export 3 ready-to-use static slide & QC artifacts:
  1. reports/figures/11_rescued_cases_grid.jpg   (4-row Baseline vs Champion FN->TP rescued showcase)
  2. reports/figures/12_suspected_noise_grid.jpg (+ runs/diagnostics/suspected_noise_grid.jpg: conf>=0.80 IoU<0.10 fp_bg)
  3. runs/diagnostics/cvat_top200_qc.xml         (CVAT 1.1 XML package for Top-200 hard review set)

Usage:
  python scripts/make_static_qc_artifacts.py [--out reports/figures]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.common import Paths, class_names, find_run_file, load_config, load_preds, load_split  # noqa: E402
from pipeline.diagnostics import export_cvat_xml  # noqa: E402
from pipeline.matching import iou_matrix  # noqa: E402


def _safe_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    work = Path("/content/work")
    if dst.as_posix().startswith("/content/drive/") and work.is_dir():
        tmp = work / "tmp_qc" / dst.name
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        shutil.copyfile(tmp, dst)
    else:
        dst.write_bytes(data)


def draw_dashed_rect(img, p1, p2, color, thickness=2, step=8):
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, step * 2):
        cv2.line(img, (x, y1), (min(x + step, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + step, x2), y2), color, thickness)
    for y in range(y1, y2, step * 2):
        cv2.line(img, (x1, y), (x1, min(y + step, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + step, y2)), color, thickness)


def draw_boxes_bgr(img_bgr, gt_df, pr_df, names, conf_thr=0.30, highlight_fp_mask=None):
    im = img_bgr.copy()
    if gt_df is not None and len(gt_df):
        for r in gt_df.itertuples():
            draw_dashed_rect(im, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (180, 255, 0), 2, 7)
    if pr_df is not None and len(pr_df):
        sub = pr_df[pr_df["conf"] >= conf_thr]
        for idx, r in enumerate(sub.itertuples()):
            is_hi = highlight_fp_mask is not None and highlight_fp_mask[idx]
            col = (40, 40, 255) if is_hi else (48, 130, 245)
            th = 3 if is_hi else 2
            p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
            cv2.rectangle(im, p1, p2, col, th)
            txt = f"{'MISSING_GT? ' if is_hi else ''}{names[int(r.cls)]} {float(r.conf):.2f}"
            (tw, th_t), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(im, (p1[0], max(0, p1[1] - th_t - 6)), (p1[0] + tw + 4, p1[1]), col, -1)
            cv2.putText(im, txt, (p1[0] + 2, max(th_t + 2, p1[1] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def make_rescued_grid(cfg, paths: Paths, out_fig: Path):
    names = class_names(cfg)
    diag = paths.runs / "diagnostics"
    if not (diag / "plasticity_stability_gate.csv").exists() and Path("/content/work/runs/diagnostics/plasticity_stability_gate.csv").exists():
        diag = Path("/content/work/runs/diagnostics")
    ps_csv = diag / "plasticity_stability_gate.csv"
    win_tag = None
    win_rnd, win_exp = 1, "E2_hard100"
    if ps_csv.exists():
        ps = pd.read_csv(ps_csv)
        sort_col = "primary_all" if "primary_all" in ps.columns else "mAP50_all"
        non_base = ps[(ps["round"] > 0) & (ps["exp"] != "E0_continue")].sort_values(sort_col, ascending=False)
        for _, r in non_base.iterrows():
            cand_tag = f"R{int(r['round'])}_{r['exp']}"
            if (diag / f"rescued_cases_{cand_tag}.csv").exists():
                win_tag = cand_tag
                win_rnd, win_exp = int(r["round"]), str(r["exp"])
                break
    if win_tag is None:
        cands = sorted(diag.glob("rescued_cases_*.csv"))
        if not cands:
            print("[skip] no rescued_cases_*.csv found")
            return
        win_tag = cands[-1].stem.replace("rescued_cases_", "")
        win_rnd = int(win_tag.split("_")[0][1:])
        win_exp = win_tag.split("_", 1)[1]
    rc_csv = diag / f"rescued_cases_{win_tag}.csv"
    rc = pd.read_csv(rc_csv)
    _, test_boxes = load_split(paths, "test")
    base_pr = load_preds(find_run_file(paths, "baseline", "eval", "preds_test.csv.gz"))
    win_pr = load_preds(find_run_file(paths, f"round_{win_rnd}", win_exp, "eval", "preds_test.csv.gz"))

    picks: list[str] = []
    for cond in [
        (rc["timeofday"] == "night") & (rc["net_rescued_vru"] > 0),
        rc["weather"].isin(["rainy", "snowy"]) & (rc["net_rescued"] > 0),
        (rc["has_rare"].astype(bool)) & (rc["net_rescued"] >= 2),
        rc["net_rescued"] > 0,
    ]:
        cand = rc[cond & ~rc["name"].isin(picks)]
        if len(cand):
            picks.append(cand.iloc[0]["name"])
    for nm in rc["name"]:
        if len(picks) >= 4:
            break
        if nm not in picks:
            picks.append(nm)
    picks = picks[:4]

    rows_img = []
    w_half, h_row = 640, 360
    for nm in picks:
        r_meta = rc[rc["name"] == nm].iloc[0]
        raw = cv2.imread(str(paths.image_path("test", nm)))
        if raw is None:
            continue
        gt_sub = test_boxes[test_boxes["name"] == nm]
        b_sub = base_pr[(base_pr["name"] == nm) & (base_pr["conf"] >= 0.30)]
        w_sub = win_pr[(win_pr["name"] == nm) & (win_pr["conf"] >= 0.30)]

        left = cv2.resize(draw_boxes_bgr(raw, gt_sub, b_sub, names), (w_half, h_row))
        right = cv2.resize(draw_boxes_bgr(raw, gt_sub, w_sub, names), (w_half, h_row))

        bar = np.full((34, w_half * 2, 3), (24, 30, 44), dtype=np.uint8)
        cv2.putText(bar, f"BASELINE M0 | {nm} [{r_meta['timeofday']}/{r_meta['weather']}] | {len(b_sub)} pred",
                    (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 226, 240), 1, cv2.LINE_AA)
        cv2.putText(bar, f"{win_tag} | Rescued +{int(r_meta['rescued'])} FN->TP (Net {int(r_meta['net_rescued']):+d}, VRU {int(r_meta['net_rescued_vru']):+d})",
                    (w_half + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 240, 180), 1, cv2.LINE_AA)
        pair = np.hstack([left, right])
        cv2.line(pair, (w_half, 0), (w_half, h_row), (255, 255, 255), 2)
        rows_img.append(np.vstack([bar, pair]))

    if rows_img:
        title = np.full((46, w_half * 2, 3), (15, 23, 42), dtype=np.uint8)
        cv2.putText(title, "TOP CA CUU LOI THUC TE (FN -> TP) TREN D_TEST  |  Xanh net dut = GT   Cam = Du doan (conf >= 0.30)",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 2, cv2.LINE_AA)
        grid = np.vstack([title] + rows_img)
        ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            out_p = out_fig / "11_rescued_cases_grid.jpg"
            _safe_write_bytes(out_p, buf.tobytes())
            print(f"[ok] saved {out_p} ({out_p.stat().st_size/1024:.1f} KB)")


def make_suspected_noise_grid_and_cvat(cfg, paths: Paths, out_fig: Path):
    names = class_names(cfg)
    diag_dir = paths.runs / "diagnostics"
    pool_pr_f = paths.round_dir(1) / "mining" / "pred_errors.csv.gz"
    rev_csv = paths.round_dir(1) / "mining" / "review" / "review_sheet.csv"
    _, pool_boxes = load_split(paths, "pool")

    if pool_pr_f.exists():
        pr = pd.read_csv(pool_pr_f)
        cand = pr[(pr["status"] == "fp_bg") & (pr["conf"] >= 0.80)].sort_values("conf", ascending=False)
        gb = pool_boxes.groupby("name")
        strict_rows = []
        for r in cand.itertuples():
            max_iou = 0.0
            if r.name in gb.groups:
                sub_g = gb.get_group(r.name)[["x1", "y1", "x2", "y2"]].to_numpy(float)
                max_iou = float(iou_matrix(np.array([[r.x1, r.y1, r.x2, r.y2]]), sub_g).max())
            if max_iou < 0.10:
                strict_rows.append(r._asdict())
            if len(strict_rows) >= 200:
                break
        strict_df = pd.DataFrame(strict_rows)
        print(f"[noise_grid] strict suspected_missing_gt (conf>=0.80, IoU<0.10): {len(strict_df)} boxes across {strict_df['name'].nunique() if len(strict_df) else 0} images")

        top6 = list(dict.fromkeys(strict_df["name"].tolist()))[:6] if len(strict_df) else []
        tiles = []
        tw, th = 540, 320
        for nm in top6:
            raw = cv2.imread(str(paths.image_path("pool", nm)))
            if raw is None:
                continue
            gt_s = pool_boxes[pool_boxes["name"] == nm]
            fp_s = strict_df[strict_df["name"] == nm].reset_index(drop=True)
            vis = draw_boxes_bgr(raw, gt_s, fp_s, names, conf_thr=0.80, highlight_fp_mask=np.ones(len(fp_s), dtype=bool))
            vis = cv2.resize(vis, (tw, th))
            bar = np.full((30, tw, 3), (30, 20, 28), dtype=np.uint8)
            top_c = names[int(fp_s.iloc[0]["cls"])]
            cv2.putText(bar, f"{nm} | {len(fp_s)} box conf>=0.80 IoU<0.10 (max {top_c} {fp_s.iloc[0]['conf']:.2f})",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 180, 255), 1, cv2.LINE_AA)
            tiles.append(np.vstack([bar, vis]))
        if len(tiles) >= 6:
            row1 = np.hstack(tiles[:3])
            row2 = np.hstack(tiles[3:6])
            title = np.full((44, tw * 3, 3), (15, 23, 42), dtype=np.uint8)
            cv2.putText(title, "SUSPECTED MISSING GT (fp_bg conf >= 0.80, IoU < 0.10)  |  Do = Model tu tin   Xanh = GT goc",
                        (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 140, 255), 2, cv2.LINE_AA)
            grid = np.vstack([title, row1, row2])
            ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                for dst in (out_fig / "12_suspected_noise_grid.jpg", diag_dir / "suspected_noise_grid.jpg"):
                    _safe_write_bytes(dst, buf.tobytes())
                    print(f"[ok] saved {dst} ({dst.stat().st_size/1024:.1f} KB)")

        if rev_csv.exists():
            rev = pd.read_csv(rev_csv)
            top200_names = rev["name"].tolist()
            xml_str = export_cvat_xml(
                top200_names,
                pool_boxes[pool_boxes["name"].isin(top200_names)],
                pr[pr["name"].isin(top200_names)],
                cfg,
                conf_thr=0.30,
                task_name="bdd100k_round1_top200_qc",
            )
            xml_out = diag_dir / "cvat_top200_qc.xml"
            _safe_write_bytes(xml_out, xml_str.encode("utf-8"))
            print(f"[ok] saved {xml_out} ({xml_out.stat().st_size/1024:.1f} KB, {len(top200_names)} images)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--out", default=str(ROOT / "reports" / "figures"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    paths = Paths(cfg)
    out_fig = Path(a.out)
    out_fig.mkdir(parents=True, exist_ok=True)
    make_rescued_grid(cfg, paths, out_fig)
    make_suspected_noise_grid_and_cvat(cfg, paths, out_fig)


if __name__ == "__main__":
    main()
