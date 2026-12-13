"""Isolated 5-Tab Live GPU Web Demo — Hard Example Fine-Tuning on BDD100K ADAS (V1).

Standalone web app in `web_demo/` with live image & H.264 video side-by-side inference.
Completely isolated from `demo/` (neither modifies `demo/app.py` nor collides with Học's `demo/streamlit_app.py`)
and never writes back to shared Google Drive folders.

Run:
  streamlit run web_demo/app.py --server.port 8502
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import (  # noqa: E402
    Paths,
    class_names,
    collect_results,
    load_config,
    load_split,
    mining_class_weights,
)
from web_demo.helpers import (  # noqa: E402
    VRU_CLASSES,
    all_slices_with_normal as all_slices,
    export_cvat_xml,
    find_run_file,
    find_winner_file,
    is_active_exp_dir,
)


# ----------------------------------------------------------------------------- cached loaders
@st.cache_resource
def get_cfg_and_paths():
    cfg_path = os.environ.get("PROJECT_CONFIG") or str(ROOT / "configs" / "project.yaml")
    cfg = load_config(cfg_path)
    return cfg, Paths(cfg)


cfg, paths = get_cfg_and_paths()
PRIMARY_METRIC = str(cfg.get("winner_metric", "mAP50"))
PRIMARY_LABEL = "mAP@50" if PRIMARY_METRIC == "mAP50" else ("mAP@50:95" if PRIMARY_METRIC == "mAP" else PRIMARY_METRIC)
MODEL_NAME = Path(str((cfg.get("baseline") or {}).get("model", "yolo26m.pt"))).stem.upper()

# ----------------------------------------------------------------------------- page setup & styling
st.set_page_config(
    page_title=f"K5_L23_G053_V1 · Hard Example Fine-Tuning (BDD100K · {MODEL_NAME})",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(135deg, #0b1220 0%, #162238 55%, #1d2b45 100%);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 14px;
    padding: 20px 26px;
    margin-bottom: 18px;
    color: #f8fafc;
}
.hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 1.75rem;
    color: #38bdf8;
}
.hero-banner p {
    margin: 0;
    color: #cbd5e1;
    font-size: 0.96rem;
}
.info-card {
    background: #0f172a;
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 12px 16px;
    color: #e2e8f0;
    margin: 8px 0 14px 0;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CLASS_COLORS = [
    (56, 189, 248),   # pedestrian - sky
    (52, 211, 153),   # car - emerald
    (167, 139, 250),  # truck - violet
    (244, 114, 182),  # bus - pink
    (250, 204, 21),   # traffic sign - yellow
    (251, 146, 60),   # extra 1
    (45, 212, 191),   # extra 2
    (248, 113, 113),  # extra 3
]


@st.cache_data(ttl=60)
def load_results_df():
    """Aggregate eval/metrics_rows.csv directly from active baseline & round_N folders (immune to Drive FUSE duplicate results.csv)."""
    _, p = get_cfg_and_paths()
    patterns = ["baseline/eval/metrics_rows.csv", "round_*/*/eval/metrics_rows.csv"]
    files: list[Path] = []
    for base_runs in [p.runs, Path("/content/work/web_demo_runs"), Path("/content/work/runs")]:
        if not base_runs.is_dir():
            continue
        for pat in patterns:
            for f in sorted(base_runs.glob(pat)):
                rel0 = f.relative_to(base_runs).parts[0]
                exp_dir_name = f.parent.parent.name
                if f.is_file() and re.fullmatch(r"baseline|round_\d+", rel0) and (
                    exp_dir_name == "baseline" or is_active_exp_dir(exp_dir_name)
                ):
                    files.append(f)
    if files:
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df = df.drop_duplicates(subset=["round", "exp", "slice"], keep="last")
        return df.sort_values(["round", "exp", "slice"]).reset_index(drop=True)
    if p.results_csv.exists():
        df = pd.read_csv(p.results_csv)
        if {"round", "exp", "slice"} <= set(df.columns):
            df = df.drop_duplicates(subset=["round", "exp", "slice"], keep="last")
        return df
    return collect_results(p)


@st.cache_data(ttl=60)
def load_test_meta():
    _, p = get_cfg_and_paths()
    if p.images_csv("test").exists() and p.boxes_csv("test").exists():
        return load_split(p, "test")
    return pd.DataFrame(), pd.DataFrame()


@st.cache_data(ttl=60)
def load_base_class_weights():
    c, p = get_cfg_and_paths()
    if p.boxes_csv("base").exists():
        _, base_boxes = load_split(p, "base")
        return mining_class_weights(base_boxes, c)
    return np.ones(len(class_names(c)))


@st.cache_data(ttl=60)
def load_base_brightness_ref() -> tuple[float, float]:
    """Compute reference mean/std grayscale brightness on a deterministic 200-image sample of D_base."""
    _, p = get_cfg_and_paths()
    if not p.images_csv("base").exists():
        return 85.0, 40.0
    imgs = pd.read_csv(p.images_csv("base"))
    sample = imgs["name"].iloc[:: max(len(imgs) // 200, 1)].head(200)
    vals = []
    for n in sample:
        ip = p.image_path("base", n)
        if ip.exists():
            im = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                vals.append(float(im.mean()))
    if not vals:
        return 85.0, 40.0
    return float(np.mean(vals)), float(np.std(vals))


@st.cache_data(ttl=60)
def load_diag_csv(filename: str) -> pd.DataFrame:
    _, p = get_cfg_and_paths()
    f = find_run_file(p, "diagnostics", filename)
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


@st.cache_data(ttl=60)
def load_diag_json(filename: str) -> dict:
    _, p = get_cfg_and_paths()
    f = find_run_file(p, "diagnostics", filename)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


@st.cache_data(ttl=60)
def discover_local_weights() -> dict[str, str]:
    c, p = get_cfg_and_paths()
    out: dict[str, str] = {}
    n_base = int((c.get("split") or {}).get("n_base", 10000))
    # Prefer local SSD /content/work/runs over Drive FUSE when available for fast loading
    for base_runs in [p.runs, Path("/content/work/web_demo_runs"), Path("/content/work/runs")]:
        if not base_runs.is_dir():
            continue
        bw = base_runs / "baseline" / "train" / "weights" / "best.pt"
        if bw.exists():
            out[f"M0 · Baseline ({n_base:,} D_base)"] = str(bw)
        for w in sorted(base_runs.glob("round_*/*/train/weights/best.pt")):
            rdir_name = w.parents[3].name
            if not re.fullmatch(r"round_\d+", rdir_name):
                continue
            rnd_name = rdir_name.replace("round_", "R")
            exp_name = w.parents[2].name
            if is_active_exp_dir(exp_name):
                out[f"{rnd_name} · {exp_name}"] = str(w)
    return out


def build_live_gate_df(res_df: pd.DataFrame, cfg_obj: dict, paths_obj: Paths) -> pd.DataFrame:
    """Compute Plasticity-Stability Release Gate dynamically from res_df + winner.json + bootstrap_ci.csv."""
    if res_df.empty:
        return pd.DataFrame()
    base_rows = res_df[res_df["exp"] == "baseline"].set_index("slice")
    if base_rows.empty or "all" not in base_rows.index:
        return pd.DataFrame()
    primary = PRIMARY_METRIC if PRIMARY_METRIC in res_df.columns else "mAP50"
    ap_prefix = "ap50_" if primary == "mAP50" and any(c.startswith("ap50_") for c in res_df.columns) else "ap_"
    vru_cols = [f"{ap_prefix}{c.replace(' ', '_')}" for c in VRU_CLASSES if f"{ap_prefix}{c.replace(' ', '_')}" in res_df.columns]
    rare_cols = [f"{ap_prefix}{c.replace(' ', '_')}" for c in (cfg_obj.get("rare_classes") or [])
                 if f"{ap_prefix}{c.replace(' ', '_')}" in res_df.columns]

    ci_frames = []
    for r_i in sorted(int(x) for x in res_df["round"].unique() if int(x) >= 1):
        f_ci = find_run_file(paths_obj, f"round_{r_i}", "significance", "bootstrap_ci.csv")
        if f_ci.exists():
            ci_frames.append(pd.read_csv(f_ci))
    ci_df = pd.concat(ci_frames, ignore_index=True) if ci_frames else pd.DataFrame()

    def _g(frame: pd.DataFrame, sl: str, col: str) -> float:
        return float(frame.loc[sl, col]) if (sl in frame.index and col in frame.columns) else float("nan")

    b_p_all = _g(base_rows, "all", primary)
    b_p_hard = _g(base_rows, "test_hard", primary)
    b_p_norm = _g(base_rows, "test_normal", primary)
    b_vru = float(base_rows.loc["all", vru_cols].mean()) if vru_cols else float("nan")
    b_rare = float(base_rows.loc["all", rare_cols].mean()) if rare_cols else float("nan")

    round_champs: dict[int, tuple[str, pd.DataFrame]] = {}
    for r_prev in sorted(int(x) for x in res_df["round"].unique() if int(x) >= 1):
        wf = find_winner_file(paths_obj, r_prev)
        if wf is not None:
            w_exp = json.loads(wf.read_text(encoding="utf-8"))["exp"]
            c_sub = res_df[(res_df["round"] == r_prev) & (res_df["exp"] == w_exp)].set_index("slice")
            if not c_sub.empty:
                round_champs[r_prev] = (f"R{r_prev}_{w_exp}", c_sub)

    controls = {e for e, v in (cfg_obj.get("experiments") or {}).items() if v.get("control")}
    rows = []
    for (rnd, exp), sub in res_df.groupby(["round", "exp"], sort=True):
        s = sub.set_index("slice")
        if "all" not in s.index:
            continue
        p_all = _g(s, "all", primary)
        p_hard = _g(s, "test_hard", primary)
        p_norm = _g(s, "test_normal", primary)
        m_all = _g(s, "all", "mAP")
        m_vru = float(s.loc["all", vru_cols].mean()) if vru_cols else float("nan")
        m_rare = float(s.loc["all", rare_cols].mean()) if rare_cols else float("nan")

        if int(rnd) >= 2 and (int(rnd) - 1) in round_champs:
            ref_name, ref_s = round_champs[int(rnd) - 1]
        else:
            ref_name, ref_s = "baseline", base_rows
        d_all_champ = (p_all - _g(ref_s, "all", primary)) * 100.0
        d_hard_champ = (p_hard - _g(ref_s, "test_hard", primary)) * 100.0 if not np.isnan(p_hard) else np.nan
        r_norm_val = _g(ref_s, "test_normal", primary)
        d_norm_champ = (p_norm - r_norm_val) * 100.0 if (not np.isnan(p_norm) and not np.isnan(r_norm_val)) else np.nan

        sig_vs_champ = False
        if not ci_df.empty and int(rnd) > 0:
            m_ci = ci_df[(ci_df["round"] == int(rnd)) & (ci_df["exp"] == exp)
                         & (ci_df["slice"] == "all") & (ci_df["reference"] == ref_name)]
            if len(m_ci):
                sig_vs_champ = bool(m_ci.iloc[0]["significant"]) and d_all_champ > 0
            elif d_all_champ > 0:
                # Fallback if bootstrap_ci used a different reference name (e.g. baseline or E1_random)
                m_alt = ci_df[(ci_df["round"] == int(rnd)) & (ci_df["exp"] == exp) & (ci_df["slice"] == "all")]
                if len(m_alt):
                    sig_vs_champ = bool(m_alt["significant"].any())

        g1 = bool(d_all_champ > 0 and (sig_vs_champ if not ci_df.empty else True) and exp not in controls) if int(rnd) > 0 else False
        g2 = bool(not np.isnan(d_hard_champ) and d_hard_champ > 0) if int(rnd) > 0 else False
        g3 = bool(np.isnan(d_norm_champ) or d_norm_champ >= -0.05) if int(rnd) > 0 else False
        passed = bool(g1 and g2 and g3) if int(rnd) > 0 else False

        rows.append({
            "round": int(rnd),
            "exp": exp,
            "label": "Baseline" if int(rnd) == 0 else f"R{int(rnd)} {exp}",
            "gate_ref": "—" if int(rnd) == 0 else ref_name,
            "primary_all": round(p_all * 100.0, 2),
            "primary_test_hard": round(p_hard * 100.0, 2) if not np.isnan(p_hard) else np.nan,
            "primary_test_normal": round(p_norm * 100.0, 2) if not np.isnan(p_norm) else np.nan,
            "mAP50_all": round(_g(s, "all", "mAP50") * 100.0, 2),
            "mAP50_test_hard": round(_g(s, "test_hard", "mAP50") * 100.0, 2) if not np.isnan(_g(s, "test_hard", "mAP50")) else np.nan,
            "mAP50_test_normal": round(_g(s, "test_normal", "mAP50") * 100.0, 2) if not np.isnan(_g(s, "test_normal", "mAP50")) else np.nan,
            "mAP_all": round(m_all * 100.0, 2),
            "AP_VRU": round(m_vru * 100.0, 2) if not np.isnan(m_vru) else np.nan,
            "AP_rare": round(m_rare * 100.0, 2) if not np.isnan(m_rare) else np.nan,
            "delta_all": round((p_all - b_p_all) * 100.0, 2),
            "delta_test_hard": round((p_hard - b_p_hard) * 100.0, 2) if not np.isnan(p_hard) else np.nan,
            "delta_test_normal": round((p_norm - b_p_norm) * 100.0, 2) if (not np.isnan(p_norm) and not np.isnan(b_p_norm)) else np.nan,
            "delta_VRU": round((m_vru - b_vru) * 100.0, 2) if not np.isnan(m_vru) else np.nan,
            "delta_rare": round((m_rare - b_rare) * 100.0, 2) if not np.isnan(m_rare) else np.nan,
            "delta_vs_champ": round(d_all_champ, 2) if int(rnd) > 0 else 0.0,
            "gate1_overall_ci": g1,
            "gate2_test_hard": g2,
            "gate3_regression_normal": g3,
            "release_gate": "BASELINE" if int(rnd) == 0 else ("PASS" if passed else "HOLD"),
        })
    return pd.DataFrame(rows)


@st.cache_resource(max_entries=2)
def load_yolo_model(weights_path: str):
    """Keep at most 2 YOLO models loaded in VRAM/RAM at once."""
    from ultralytics import YOLO
    return YOLO(weights_path)


def draw_detections_with_gt(rgb_img: np.ndarray, preds_r, gt_rows: pd.DataFrame | None,
                            names: list[str], show_gt: bool = False) -> np.ndarray:
    """Draw YOLO predictions (solid colored boxes) and optional Ground Truth (dashed bright green)."""
    img = rgb_img.copy()
    if show_gt and gt_rows is not None and len(gt_rows):
        for r in gt_rows.itertuples():
            x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
            step = 10
            for x in range(x1, x2, step * 2):
                cv2.line(img, (x, y1), (min(x + step, x2), y1), (0, 255, 180), 2)
                cv2.line(img, (x, y2), (min(x + step, x2), y2), (0, 255, 180), 2)
            for y in range(y1, y2, step * 2):
                cv2.line(img, (x1, y), (x1, min(y + step, y2)), (0, 255, 180), 2)
                cv2.line(img, (x2, y), (x2, min(y + step, y2)), (0, 255, 180), 2)
            lbl = f"GT:{names[int(r.cls)]}"
            cv2.putText(img, lbl, (x1, max(14, y2 + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 180), 1, cv2.LINE_AA)

    boxes = preds_r.boxes
    if boxes is not None and len(boxes):
        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c, cf in zip(xyxy, cls_ids, confs):
            col = CLASS_COLORS[c % len(CLASS_COLORS)]
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, p1, p2, col, 2)
            txt = f"{names[c]} {cf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (p1[0], max(0, p1[1] - th - 6)), (p1[0] + tw + 4, p1[1]), col, -1)
            cv2.putText(img, txt, (p1[0] + 2, max(th + 2, p1[1] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 23, 42), 1, cv2.LINE_AA)
    return img


def get_champion_info(ps_df: pd.DataFrame, res_df: pd.DataFrame) -> tuple[str, str]:
    """Return (diag_tag e.g. 'R1_E2_hard100', registry_key e.g. 'R1 · E2_hard100') of best non-control model."""
    controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
    if not ps_df.empty:
        sort_col = "primary_all" if "primary_all" in ps_df.columns else ("mAP50_all" if PRIMARY_METRIC == "mAP50" else "mAP_all")
        sub = ps_df[~ps_df["exp"].isin(controls)]
        br = (sub if len(sub) else ps_df).sort_values(sort_col, ascending=False).iloc[0]
        rnd, exp = int(br["round"]), str(br["exp"])
    elif not res_df.empty:
        sub = res_df[(res_df["slice"] == "all") & (~res_df["exp"].isin(controls))]
        col = PRIMARY_METRIC if PRIMARY_METRIC in sub.columns else "mAP50"
        br = sub.sort_values(col, ascending=False).iloc[0]
        rnd, exp = int(br["round"]), str(br["exp"])
    else:
        return "R1_E2_hard100", "R1 · E2_hard100"
    if rnd == 0:
        n_base = int((cfg.get("split") or {}).get("n_base", 10000))
        return "baseline", f"M0 · Baseline ({n_base:,} D_base)"
    return f"R{rnd}_{exp}", f"R{rnd} · {exp}"


def compute_single_image_unc_score(preds_r, w_c: np.ndarray, unc_conf_min: float = 0.10, conf_thr: float = 0.30) -> float:
    """Exact label-free E5 uncertainty score formula for any single external image."""
    b = preds_r.boxes
    if b is None or len(b) == 0:
        return 0.0
    confs = b.conf.cpu().numpy()
    clss = b.cls.cpu().numpy().astype(int)
    mask = confs >= unc_conf_min
    if not mask.any():
        return 0.0
    c = confs[mask]
    raw = float(np.sum(w_c[clss[mask]] * 4.0 * c * (1.0 - c)))
    n_conf = int(np.sum(confs >= conf_thr))
    return raw / float(np.sqrt(max(n_conf, 1)))


def build_dynamic_rq_rows(ps_df: pd.DataFrame, paths_obj: Paths) -> pd.DataFrame:
    """Build RQ1–RQ4 summary directly from measured runs/ metrics (no hardcoded numbers)."""
    if ps_df.empty:
        return pd.DataFrame()
    pcol = "primary_all" if "primary_all" in ps_df.columns else ("mAP50_all" if PRIMARY_METRIC == "mAP50" else "mAP_all")
    hcol = "primary_test_hard" if "primary_test_hard" in ps_df.columns else "mAP50_test_hard"
    ncol = "primary_test_normal" if "primary_test_normal" in ps_df.columns else "mAP50_test_normal"
    controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
    r1 = ps_df[ps_df["round"] == 1].set_index("exp")
    r2 = ps_df[ps_df["round"] >= 2]
    base_s = ps_df[ps_df["round"] == 0]
    base_val = float(base_s.iloc[0][pcol]) if len(base_s) else float("nan")
    k_val = int(cfg.get("budget_k", 2000))

    r1_non_ctrl = ps_df[(ps_df["round"] == 1) & (~ps_df["exp"].isin(controls))].sort_values(pcol, ascending=False)
    r1_best = r1_non_ctrl.iloc[0] if len(r1_non_ctrl) else None

    rows = []
    # RQ1: Hard vs Random
    if r1_best is not None and "E1_random" in r1.index:
        e1 = r1.loc["E1_random"]
        dv = float(r1_best[pcol]) - float(e1[pcol])
        dh = float(r1_best[hcol]) - float(e1[hcol]) if hcol in r1.columns else float("nan")
        rows.append({
            "RQ": "RQ1",
            "Câu hỏi": f"Cùng K={k_val:,} ảnh, chọn ảnh khó có hơn chọn ngẫu nhiên (E1_random)?",
            "Kết luận": "CÓ ✔" if dv > 0 else "Chưa vượt",
            "Bằng chứng thực đo": f"R1 {r1_best['exp']} ({r1_best[pcol]:.2f}%) vs E1_random ({e1[pcol]:.2f}%): Δ = {dv:+.2f}% | Test_hard Δ = {dh:+.2f}%",
        })
    # RQ2: Mix ratio
    mix_exps = [e for e in ["E2_hard100", "E3_mix70", "E4_mix50"] if e in r1.index]
    if mix_exps:
        ordered = sorted(mix_exps, key=lambda e: float(r1.loc[e, pcol]), reverse=True)
        chain = " > ".join(f"{e} ({r1.loc[e, pcol]:.2f}%)" for e in ordered)
        top_e = ordered[0]
        norm_txt = f"; Test_normal = {r1.loc[top_e, ncol]:.2f}%" if (ncol in r1.columns and not pd.isna(r1.loc[top_e, ncol])) else ""
        rows.append({
            "RQ": "RQ2",
            "Câu hỏi": "100% ảnh khó hay trộn khó + dễ? Tỷ lệ nào tốt nhất?",
            "Kết luận": f"{top_e} dẫn đầu ✔",
            "Bằng chứng thực đo": f"{chain}{norm_txt}",
        })
    # RQ3: Multi-round (R2/R3)
    if not r2.empty and r1_best is not None:
        r2_best = r2.sort_values(pcol, ascending=False).iloc[0]
        d_r2 = float(r2_best[pcol]) - float(r1_best[pcol])
        max_rnd = int(r2["round"].max())
        q_rnd = f"Vòng 2–{max_rnd}" if max_rnd >= 3 else "Vòng 2"
        rows.append({
            "RQ": "RQ3",
            "Câu hỏi": f"Lặp {q_rnd} có tiếp tục cải thiện so với Vòng 1 không?",
            "Kết luận": f"Tăng thêm ({r2_best['label']}) ✔" if d_r2 > 0 else f"Chạm ngưỡng ({r2_best['release_gate']})",
            "Bằng chứng thực đo": f"{r2_best['label']} ({r2_best[pcol]:.2f}%) vs R1 {r1_best['exp']} ({r1_best[pcol]:.2f}%): Δ = {d_r2:+.2f}% (so với Baseline: {r2_best['delta_all']:+.2f}%)",
        })
    else:
        rows.append({
            "RQ": "RQ3",
            "Câu hỏi": "Lặp Vòng 2 có tiếp tục cải thiện so với Vòng 1 không?",
            "Kết luận": "Đang chờ chạy Vòng 2",
            "Bằng chứng thực đo": "Chạy notebook 03c_round2_and_demo_prep.ipynb để bổ sung kết quả Vòng 2.",
        })
    # RQ4: Label-free E5
    if "E5_uncertainty" in r1.index and r1_best is not None:
        e5 = r1.loc["E5_uncertainty"]
        gain_e5 = float(e5[pcol]) - base_val
        gain_best = max(float(r1_best[pcol]) - base_val, 1e-6)
        keep_pct = 100.0 * gain_e5 / gain_best
        ms_f = paths_obj.round_dir(1) / "mining" / "mining_summary.json"
        sp_txt = ""
        if ms_f.exists():
            sp = json.loads(ms_f.read_text(encoding="utf-8")).get("spearman_unc_vs_hard")
            if sp is not None:
                sp_txt = f", Spearman(unc, hard) = {sp:.4f}"
        rows.append({
            "RQ": "RQ4",
            "Câu hỏi": "Không dùng nhãn (label-free E5) giữ được bao nhiêu cải thiện?",
            "Kết luận": f"Giữ {keep_pct:.1f}% mức tăng ✔",
            "Bằng chứng thực đo": f"E5_uncertainty ({e5[pcol]:.2f}%, {gain_e5:+.2f}% vs Baseline){sp_txt}",
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- sidebar & header
names = class_names(cfg)
test_imgs, _ = load_test_meta()
res_df = load_results_df()
ps_gate = load_diag_csv("plasticity_stability_gate.csv")
if not res_df.empty:
    res_pairs = set(zip(res_df["round"].astype(int), res_df["exp"].astype(str)))
    ps_pairs = set(zip(ps_gate["round"].astype(int), ps_gate["exp"].astype(str))) if not ps_gate.empty else set()
    if ps_gate.empty or res_pairs != ps_pairs:
        ps_gate = build_live_gate_df(res_df, cfg, paths)
champ_tag, champ_reg_key = get_champion_info(ps_gate, res_df)
weights_map = discover_local_weights()
onnx_file = find_run_file(paths, "onnx_benchmark.json")
onnx_bench = json.loads(onnx_file.read_text(encoding="utf-8")) if onnx_file.exists() else {}

p_all_col = "primary_all" if (not ps_gate.empty and "primary_all" in ps_gate.columns) else "mAP50_all"
p_hard_col = "primary_test_hard" if (not ps_gate.empty and "primary_test_hard" in ps_gate.columns) else "mAP50_test_hard"
p_norm_col = "primary_test_normal" if (not ps_gate.empty and "primary_test_normal" in ps_gate.columns) else "mAP50_test_normal"

with st.sidebar:
    st.markdown("### 🚗 K5_L23_G053_V1 · ADAS 5-Class")
    st.caption(f"Hard Example Fine-Tuning · {MODEL_NAME} · {PRIMARY_LABEL}")
    st.divider()

    if not ps_gate.empty:
        controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
        cand_ps = ps_gate[~ps_gate["exp"].isin(controls)]
        best_row = (cand_ps if len(cand_ps) else ps_gate).sort_values(p_all_col, ascending=False).iloc[0]
        base_row = ps_gate[ps_gate["round"] == 0].iloc[0]
        st.metric("🏆 Model dẫn đầu", str(best_row["label"]))
        c1, c2 = st.columns(2)
        c1.metric(PRIMARY_LABEL, f"{best_row[p_all_col]:.2f}%", f"{best_row['delta_all']:+.2f}%")
        c2.metric("Test_hard", f"{best_row[p_hard_col]:.2f}%", f"{best_row['delta_test_hard']:+.2f}%")
        if p_norm_col in best_row and not pd.isna(best_row.get(p_norm_col)):
            st.metric("Test_normal (Stability)", f"{best_row[p_norm_col]:.2f}%",
                      f"{best_row['delta_test_normal']:+.2f}%")
        st.caption(f"mAP@50:95: **{best_row['mAP_all']:.2f}%** · Gate: **{best_row['release_gate']}** · Base: {base_row[p_all_col]:.2f}%")
    elif not res_df.empty:
        sub_all = res_df[res_df["slice"] == "all"].sort_values(PRIMARY_METRIC, ascending=False)
        if len(sub_all):
            top_r = sub_all.iloc[0]
            st.metric("🏆 Model dẫn đầu", f"R{int(top_r['round'])} {top_r['exp']}" if int(top_r["round"]) > 0 else "Baseline")
            st.metric(PRIMARY_LABEL, f"{top_r[PRIMARY_METRIC] * 100:.2f}%", f"mAP@50:95 = {top_r['mAP'] * 100:.2f}%")
    st.divider()

    st.markdown("#### 📦 Model Registry")
    if weights_map:
        for k in weights_map:
            st.markdown(f"- `{k}`")
    else:
        st.caption("Chưa có `best.pt` cục bộ trong `RUNS_DIR`.")
    if onnx_bench:
        st.markdown(f"- `ONNX`: **{onnx_bench.get('model_label')}** ({onnx_bench.get('onnx_size_mb')} MB)")
    st.divider()
    st.markdown("#### ⚙️ Giao thức cố định")
    _imgsz = cfg.get("eval", {}).get("imgsz", 960)
    _k = int(cfg.get("budget_k", 2000))
    _n_cls = len(names)
    _min_box = (cfg.get("split") or {}).get("min_box_size", 16)
    _n_test_h = int(all_slices(test_imgs, cfg)["test_hard"].sum()) if not test_imgs.empty else 0
    _n_test_n = int(all_slices(test_imgs, cfg)["test_normal"].sum()) if not test_imgs.empty else 0
    _split_counts = {}
    for _sp in ("base", "pool", "dev", "test"):
        _p = paths.images_csv(_sp)
        _split_counts[_sp] = len(pd.read_csv(_p)) if _p.exists() else 0
    _tot_imgs = sum(_split_counts.values())
    st.caption(
        f"- Kiến trúc: **{MODEL_NAME}** (`imgsz={_imgsz}`, `{_n_cls}` class, `min_box={_min_box}px`)\n"
        f"- Chỉ số chính: **`{PRIMARY_LABEL}`** (phụ: `mAP@50:95`)\n"
        f"- Ngân sách Vòng 1: `budget_k = {_k:,}` ảnh\n"
        f"- Dữ liệu: `{_tot_imgs:,}` ảnh BDD100K (`0` trùng lặp)\n"
        f"- Test độc lập: `Test_hard ({_n_test_h:,})` + `Test_normal ({_n_test_n:,})`\n"
        f"- Seed cố định: `{cfg.get('seed', 42)}` · Paired Bootstrap 95% CI"
    )

_has_r3 = find_winner_file(paths, 3) is not None or (not res_df.empty and (res_df["round"] >= 3).any())
_round_chain = "Vòng 0 → Vòng 1 → Vòng 2 → Vòng 3" if _has_r3 else "Vòng 0 → Vòng 1 → Vòng 2"

st.markdown(
    f"""
    <div class="hero-banner">
      <h1>Hard Example Fine-Tuning trên BDD100K ADAS (5-Class) · {MODEL_NAME}</h1>
      <p>Vòng lặp Data-Centric AI khép kín ({_round_chain}) — Đào đúng mẫu model làm sai để vá lỗi edge case mà không quên cảnh thông thường (Test_normal).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

audit_meta = load_diag_json("label_noise_audit.json")
_n_rev = int(audit_meta.get("total_reviewed", 0) or 0) if audit_meta else 0
_fig_dir = ROOT / "reports" / "figures"
if not _fig_dir.exists() or not any(_fig_dir.glob("*.*")):
    _alt_fig = paths.runs.parent / "figures"
    if _alt_fig.exists():
        _fig_dir = _alt_fig

_tab2_lbl = (
    f"2️⃣ Failure Analysis & Audit {audit_meta.get('label_issue_pct', 0):.1f}%"
    if _n_rev > 0 else "2️⃣ Failure Analysis & Audit"
)
_tab3_lbl = "3️⃣ Kết quả R1–R3 & Release Gate" if _has_r3 else "3️⃣ Kết quả R1–R2 & Release Gate"

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1️⃣ Tổng quan & Weak Slices",
    _tab2_lbl,
    _tab3_lbl,
    "4️⃣ Phòng Lab So sánh Ảnh",
    "5️⃣ Video ADAS & ONNX FPS",
])


# ============================================================================= TAB 1
with tab1:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tổng dữ liệu BDD100K", f"{_tot_imgs:,} ảnh" if _tot_imgs else "41,972 ảnh", "0 ảnh trùng lặp")
    if not ps_gate.empty:
        controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
        base_r = ps_gate[ps_gate["round"] == 0].iloc[0]
        cand_ps = ps_gate[~ps_gate["exp"].isin(controls)]
        best_r = (cand_ps if len(cand_ps) else ps_gate).sort_values(p_all_col, ascending=False).iloc[0]
        k2.metric(f"Baseline M0 ({_split_counts.get('base', 10000):,})", f"{base_r[p_all_col]:.2f}%", f"mAP@50:95: {base_r['mAP_all']:.2f}%")
        k3.metric(f"Model tốt nhất ({best_r['label']})", f"{best_r[p_all_col]:.2f}%", f"{best_r['delta_all']:+.2f} pts vs M0")
        if "AP_rare" in best_r and not pd.isna(best_r.get("AP_rare")):
            k4.metric("Class hiếm (Bus/Truck)", f"{best_r['AP_rare']:.2f}%", f"{best_r['delta_rare']:+.2f} pts")
        elif not pd.isna(best_r.get("AP_VRU")):
            k4.metric("VRU Pedestrian AP", f"{best_r['AP_VRU']:.2f}%", f"{best_r['delta_VRU']:+.2f} pts")
    if audit_meta and _n_rev > 0:
        k5.metric(f"Nhiễu nhãn Top-{_n_rev}", f"{audit_meta.get('label_issue_pct', 0):.1f}%",
                  f"{audit_meta.get('label_issue_count', 0)}/{_n_rev} ảnh lỗi GT")
    else:
        k5.metric("Cấu hình ADAS ROI", f"{_n_cls} class · ≥{_min_box}px", f"imgsz={_imgsz}")

    st.subheader("Kiến trúc vòng lặp Data Engine (Hard Example Fine-Tuning)")
    col_a, col_b = st.columns(2)
    img_loop = ROOT / "web_demo" / "assets" / "loop_overview.jpg"
    img_steps = ROOT / "web_demo" / "assets" / "loop_steps.jpg"
    if img_loop.exists():
        col_a.image(str(img_loop), caption="Vòng lặp Hard Example Fine-Tuning khép kín (Vòng 1 E0–E5 & Vòng 2 tích lũy)", width="stretch")
    if img_steps.exists():
        col_b.image(str(img_steps), caption="Quy trình 6 bước từ Baseline → Mine → Build → Review → Train → Eval → Winner", width="stretch")

    st.subheader("Kiểm toán chia dữ liệu Zero-Leakage (Khóa cứng D_test)")
    _rows_sp = []
    for _sp, _lbl, _src, _role in [
        ("base", "D_base", "train", "Huấn luyện Baseline M0 & nguồn ảnh dễ replay"),
        ("pool", "D_pool", "train", f"Mỏ đào ảnh khó (ngân sách K={_k:,} ảnh/vòng)"),
        ("dev", "D_dev", "train", "Early stopping & Validation Gate chọn checkpoint"),
    ]:
        _p = paths.images_csv(_sp)
        if _p.exists():
            _d = pd.read_csv(_p)
            _rows_sp.append({
                "Tập dữ liệu": _lbl, "Số ảnh": f"{len(_d):,}", "Nguồn BDD100K": _src,
                "% Ban đêm": f"{100*_d['timeofday'].eq('night').mean():.1f}%",
                "% Class hiếm": f"{100*_d['has_rare'].mean():.1f}%", "Vai trò": _role,
            })
    if not test_imgs.empty:
        _tm = all_slices(test_imgs, cfg)
        for _sl, _lbl, _role in [
            ("test_hard", "D_test → Test_hard", "Đánh giá độc lập tình huống khó (night ∪ rain_snow ∪ has_rare) — CẤM mining"),
            ("test_normal", "D_test → Test_normal", "Regression Suite độc lập (~test_hard) kiểm chứng không quên cảnh thường"),
        ]:
            _d = test_imgs[_tm[_sl]]
            _rows_sp.append({
                "Tập dữ liệu": _lbl, "Số ảnh": f"{len(_d):,}", "Nguồn BDD100K": "val chính thức (LOCKED)",
                "% Ban đêm": f"{100*_d['timeofday'].eq('night').mean():.1f}%",
                "% Class hiếm": f"{100*_d['has_rare'].mean():.1f}%", "Vai trò": _role,
            })
    if _rows_sp:
        st.dataframe(pd.DataFrame(_rows_sp), width="stretch", hide_index=True)
    else:
        st.info("Chưa tìm thấy metadata chia dữ liệu cục bộ (`data/work/meta/`). Giải nén `work.zip` để xem thống kê chi tiết.")
    st.info(
        "**Chống rò rỉ dữ liệu:** Mỗi ảnh BDD100K trích 1 frame/video độc lập; "
        "`D_base ∩ D_pool ∩ D_dev ∩ D_test = ∅` (tổng trùng = **0**). Bộ lọc ADAS ROI (`min_box_size = 16 px`) áp dụng đồng nhất cho cả train và val."
    )

    st.subheader("Ma trận điểm yếu 2D thực tế trên BDD100K D_test")
    tw_df = load_diag_csv("timeofday_weather_matrix.csv")
    ca_df = load_diag_csv("condition_attribute_matrix.csv")
    if not tw_df.empty and not ca_df.empty:
        c_sel1, c_sel2 = st.columns([1.4, 1.0])
        m_pref = f"{PRIMARY_METRIC}_" if any(c.startswith(f"{PRIMARY_METRIC}_") for c in tw_df.columns) else "mAP_"
        metric_opts = [m for m in ["mAP50", "mAP"] if any(c.startswith(f"{m}_") for c in tw_df.columns)]
        pick_metric = c_sel2.radio("Chỉ số hiển thị:", metric_opts, index=0, horizontal=True, key="tab1_metric") if metric_opts else "mAP50"
        m_pref = f"{pick_metric}_"
        avail_m = [c.replace(m_pref, "") for c in tw_df.columns if c.startswith(m_pref)]
        def_idx = avail_m.index(champ_tag) if champ_tag in avail_m else len(avail_m) - 1
        sel_m = c_sel1.selectbox("Chọn model hiển thị trên ma trận 2D:", avail_m, index=def_idx, key="tab1_mat_m")
        mc1, mc2 = st.columns(2)
        with mc1:
            tods = ["daytime", "dawn/dusk", "night"]
            weathers = ["clear", "partly cloudy", "overcast", "rainy", "snowy"]
            pm = tw_df.pivot(index="timeofday", columns="weather", values=f"{m_pref}{sel_m}").reindex(index=tods, columns=weathers)
            pn = tw_df.pivot(index="timeofday", columns="weather", values="n_images").reindex(index=tods, columns=weathers)
            txt = [[f"n={int(pn.iloc[i,j])}<br><b>{pm.iloc[i,j]:.1f}%</b>" if not pd.isna(pm.iloc[i,j]) else f"n={int(pn.iloc[i,j])}"
                    for j in range(len(weathers))] for i in range(len(tods))]
            _zvals = pm.to_numpy(dtype=float)
            _zmin = float(np.nanmin(_zvals)) if not np.all(np.isnan(_zvals)) else 20.0
            _zmax = float(np.nanmax(_zvals)) if not np.all(np.isnan(_zvals)) else 80.0
            fig_tw = go.Figure(data=go.Heatmap(
                z=_zvals, x=weathers, y=tods, text=txt, texttemplate="%{text}",
                colorscale="YlOrRd_r", zmin=max(0.0, _zmin - 2.0), zmax=min(100.0, _zmax + 2.0),
                colorbar_title=f"{pick_metric} (%)"
            ))
            fig_tw.update_layout(title=f"Timeofday × Weather — {pick_metric} ({sel_m})", height=360, margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_tw, width="stretch")
        with mc2:
            conds = ["daytime", "dawn/dusk", "night", "rain_snow"]
            attrs = ["large", "medium", "small", "occluded", "truncated", "crowded"]
            rec_col = f"recall_{sel_m}" if f"recall_{sel_m}" in ca_df.columns else [c for c in ca_df.columns if c.startswith("recall_")][-1]
            pr = ca_df.pivot(index="condition", columns="attribute", values=rec_col).reindex(index=conds, columns=attrs)
            pw = ca_df.pivot(index="condition", columns="attribute", values="is_weak_baseline").reindex(index=conds, columns=attrs)
            txt2 = [[f"{'▼ ' if bool(pw.iloc[i,j]) else ''}{pr.iloc[i,j]:.1f}%" if not pd.isna(pr.iloc[i,j]) else "-"
                     for j in range(len(attrs))] for i in range(len(conds))]
            fig_ca = go.Figure(data=go.Heatmap(
                z=pr.to_numpy(), x=attrs, y=conds, text=txt2, texttemplate="%{text}",
                colorscale="YlGnBu", zmin=40, zmax=95, colorbar_title="Recall (%)"
            ))
            fig_ca.update_layout(title=f"Điều kiện × Thuộc tính — Recall@0.30 ({sel_m}, ▼ = weak)", height=360, margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_ca, width="stretch")
    else:
        st.info("Chưa có dữ liệu ma trận 2D — chạy `python -m pipeline.diagnostics` để tạo.")

    st.subheader("Chẩn đoán nguyên nhân: Recall theo Slice vs. % trong tập train")
    rvs = load_diag_csv("recall_vs_train_share.csv")
    if not rvs.empty:
        dim_pick = st.multiselect("Lọc chiều phân tích:", sorted(rvs["dim"].unique()), default=["size", "occluded", "timeofday", "class"])
        st.dataframe(rvs[rvs["dim"].isin(dim_pick)], width="stretch", hide_index=True)


# ============================================================================= TAB 2
with tab2:
    _rev_disp = _n_rev if _n_rev > 0 else 200
    st.subheader(f"Audit thủ công Top-{_rev_disp} ảnh khó nhất: Lỗi dữ liệu hay Lỗi model?")
    if audit_meta and audit_meta.get("buckets"):
        buckets = audit_meta["buckets"]
        bcols = ["#0d9488", "#6366f1", "#f97316", "#64748b"]
        fig_aud = go.Figure()
        for b, col in zip(buckets, bcols):
            fig_aud.add_trace(go.Bar(
                y=[f"Top-{_rev_disp} Hard"], x=[b["pct"]], orientation="h", name=f"{b['label']} ({b['count']} ảnh)",
                text=f"{b['pct']:.1f}% ({b['count']})", textposition="inside",
                marker_color=col, textfont=dict(color="white", size=13),
            ))
        fig_aud.update_layout(
            barmode="stack", height=165, xaxis=dict(range=[0, 100], title=f"% trong Top-{_rev_disp} ảnh có hard_score cao nhất"),
            yaxis=dict(showticklabels=False), margin=dict(t=20, b=35, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
        )
        st.plotly_chart(fig_aud, width="stretch")

        rk = audit_meta.get("by_rank", {})
        a1, a2, a3, a4 = st.columns(4)
        if _rev_disp <= 100 and "top_25" in rk:
            a1.metric("Nhiễu nhãn Top-25", f"{rk['top_25']['pct']}%", f"{rk['top_25']['count']}/{rk['top_25']['n']} ảnh")
            a2.metric("Nhiễu nhãn Top-50", f"{rk['top_50']['pct']}%", f"{rk['top_50']['count']}/{rk['top_50']['n']} ảnh")
            a3.metric(f"Nhiễu nhãn Top-{_rev_disp}", f"{audit_meta.get('label_issue_pct', 0)}%", f"{audit_meta.get('label_issue_count', 0)}/{_rev_disp} ảnh")
        else:
            a1.metric("Nhiễu nhãn Top-50", f"{rk.get('top_50', {}).get('pct', 0)}%", f"{rk.get('top_50', {}).get('count', 0)}/50 ảnh")
            a2.metric("Nhiễu nhãn Top-100", f"{rk.get('top_100', {}).get('pct', 0)}%", f"{rk.get('top_100', {}).get('count', 0)}/100 ảnh")
            a3.metric(f"Nhiễu nhãn Top-{_rev_disp}", f"{audit_meta.get('label_issue_pct', 0)}%", f"{audit_meta.get('label_issue_count', 0)}/{_rev_disp} ảnh")
        a4.metric("Ca khó thật do Model", f"{audit_meta.get('genuine_model_error_pct', 0)}%", f"{audit_meta.get('genuine_model_error_count', 0)}/{_rev_disp} ảnh")
    else:
        st.info("Chưa có dữ liệu chấm mắt `label_issue` trong `runs/round_1/mining/review/review_sheet.csv`.")

    col_cm, col_tide = st.columns([1.25, 0.95])
    with col_cm:
        st.subheader("Confusion Matrix + cột Miss")
        cm_files = sorted((paths.runs / "diagnostics").glob("confusion_matrix_*.csv"))
        if cm_files:
            cm_labels = [f.stem.replace("confusion_matrix_", "") for f in cm_files]
            cm_def = cm_labels.index(champ_tag) if champ_tag in cm_labels else len(cm_labels) - 1
            cm_pick = st.selectbox("Model xem Confusion Matrix:", cm_labels, index=cm_def)
            cm_df = pd.read_csv(paths.runs / "diagnostics" / f"confusion_matrix_{cm_pick}.csv", index_col=0)
            keep_c = [c for c in cm_df.index if c != "Miss"]
            mat = cm_df.loc[keep_c, keep_c + ["Miss"]]
            fig_cm = go.Figure(data=go.Heatmap(
                z=mat.to_numpy(), x=list(mat.columns), y=list(mat.index),
                text=[[f"{v:.1f}%" if v >= 0.5 else "" for v in row] for row in mat.to_numpy()],
                texttemplate="%{text}", colorscale="Blues", zmin=0, zmax=95,
            ))
            fig_cm.update_layout(height=420, xaxis_title="Dự đoán (hoặc Miss/FN)", yaxis_title="Ground Truth",
                                 margin=dict(t=20, b=40, l=20, r=20))
            st.plotly_chart(fig_cm, width="stretch")

    with col_tide:
        st.subheader(f"TIDE Oracle Δ {PRIMARY_LABEL} — Baseline")
        tide_df = load_diag_csv("tide_oracle_baseline.csv")
        if not tide_df.empty:
            dcol = "delta_primary_pts" if "delta_primary_pts" in tide_df.columns else "delta_mAP_pts"
            fig_tide = px.bar(
                tide_df.iloc[::-1], x=dcol, y="error_type", orientation="h",
                text=tide_df.iloc[::-1].apply(lambda r: f"+{r[dcol]:.2f} pts ({int(r['count']):,})", axis=1),
                color=dcol, color_continuous_scale="OrRd",
            )
            fig_tide.update_layout(height=420, showlegend=False, coloraxis_showscale=False,
                                   xaxis_title=f"Δ {PRIMARY_LABEL} tăng thêm nếu sửa hoàn toàn (điểm %)", yaxis_title="",
                                   margin=dict(t=20, b=40, l=10, r=25))
            fig_tide.update_traces(textposition="outside")
            st.plotly_chart(fig_tide, width="stretch")

    st.divider()
    st.subheader("Trình duyệt tương tác ảnh đã chấm mắt (`review_sheet.csv`)")
    rev_csv = paths.round_dir(1) / "mining" / "review" / "review_sheet.csv"
    if rev_csv.exists():
        rev = pd.read_csv(rev_csv)
        f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.4, 1.2])
        issue_f = f1.selectbox("Lọc nhãn nhiễu (`label_issue`):", ["Tất cả", "y (Lỗi nhãn GT)", "n (Lỗi thật của model)"])
        tod_f = f2.multiselect("Thời điểm (`timeofday`):", sorted(rev["timeofday"].dropna().unique()), default=[])
        kw_f = f3.text_input("Tìm trong ghi chú (`note`):", placeholder="vd: sai class, thiếu nhãn, gộp...")
        rank_rng = f4.slider("Khoảng hạng (`rank`):", 1, max(int(rev["rank"].max()), 2), (1, min(30, int(rev["rank"].max()))))

        sub_rev = rev[(rev["rank"] >= rank_rng[0]) & (rev["rank"] <= rank_rng[1])].copy()
        if issue_f.startswith("y"):
            sub_rev = sub_rev[sub_rev["label_issue"].astype(str).str.lower().str.strip() == "y"]
        elif issue_f.startswith("n"):
            sub_rev = sub_rev[sub_rev["label_issue"].astype(str).str.lower().str.strip() == "n"]
        if tod_f:
            sub_rev = sub_rev[sub_rev["timeofday"].isin(tod_f)]
        if kw_f.strip():
            sub_rev = sub_rev[sub_rev["note"].fillna("").str.contains(kw_f.strip(), case=False, regex=False)]

        st.caption(f"Khớp **{len(sub_rev)}** ảnh (hiển thị tối đa 12 ảnh đầu). Quy ước màu: **Xanh = TP · Vàng = FN · Đỏ = FP · Cam = Nhầm class**.")
        grid_items = sub_rev.head(12).to_dict("records")
        rev_dir = paths.round_dir(1) / "mining" / "review"
        for i in range(0, len(grid_items), 3):
            cols = st.columns(3)
            for col, item in zip(cols, grid_items[i : i + 3]):
                img_f = rev_dir / f"{int(item['rank']):04d}_{item['name']}"
                if img_f.exists():
                    col.image(str(img_f), width="stretch")
                lbl_val = str(item.get("label_issue", "")).strip().lower()
                tag = "🔴 NHIỄU NHÃN (y)" if lbl_val == "y" else ("🟢 LỖI MODEL (n)" if lbl_val == "n" else "⚪ Chưa chấm")
                col.markdown(
                    f"**#{int(item['rank'])}** · `{item['name']}` · {tag}  \n"
                    f"Score: `{item['hard_score']:.2f}` · FN=`{item['n_fn']}` FP=`{item['n_fp']}` · *{item['timeofday']}*  \n"
                    f"📝 {item.get('note', '')}"
                )
        with st.expander("Xem bảng chi tiết toàn bộ ảnh đã lọc"):
            st.dataframe(sub_rev[["rank", "name", "hard_score", "n_fn", "n_fp", "n_clsconf", "timeofday", "label_issue", "note"]],
                         width="stretch", hide_index=True)

    st.divider()
    st.subheader("Bộ lọc ứng viên thiếu nhãn chi phí thấp (`fp_bg` conf cao) & Xuất CVAT 1.1 XML")
    noise_grid = _fig_dir / "12_suspected_noise_grid.jpg"
    if noise_grid.exists():
        st.image(str(noise_grid), caption="Lưới 6 ca nghi ngờ thiếu nhãn GT tự tin cao nhất (fp_bg conf ≥ 0.80, IoU < 0.10)", width="stretch")
    hc_df = load_diag_csv("highconf_fp_candidates.csv")
    if not hc_df.empty:
        c_sl, c_n, c_dl = st.columns([1.2, 1.0, 1.2])
        min_c = c_sl.slider("Ngưỡng tự tin `fp_bg`:", 0.55, 0.95, 0.70, 0.01)
        top_k_xml = c_n.slider("Số ảnh xuất sang CVAT XML:", 10, 100, 30, 10)
        hc_sub = hc_df[hc_df["conf"] >= min_c]
        top_imgs = hc_sub.groupby("name").size().sort_values(ascending=False).head(top_k_xml).index.tolist()
        st.caption(
            f"Tìm thấy **{len(hc_sub):,}** box `fp_bg` có `conf ≥ {min_c:.2f}` trên **{hc_sub['name'].nunique():,}** ảnh `D_pool` "
            "(ứng viên ưu tiên cho bước QA/Relabel nhãn thiếu)."
        )
        if c_dl.button("📦 Tạo file CVAT 1.1 XML cho Top ảnh nghi thiếu nhãn"):
            _, pool_boxes = load_split(paths, "pool")
            xml_str = export_cvat_xml(
                top_imgs,
                pool_boxes[pool_boxes["name"].isin(top_imgs)],
                hc_sub[hc_sub["name"].isin(top_imgs)],
                cfg,
                conf_thr=min_c,
                task_name=f"bdd100k_missing_gt_top{top_k_xml}",
            )
            st.download_button(
                "⬇️ Tải về cvat_missing_gt_candidates.xml",
                data=xml_str.encode("utf-8"),
                file_name=f"cvat_missing_gt_top{top_k_xml}.xml",
                mime="application/xml",
            )
        st.dataframe(hc_sub[["name", "class_name", "conf", "x1", "y1", "x2", "y2"]].head(30), width="stretch", hide_index=True)


# ============================================================================= TAB 3
with tab3:
    img_roadmap = ROOT / "web_demo" / "assets" / "kich_ban_vong1_den_vong3.png"
    if img_roadmap.exists():
        st.subheader("Kịch bản chọn chiến lược & Lộ trình thực đo Vòng 0 → Vòng 3")
        st.image(
            str(img_roadmap),
            caption="Sơ đồ so sánh 3 chiến lược từ Top 1 Vòng 1 (E2_hard100) và lộ trình tích lũy chống quên Vòng 0 → Vòng 3 (số liệu thực đo trên D_test khóa cứng).",
            width="stretch",
        )
        st.divider()

    st.subheader(f"Release Gate 3 cửa & Tổng hợp kết quả {_round_chain} ({PRIMARY_LABEL})")
    win_badges = []
    for r_idx in (1, 2, 3):
        wf_r = find_winner_file(paths, r_idx)
        if wf_r is not None:
            try:
                w_info = json.loads(wf_r.read_text(encoding="utf-8"))
                w_val = float(w_info.get("value", 0.0)) * 100.0
                win_badges.append(f"**Winner Vòng {r_idx}:** `{w_info.get('exp')}` (`{w_info.get('metric', PRIMARY_METRIC)} = {w_val:.2f}%`)")
            except Exception:
                pass
    if win_badges:
        st.caption(" · ".join(win_badges))
    if not ps_gate.empty:
        controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
        passed_rows = ps_gate[(ps_gate["release_gate"] == "PASS") & (~ps_gate["exp"].isin(controls))].sort_values(p_all_col, ascending=False)
        cand_rows = ps_gate[~ps_gate["exp"].isin(controls)].sort_values(p_all_col, ascending=False)
        champ_r = passed_rows.iloc[0] if len(passed_rows) else cand_rows.iloc[0]
        norm_msg = (
            f", `Test_normal = {champ_r[p_norm_col]:.2f}%` ({champ_r['delta_test_normal']:+.2f}%)"
            if (p_norm_col in champ_r and not pd.isna(champ_r.get(p_norm_col))) else ""
        )
        st.success(
            f"**Quyết định Release Gate (Chỉ số chính: `{PRIMARY_LABEL}`):** "
            f"Model dẫn đầu hiện tại là **`{champ_r['label']}`** — **`{PRIMARY_LABEL} = {champ_r[p_all_col]:.2f}%`** "
            f"(`{champ_r['delta_all']:+.2f}%` vs Baseline, `mAP@50:95 = {champ_r['mAP_all']:.2f}%`, "
            f"`Test_hard = {champ_r[p_hard_col]:.2f}%` [`{champ_r['delta_test_hard']:+.2f}%`]{norm_msg}) — Trạng thái: **`{champ_r['release_gate']}`**."
        )
        gate_cols = [
            "label", "gate_ref", p_all_col, "delta_all", "mAP_all", "delta_vs_champ",
            p_hard_col, "delta_test_hard", p_norm_col, "delta_test_normal",
            "AP_rare", "AP_VRU", "gate1_overall_ci", "gate2_test_hard", "gate3_regression_normal", "release_gate",
        ]
        gate_cols = list(dict.fromkeys(c for c in gate_cols if c in ps_gate.columns))
        disp = ps_gate[gate_cols].rename(columns={
            "label": "Thí nghiệm", "gate_ref": "Mốc Gate",
            p_all_col: f"{PRIMARY_LABEL} All (%)", "delta_all": "Δ vs M0", "mAP_all": "mAP50:95 (%)",
            "delta_vs_champ": "Δ vs Gate", p_hard_col: "Test_hard (%)", "delta_test_hard": "Δ Hard",
            p_norm_col: "Test_normal (%)", "delta_test_normal": "Δ Normal",
            "AP_rare": "Bus/Truck (%)", "AP_VRU": "VRU (%)",
            "gate1_overall_ci": "G1: CI>0", "gate2_test_hard": "G2: Hard↑",
            "gate3_regression_normal": "G3: Normal OK", "release_gate": "Release Gate",
        })
        st.dataframe(disp, width="stretch", hide_index=True)

        rq_df = build_dynamic_rq_rows(ps_gate, paths)
        if not rq_df.empty:
            with st.expander("📋 Tóm tắt trả lời 4 Câu hỏi Nghiên cứu (RQ1–RQ4)", expanded=True):
                st.dataframe(rq_df, width="stretch", hide_index=True)

        pcol1, pcol2 = st.columns(2)
        with pcol1:
            pts = ps_gate[ps_gate["round"] > 0].copy()
            if not pts.empty and not pts["delta_test_normal"].isna().all():
                fig_ps = px.scatter(
                    pts, x="delta_test_normal", y="delta_test_hard", text="label",
                    color="release_gate", symbol=pts["round"].astype(str),
                    color_discrete_map={"PASS": "#10b981", "HOLD": "#ef4444"},
                    labels={
                        "delta_test_normal": f"Stability: Δ {PRIMARY_LABEL} trên Test_normal (điểm % vs M0)",
                        "delta_test_hard": f"Plasticity: Δ {PRIMARY_LABEL} trên Test_hard (điểm % vs M0)",
                        "symbol": "Vòng",
                    },
                    title="Plasticity (Test_hard) vs. Stability (Test_normal)",
                )
                fig_ps.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
                fig_ps.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
                fig_ps.update_traces(textposition="top center", marker=dict(size=13))
                fig_ps.update_layout(height=420)
                st.plotly_chart(fig_ps, width="stretch")
            else:
                st.info("Chưa có lát cắt `test_normal` — chạy `python scripts/reeval_cached_slices.py` rồi chạy lại `python -m pipeline.diagnostics`.")

        with pcol2:
            if not res_df.empty:
                cls_src = res_df[res_df["slice"] == "all"].copy()
                cls_src["label"] = np.where(cls_src["round"] == 0, "Baseline", "R" + cls_src["round"].astype(str) + " " + cls_src["exp"])
                ap_pref = "ap50_" if PRIMARY_METRIC == "mAP50" and any(c.startswith("ap50_") for c in cls_src.columns) else "ap_"
                target_cols = [f"{ap_pref}{c.replace(' ', '_')}" for c in names if f"{ap_pref}{c.replace(' ', '_')}" in cls_src.columns]
                if target_cols:
                    for tc in target_cols:
                        cls_src[tc] = (cls_src[tc] * 100.0).round(2)
                    melted = cls_src.melt(id_vars=["label", "round"], value_vars=target_cols, var_name="Class", value_name="AP (%)")
                    melted["Class"] = melted["Class"].str.replace(ap_pref, "", regex=False).str.replace("_", " ", regex=False)
                    fig_vru = px.bar(melted, x="Class", y="AP (%)", color="label", barmode="group",
                                     title=f"So sánh AP từng class ADAS ({'AP@50' if ap_pref == 'ap50_' else 'AP@50:95'})")
                    fig_vru.update_layout(height=420)
                    st.plotly_chart(fig_vru, width="stretch")

        # Multi-scenario Round 2 breakdown (scen1_ablation & scen2_traj) when present in res_df
        r2_exps_present = set(res_df[res_df["round"] == 2]["exp"]) if not res_df.empty else set()
        if any(e.startswith(("scen1_", "scen2_")) for e in r2_exps_present):
            st.subheader("Phân tích Đa Kịch bản Vòng 2: Kịch bản 1 (Ablation từ E2) vs. Kịch bản 2 (Quỹ đạo độc lập)")
            all_sl = res_df[res_df["slice"] == "all"].set_index(["round", "exp"])
            hard_sl = res_df[res_df["slice"] == "test_hard"].set_index(["round", "exp"])
            p_m = PRIMARY_METRIC if PRIMARY_METRIC in res_df.columns else "mAP50"
            m0_v = float(all_sl.loc[(0, "baseline"), p_m]) * 100.0 if (0, "baseline") in all_sl.index else float("nan")
            r1_e2_v = float(all_sl.loc[(1, "E2_hard100"), p_m]) * 100.0 if (1, "E2_hard100") in all_sl.index else float("nan")
            s1_e1_v = float(all_sl.loc[(2, "scen1_E1_random"), p_m]) * 100.0 if (2, "scen1_E1_random") in all_sl.index else float("nan")

            sc_col1, sc_col2 = st.columns(2)
            with sc_col1:
                st.markdown("**Kịch bản 1 (`scen1_ablation` — Khởi tạo chung `R1 E2_hard100`, +2.000 ảnh)**")
                s1_rows = []
                for e_s1 in ["scen1_E3_mix70", "scen1_E1_random", "scen1_E4_mix50", "scen1_E2_hard100"]:
                    if (2, e_s1) in all_sl.index:
                        v_all = float(all_sl.loc[(2, e_s1), p_m]) * 100.0
                        v_map = float(all_sl.loc[(2, e_s1), "mAP"]) * 100.0
                        v_hard = float(hard_sl.loc[(2, e_s1), p_m]) * 100.0 if (2, e_s1) in hard_sl.index else float("nan")
                        s1_rows.append({
                            "Nhánh Vòng 2": e_s1,
                            f"{PRIMARY_LABEL} (%)": round(v_all, 2),
                            "mAP50:95 (%)": round(v_map, 2),
                            "Test_hard (%)": round(v_hard, 2),
                            "Δ vs R1 E2": round(v_all - r1_e2_v, 2) if not np.isnan(r1_e2_v) else np.nan,
                            "Δ vs scen1_E1": round(v_all - s1_e1_v, 2) if not np.isnan(s1_e1_v) else np.nan,
                        })
                if s1_rows:
                    st.dataframe(pd.DataFrame(s1_rows).sort_values(f"{PRIMARY_LABEL} (%)", ascending=False), width="stretch", hide_index=True)

            with sc_col2:
                st.markdown("**Kịch bản 2 (`scen2_traj` — Quỹ đạo tích lũy nối tiếp M0 → V1 → V2)**")
                s2_rows = []
                traj_specs = [
                    ("Mix 70:30 (Hard+Base)", "E3_mix70", "scen2_E3_mix70"),
                    ("100% Hard (0 Replay)", "E2_hard100", "scen1_E2_hard100"),
                    ("Mix 50:50 (Hard+Base)", "E4_mix50", "scen2_E4_mix50"),
                    ("Random Baseline", "E1_random", "scen2_E1_random"),
                ]
                for strat_lbl, e_v1, e_v2 in traj_specs:
                    if (1, e_v1) in all_sl.index and (2, e_v2) in all_sl.index:
                        v1_p = float(all_sl.loc[(1, e_v1), p_m]) * 100.0
                        v2_p = float(all_sl.loc[(2, e_v2), p_m]) * 100.0
                        v2_h = float(hard_sl.loc[(2, e_v2), p_m]) * 100.0 if (2, e_v2) in hard_sl.index else float("nan")
                        s2_rows.append({
                            "Quỹ đạo chiến lược": strat_lbl,
                            "Vòng 1 (%)": round(v1_p, 2),
                            "Vòng 2 (%)": round(v2_p, 2),
                            "Δ (V2 − V1)": round(v2_p - v1_p, 2),
                            "Tổng Δ vs M0": round(v2_p - m0_v, 2) if not np.isnan(m0_v) else np.nan,
                            "V2 Test_hard (%)": round(v2_h, 2),
                        })
                if s2_rows:
                    st.dataframe(pd.DataFrame(s2_rows).sort_values("Vòng 2 (%)", ascending=False), width="stretch", hide_index=True)
                    st.caption("*Lưu ý: `scen2_E2_hard100` trùng đầu vào 100% với `scen1_E2_hard100` (cùng từ `R1 E2_hard100` đào tiếp +2.000 ảnh hard, 0 replay).*")
    else:
        st.info("Chưa có `runs/diagnostics/plasticity_stability_gate.csv` — chạy `python -m pipeline.diagnostics` để tạo bảng Release Gate.")

    dev_gate = load_diag_csv("dev_validation_gate.csv")
    if not dev_gate.empty:
        st.subheader("Validation Gate kiểm tra chéo trên D_dev (chống rò rỉ D_test)")
        cols_keep = [c for c in ["rank_dev", "label", "dev_mAP50", "dev_mAP", "test_mAP50", "test_mAP", "rank_test", "top1_agree"] if c in dev_gate.columns]
        st.dataframe(
            dev_gate[cols_keep].rename(columns={
                "rank_dev": "Hạng D_dev", "label": "Model", "dev_mAP50": "D_dev mAP50 (%)",
                "dev_mAP": "D_dev mAP (%)", "test_mAP50": "D_test mAP50 (%)",
                "test_mAP": "D_test mAP (%)", "rank_test": "Hạng D_test", "top1_agree": "Khớp Top-1 ✔",
            }),
            width="stretch", hide_index=True,
        )

    st.subheader("Kiểm định thống kê Paired Bootstrap 95% CI")
    ci_r1 = find_run_file(paths, "round_1", "significance", "bootstrap_ci.csv")
    ci_r2 = find_run_file(paths, "round_2", "significance", "bootstrap_ci.csv")
    ci_r3 = find_run_file(paths, "round_3", "significance", "bootstrap_ci.csv")
    bc1, bc2 = st.columns(2)
    for col_box, ci_path, title_r, key_s in [
        (bc1, ci_r1, "Vòng 1 (`round_1/significance/bootstrap_ci.csv`)", "ci_ref1"),
        (bc2, ci_r2, "Vòng 2 (`round_2/significance/bootstrap_ci.csv`)", "ci_ref2"),
    ]:
        if ci_path.exists():
            with col_box:
                st.markdown(f"**{title_r}**")
                d_ci = pd.read_csv(ci_path)
                m_col = str(d_ci["metric"].iloc[0]) if "metric" in d_ci.columns and len(d_ci) else PRIMARY_METRIC
                ref_pick = st.selectbox("Mốc so sánh:", sorted(d_ci["reference"].unique()), index=0, key=key_s)
                cols_ci = [c for c in ["slice", "exp", m_col, "delta", "ci_low", "ci_high", "p_le_0", "significant"] if c in d_ci.columns]
                show_ci = d_ci[d_ci["reference"] == ref_pick][cols_ci].copy()
                for c in [m_col, "delta", "ci_low", "ci_high"]:
                    if c in show_ci.columns:
                        show_ci[c] = (show_ci[c] * 100).round(2)
                st.dataframe(show_ci, width="stretch", hide_index=True)
    if ci_r3.exists():
        st.markdown("**Vòng 3 (`round_3/significance/bootstrap_ci.csv`)**")
        d3 = pd.read_csv(ci_r3)
        m3 = str(d3["metric"].iloc[0]) if "metric" in d3.columns and len(d3) else PRIMARY_METRIC
        ref3 = st.selectbox("Mốc so sánh R3:", sorted(d3["reference"].unique()), index=0, key="ci_ref3")
        cols3 = [c for c in ["slice", "exp", m3, "delta", "ci_low", "ci_high", "p_le_0", "significant"] if c in d3.columns]
        show3 = d3[d3["reference"] == ref3][cols3].copy()
        for c in [m3, "delta", "ci_low", "ci_high"]:
            if c in show3.columns:
                show3[c] = (show3[c] * 100).round(2)
        st.dataframe(show3, width="stretch", hide_index=True)

    st.subheader("Chi tiết kết quả theo lát cắt (`all`, `test_hard`, `test_normal`, ...)")
    if not res_df.empty:
        avail_sl = sorted(res_df["slice"].unique())
        sl_pick = st.selectbox("Chọn lát cắt đánh giá:", avail_sl, index=avail_sl.index("all") if "all" in avail_sl else 0)
        sub_r = res_df[res_df["slice"] == sl_pick].copy()
        ap_pref = "ap50_" if PRIMARY_METRIC == "mAP50" and any(c.startswith("ap50_") for c in sub_r.columns) else "ap_"
        num_cols = ["mAP50", "mAP", "mAP75", "APs", "APm", "APl", "AR"] + [c for c in sub_r.columns if c.startswith(ap_pref)]
        num_cols = [c for c in num_cols if c in sub_r.columns]
        for c in num_cols:
            sub_r[c] = (sub_r[c] * 100).round(2)
        st.dataframe(sub_r[["round", "exp", "n_images"] + num_cols], width="stretch", hide_index=True)

    eb_df = load_diag_csv("error_breakdown_comparison.csv")
    if not eb_df.empty:
        with st.expander("Bảng so sánh 5 loại lỗi & FP / ảnh"):
            st.dataframe(eb_df, width="stretch", hide_index=True)

    st.subheader("Bộ biểu đồ & ảnh ghép báo cáo chuẩn Slide (01–12)")
    figs = (
        sorted(p for p in (list(_fig_dir.glob("*.png")) + list(_fig_dir.glob("*.jpg"))) if p.name[:2].isdigit())
        if _fig_dir.exists() else []
    )
    if figs:
        for i in range(0, len(figs), 2):
            fcols = st.columns(2)
            for fc, fp in zip(fcols, figs[i : i + 2]):
                fc.image(str(fp), caption=fp.name, width="stretch")
    else:
        st.info("Chưa có biểu đồ trong `reports/figures/`. Chạy `make_figures.py`, `make_extended_figures.py` và `make_static_qc_artifacts.py`.")


# ============================================================================= TAB 4
with tab4:
    st.subheader("Phòng Lab So sánh trực quan & Kiểm thử Ngoài miền (Active Learning)")
    if len(weights_map) < 1:
        st.warning("Chưa tìm thấy file trọng số `best.pt` nào trong thư mục `RUNS_DIR`.")
    else:
        w_keys = list(weights_map.keys())
        def_b_idx = w_keys.index(champ_reg_key) if champ_reg_key in w_keys else len(w_keys) - 1
        c_m1, c_m2, c_cf, c_gt = st.columns([1.3, 1.3, 1.0, 0.8])
        model_a_k = c_m1.selectbox("Model A (Trái):", w_keys, index=0)
        model_b_k = c_m2.selectbox("Model B (Phải):", w_keys, index=def_b_idx)
        conf_thr = c_cf.slider("Ngưỡng Confidence:", 0.10, 0.85, 0.30, 0.05)
        show_gt = c_gt.checkbox("Hiện Ground Truth", value=True)

        test_imgs, test_boxes = load_test_meta()
        has_local_test = not test_imgs.empty and paths.split_images_dir("test").is_dir()
        mode = st.radio(
            "Nguồn ảnh kiểm thử:",
            ["🏆 Top ca cứu lỗi thật (FN → TP trên D_test)", "🌙 Chọn theo lát cắt (D_test)", "📤 Tải ảnh ngoài đời thực (Domain Shift)"],
            index=0 if has_local_test else 2,
            horizontal=True,
        )

        rgb_src = None
        selected_img_name = None
        gt_for_img = None

        if mode.startswith("🏆"):
            diag_dirs = [d for d in [paths.runs / "diagnostics", Path("/content/work/web_demo_runs/diagnostics"), Path("/content/work/runs/diagnostics")] if d.is_dir()]
            rc_files = sorted({f for d in diag_dirs for f in d.glob("rescued_cases_*.csv")})
            if rc_files and has_local_test:
                pref_rc = find_run_file(paths, "diagnostics", f"rescued_cases_{champ_tag}.csv")
                rc_path = pref_rc if pref_rc.exists() else rc_files[0]
                rc_df = pd.read_csv(rc_path)
                rc_f1, rc_f2 = st.columns([1.0, 2.2])
                only_ctx = rc_f1.selectbox("Lọc bối cảnh:", ["Tất cả ca cứu tốt nhất", "Ban đêm (night)", "Mưa / Tuyết", "Có cứu người đi bộ (VRU)"])
                if only_ctx == "Ban đêm (night)":
                    rc_view = rc_df[rc_df["timeofday"] == "night"]
                elif only_ctx == "Mưa / Tuyết":
                    rc_view = rc_df[rc_df["weather"].isin(["rainy", "snowy"])]
                elif only_ctx.startswith("Có cứu"):
                    rc_view = rc_df[rc_df["net_rescued_vru"] > 0]
                else:
                    rc_view = rc_df
                top_rc = rc_view.head(40)
                opts = {
                    f"[{r.timeofday}/{r.weather}] {r.name} | Cứu +{int(r.rescued)} FN→TP (ròng {int(r.net_rescued):+d}, VRU {int(r.net_rescued_vru):+d})": r.name
                    for r in top_rc.itertuples()
                }
                if opts:
                    pick_lbl = rc_f2.selectbox("Chọn ca cứu lỗi từ D_test:", list(opts.keys()))
                    selected_img_name = opts[pick_lbl]
                    p_img = paths.image_path("test", selected_img_name)
                    if p_img.exists():
                        rgb_src = np.array(Image.open(p_img).convert("RGB"))
                        gt_for_img = test_boxes[test_boxes["name"] == selected_img_name]
            elif not has_local_test:
                st.info("Chưa giải nén ảnh `D_test` vào `WORK_DIR` — chuyển sang mục **📤 Tải ảnh ngoài đời thực** hoặc chạy cell giải nén `work.zip` trong notebook 04.")
            else:
                st.info("Chưa có bảng `rescued_cases_*.csv` — chạy `python -m pipeline.diagnostics` hoặc chọn theo lát cắt / tải ảnh trực tiếp.")

        elif mode.startswith("🌙"):
            if has_local_test:
                masks = all_slices(test_imgs, cfg)
                s1, s2 = st.columns([1.0, 2.2])
                sl_opts = [s for s in ["night", "rain_snow", "has_rare", "many_small", "crowded", "test_hard", "test_normal"] if s in masks]
                sl_pick = s1.selectbox("Lát cắt D_test:", sl_opts)
                sub_names = test_imgs.loc[masks[sl_pick], "name"].head(50).tolist()
                selected_img_name = s2.selectbox("Chọn ảnh trong lát cắt:", sub_names)
                p_img = paths.image_path("test", selected_img_name)
                if p_img.exists():
                    rgb_src = np.array(Image.open(p_img).convert("RGB"))
                    gt_for_img = test_boxes[test_boxes["name"] == selected_img_name]
            else:
                st.info("Chưa giải nén ảnh `D_test` vào `WORK_DIR` — hãy chuyển sang mục **📤 Tải ảnh ngoài đời thực** để upload ảnh trực tiếp.")

        else:
            up = st.file_uploader(
                "Tải ảnh đường phố / dashcam thực tế (.jpg, .jpeg, .png, .webp, .bmp):",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
            )
            if up is not None:
                rgb_src = np.array(Image.open(up).convert("RGB"))
                selected_img_name = up.name
                gt_for_img = None

        if rgb_src is not None:
            ma = load_yolo_model(weights_map[model_a_k])
            mb = load_yolo_model(weights_map[model_b_k])
            bgr_in = cv2.cvtColor(rgb_src, cv2.COLOR_RGB2BGR)

            t0 = time.perf_counter()
            ra = ma.predict(bgr_in, imgsz=cfg["eval"]["imgsz"], conf=conf_thr, verbose=False)[0]
            ta = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            rb = mb.predict(bgr_in, imgsz=cfg["eval"]["imgsz"], conf=conf_thr, verbose=False)[0]
            tb = (time.perf_counter() - t1) * 1000.0

            vis_a = draw_detections_with_gt(rgb_src, ra, gt_for_img, names, show_gt=show_gt)
            vis_b = draw_detections_with_gt(rgb_src, rb, gt_for_img, names, show_gt=show_gt)

            vc1, vc2 = st.columns(2)
            vc1.image(vis_a, caption=f"{model_a_k} · {len(ra.boxes)} vật · {ta:.1f} ms", width="stretch")
            vc2.image(vis_b, caption=f"{model_b_k} · {len(rb.boxes)} vật · {tb:.1f} ms", width="stretch")

            ca_s = pd.Series([names[int(c)] for c in ra.boxes.cls.cpu().numpy()]).value_counts() if len(ra.boxes) else pd.Series(dtype=int)
            cb_s = pd.Series([names[int(c)] for c in rb.boxes.cls.cpu().numpy()]).value_counts() if len(rb.boxes) else pd.Series(dtype=int)
            present_cls = sorted(set(ca_s.index) | set(cb_s.index) | (set(gt_for_img["cls"].map(dict(enumerate(names)))) if gt_for_img is not None and len(gt_for_img) else set()))
            rows_cmp = []
            gt_s = gt_for_img["cls"].map(dict(enumerate(names))).value_counts() if gt_for_img is not None and len(gt_for_img) else pd.Series(dtype=int)
            for cname in present_cls:
                va = int(ca_s.get(cname, 0))
                vb = int(cb_s.get(cname, 0))
                row = {"Class": cname}
                if gt_for_img is not None:
                    row["Ground Truth"] = int(gt_s.get(cname, 0))
                row[model_a_k] = va
                row[model_b_k] = vb
                row["Δ (B − A)"] = vb - va
                rows_cmp.append(row)
            st.markdown("#### Bảng đối chiếu số vật thể phát hiện theo Class")
            st.dataframe(pd.DataFrame(rows_cmp), width="stretch", hide_index=True)

            gray_mean = float(cv2.cvtColor(rgb_src, cv2.COLOR_RGB2GRAY).mean())
            ref_mean, ref_std = load_base_brightness_ref()
            z_drift = (gray_mean - ref_mean) / max(ref_std, 1e-6)
            w_c = load_base_class_weights()
            rb_low = mb.predict(bgr_in, imgsz=cfg["eval"]["imgsz"], conf=0.10, verbose=False)[0]
            unc_val = compute_single_image_unc_score(rb_low, w_c)

            d1, d2, d3 = st.columns(3)
            d1.metric("Độ sáng ảnh (Brightness)", f"{gray_mean:.1f} / 255", f"z = {z_drift:+.2f} vs D_base ({ref_mean:.0f})")
            drift_lbl = "⚠️ Cảnh báo Drift (Rất tối / Chói)" if abs(z_drift) > 1.5 else "✅ Trong miền phân phối D_base"
            d2.metric("Trạng thái Data Drift", drift_lbl)
            d3.metric("Điểm bất định E5 (`unc_score`)", f"{unc_val:.2f}", "Càng cao → càng ưu tiên gán nhãn")

            dl_c1, dl_c2 = st.columns(2)
            sbs_img = np.hstack([vis_a, vis_b])
            buf_png = io.BytesIO()
            Image.fromarray(sbs_img).save(buf_png, format="PNG")
            dl_c1.download_button(
                "🖼️ Tải ảnh ghép Side-by-Side (.png)",
                data=buf_png.getvalue(),
                file_name=f"{Path(selected_img_name).stem}_compare.png",
                mime="image/png",
            )
            if len(rb.boxes):
                xy = rb.boxes.xyxy.cpu().numpy()
                pred_df_one = pd.DataFrame({
                    "name": selected_img_name,
                    "cls": rb.boxes.cls.cpu().numpy().astype(int),
                    "conf": rb.boxes.conf.cpu().numpy(),
                    "x1": xy[:, 0], "y1": xy[:, 1], "x2": xy[:, 2], "y2": xy[:, 3],
                })
                xml_one = export_cvat_xml([selected_img_name], gt_for_img, pred_df_one, cfg, conf_thr=conf_thr, task_name="live_demo_export")
                dl_c2.download_button(
                    "⬇️ Xuất nhãn dự đoán ảnh này sang CVAT 1.1 XML",
                    data=xml_one.encode("utf-8"),
                    file_name=f"{Path(selected_img_name).stem}_cvat.xml",
                    mime="application/xml",
                )


# ============================================================================= TAB 5
with tab5:
    st.subheader("Benchmark Triển khai Thực tế: Native End-to-End ONNX (NMS-Free)")
    if onnx_bench and onnx_bench.get("benchmarks"):
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Model đóng gói ONNX", str(onnx_bench.get("model_label")))
        b2.metric("Kích thước (.pt → .onnx)", f"{onnx_bench.get('onnx_size_mb')} MB", f"PyTorch: {onnx_bench.get('pt_size_mb')} MB")
        b3.metric("Output Tensor", str(onnx_bench.get("output_shape")), "NMS-Free ✔" if onnx_bench.get("nms_free_end2end") else "Standard")
        b4.metric("GPU đo thực tế", str(onnx_bench.get("gpu_name")).replace("NVIDIA GeForce ", ""))

        bdf = pd.DataFrame(onnx_bench["benchmarks"])
        fig_fps = px.bar(
            bdf, x="backend", y="fps", text=bdf.apply(lambda r: f"{r['fps']:.1f} FPS ({r['mean_ms']:.1f} ms)", axis=1),
            color="fps", color_continuous_scale="Tealgrn",
            title=f"Tốc độ suy luận (FPS, batch=1, imgsz={onnx_bench.get('imgsz', _imgsz)}) — Ngưỡng Real-time ADAS = 30 FPS",
        )
        fig_fps.add_hline(y=30.0, line_dash="dash", line_color="#f97316", annotation_text="Real-time ADAS (30 FPS)")
        fig_fps.update_traces(textposition="outside")
        fig_fps.update_layout(height=380, coloraxis_showscale=False, xaxis_title="", yaxis_title="FPS")
        st.plotly_chart(fig_fps, width="stretch")
        st.dataframe(bdf, width="stretch", hide_index=True)
    else:
        st.info("Chưa có `runs/onnx_benchmark.json` — chạy `python scripts/export_onnx_benchmark.py` để tạo benchmark thực tế.")

    st.divider()
    st.subheader("Phòng Lab So sánh Video Lái xe (`.mp4`) Side-by-Side")
    if len(weights_map) >= 1:
        w_keys = list(weights_map.keys())
        def_vb_idx = w_keys.index(champ_reg_key) if champ_reg_key in w_keys else len(w_keys) - 1
        vc_a, vc_b, vc_c, vc_f, vc_s = st.columns([1.2, 1.2, 0.85, 0.9, 0.75])
        va_k = vc_a.selectbox("Model Trái (Video):", w_keys, index=0, key="vid_ma")
        vb_k = vc_b.selectbox("Model Phải (Video):", w_keys, index=def_vb_idx, key="vid_mb")
        v_conf = vc_c.slider("Confidence:", 0.10, 0.80, 0.30, 0.05, key="vid_conf")
        max_frames = vc_f.slider("Số frame tối đa:", 15, 300, 90, 15)
        frame_stride = vc_s.selectbox("Bước nhảy frame:", [1, 2, 3, 5], index=1, help="Stride=2 lấy 1 frame mỗi 2 frame (xử lý nhanh gấp đôi mà vẫn giữ đúng tốc độ phát thực tế)")

        _t_imgs_v, _ = load_test_meta()
        _has_test_v = not _t_imgs_v.empty and paths.split_images_dir("test").is_dir()
        vid_mode = st.radio(
            "Chọn nguồn video:",
            ["🎬 Clip tổng hợp từ các ca cứu lỗi D_test (không cần chuẩn bị file)", "📤 Tải video lái xe .mp4 từ máy"],
            index=0 if _has_test_v else 1,
            horizontal=True,
        )
        up_vid = (
            st.file_uploader("Tải video hành trình / dashcam (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`):", type=["mp4", "mov", "avi", "mkv", "webm"])
            if vid_mode.startswith("📤") else None
        )

        if st.button("▶️ Chạy so sánh Video Side-by-Side", type="primary"):
            ma = load_yolo_model(weights_map[va_k])
            mb = load_yolo_model(weights_map[vb_k])
            frames_bgr = []
            fps_out = 5.0

            if vid_mode.startswith("🎬"):
                diag_dirs = [d for d in [paths.runs / "diagnostics", Path("/content/work/web_demo_runs/diagnostics"), Path("/content/work/runs/diagnostics")] if d.is_dir()]
                rc_files = sorted({f for d in diag_dirs for f in d.glob("rescued_cases_*.csv")})
                if rc_files:
                    pref_rc = find_run_file(paths, "diagnostics", f"rescued_cases_{champ_tag}.csv")
                    rc_df = pd.read_csv(pref_rc if pref_rc.exists() else rc_files[0])
                    pick_names = rc_df.head(min(max_frames, 30))["name"].tolist()
                else:
                    pick_names = _t_imgs_v["name"].head(min(max_frames, 25)).tolist() if not _t_imgs_v.empty else []
                for n in pick_names:
                    p = paths.image_path("test", n)
                    if p.exists():
                        im = cv2.imread(str(p))
                        if im is not None:
                            frames_bgr.append(im)
                fps_out = 2.0
                if not frames_bgr:
                    st.warning("Chưa có ảnh `D_test` cục bộ — hãy chọn **📤 Tải video lái xe .mp4 từ máy**.")
            elif up_vid is not None:
                suffix = Path(up_vid.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                    tf.write(up_vid.getvalue())
                    tmp_in = tf.name
                try:
                    cap = cv2.VideoCapture(tmp_in)
                    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                    if src_fps <= 0 or src_fps > 120:
                        src_fps = 24.0
                    fps_out = max(1.0, round(src_fps / float(frame_stride), 2))
                    raw_idx = 0
                    while len(frames_bgr) < max_frames:
                        ok, frm = cap.read()
                        if not ok:
                            break
                        if raw_idx % int(frame_stride) == 0:
                            frames_bgr.append(frm)
                        raw_idx += 1
                    cap.release()
                finally:
                    Path(tmp_in).unlink(missing_ok=True)
            else:
                st.warning("Vui lòng tải lên một file video trước khi bấm chạy.")

            if frames_bgr:
                prog = st.progress(0.0, text="Đang suy luận từng frame trên GPU...")
                out_frames_rgb = []
                stats_rows = []
                panel_w, panel_h = 640, 360
                out_w, out_h = panel_w * 2, panel_h
                tmp_dir = Path(tempfile.mkdtemp(prefix="adas_vid_"))
                raw_mp4 = tmp_dir / "raw_mp4v.mp4"
                h264_mp4 = tmp_dir / "side_by_side_h264.mp4"
                try:
                    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (out_w, out_h))
                    t_start = time.perf_counter()
                    for idx, frm in enumerate(frames_bgr):
                        ra = ma.predict(frm, imgsz=cfg["eval"]["imgsz"], conf=v_conf, verbose=False)[0]
                        rb = mb.predict(frm, imgsz=cfg["eval"]["imgsz"], conf=v_conf, verbose=False)[0]
                        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                        pa = cv2.resize(draw_detections_with_gt(rgb, ra, None, names, False), (panel_w, panel_h))
                        pb = cv2.resize(draw_detections_with_gt(rgb, rb, None, names, False), (panel_w, panel_h))
                        cv2.rectangle(pa, (0, 0), (panel_w, 34), (15, 23, 42), -1)
                        cv2.rectangle(pb, (0, 0), (panel_w, 34), (15, 23, 42), -1)
                        cv2.putText(pa, f"{va_k} | {len(ra.boxes)} obj", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (248, 250, 252), 2, cv2.LINE_AA)
                        cv2.putText(pb, f"{vb_k} | {len(rb.boxes)} obj", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (52, 211, 153), 2, cv2.LINE_AA)
                        comb = np.hstack([pa, pb])
                        writer.write(cv2.cvtColor(comb, cv2.COLOR_RGB2BGR))
                        out_frames_rgb.append(comb)
                        stats_rows.append({"frame": idx + 1, va_k: len(ra.boxes), vb_k: len(rb.boxes)})
                        prog.progress((idx + 1) / len(frames_bgr), text=f"Đang xử lý frame {idx+1}/{len(frames_bgr)}...")
                    writer.release()
                    elapsed_s = max(time.perf_counter() - t_start, 1e-6)
                    prog.progress(1.0, text="Đang đóng gói video H.264 phát trực tiếp trên trình duyệt...")

                    final_mp4 = raw_mp4
                    is_h264 = False
                    if shutil.which("ffmpeg"):
                        proc = subprocess.run(
                            [
                                "ffmpeg", "-y", "-loglevel", "error",
                                "-i", str(raw_mp4),
                                "-vcodec", "libx264", "-preset", "ultrafast",
                                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                str(h264_mp4),
                            ],
                            capture_output=True,
                            check=False,
                        )
                        if proc.returncode == 0 and h264_mp4.exists() and h264_mp4.stat().st_size > 0:
                            final_mp4 = h264_mp4
                            is_h264 = True
                    prog.empty()

                    st.session_state["video_frames"] = out_frames_rgb
                    st.session_state["video_stats"] = pd.DataFrame(stats_rows)
                    st.session_state["video_mp4_bytes"] = final_mp4.read_bytes()
                    st.session_state["video_h264"] = is_h264
                    st.session_state["video_meta"] = {
                        "n_frames": len(frames_bgr),
                        "elapsed_s": elapsed_s,
                        "pair_fps": len(frames_bgr) / elapsed_s,
                        "single_est_fps": (2.0 * len(frames_bgr)) / elapsed_s,
                        "fps_out": fps_out,
                    }
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        if "video_frames" in st.session_state and st.session_state["video_frames"]:
            vframes = st.session_state["video_frames"]
            vstats = st.session_state["video_stats"]
            vmeta = st.session_state.get("video_meta", {})
            if vmeta:
                vm1, vm2, vm3, vm4 = st.columns(4)
                vm1.metric("Số frame đã xử lý", f"{vmeta.get('n_frames', len(vframes))} frames")
                vm2.metric("Tổng thời gian chạy", f"{vmeta.get('elapsed_s', 0):.2f} s")
                vm3.metric("Tốc độ cặp 2 model", f"{vmeta.get('pair_fps', 0):.1f} FPS")
                vm4.metric("Tốc độ trung bình / 1 model", f"{vmeta.get('single_est_fps', 0):.1f} FPS")

            if st.session_state.get("video_h264", False):
                st.video(st.session_state["video_mp4_bytes"], format="video/mp4")
            else:
                st.caption("*(Máy hiện tại chưa cài `ffmpeg` H.264 nên dùng thanh trượt khung hình bên dưới hoặc tải `.mp4` về máy; trên Google Colab đã có sẵn `ffmpeg` sẽ phát video trực tiếp).*")

            with st.expander("🔍 Kéo soi chi tiết từng khung hình (Frame-by-Frame)", expanded=not st.session_state.get("video_h264", False)):
                f_idx = st.slider("Chọn khung hình:", 1, len(vframes), 1)
                st.image(vframes[f_idx - 1], caption=f"Frame {f_idx}/{len(vframes)}", width="stretch")

            st.download_button(
                "⬇️ Tải video so sánh Side-by-Side (.mp4)",
                data=st.session_state["video_mp4_bytes"],
                file_name="bdd100k_side_by_side_compare.mp4",
                mime="video/mp4",
            )
            fig_vs = px.line(vstats, x="frame", y=[c for c in vstats.columns if c != "frame"],
                             title="Số đối tượng phát hiện qua từng khung hình", markers=True)
            fig_vs.update_layout(height=300, xaxis_title="Frame", yaxis_title="Số object")
            st.plotly_chart(fig_vs, width="stretch")
