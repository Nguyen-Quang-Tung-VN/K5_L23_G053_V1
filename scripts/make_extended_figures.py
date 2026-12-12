"""Render extended diagnostic figures (07..10) from runs/diagnostics/ into reports/figures/.

  07_weak_slice_heatmap.png      2D BDD100K weak-slice matrices (Timeofday x Weather & Condition x Attribute)
  08_confusion_and_tide.png      Confusion Matrix (+Miss) & TIDE Oracle Delta-metric
  09_plasticity_vs_stability.png Plasticity (Test_hard) vs Stability (Test_normal) + Safety/Rare-Class AP
  10_noise_audit_and_rescued.png Manual Top-N Audit breakdown + Rescued FN->TP cases

Usage:  python scripts/make_extended_figures.py [--out reports/figures]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.common import ROOT, Paths, class_names, load_config  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#555555", "#e6e6e6", "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / name)


def _metric_label(metric: str) -> str:
    return "mAP@0.50" if metric == "mAP50" else ("mAP@0.5:0.95" if metric == "mAP" else metric)


def _pick_best_row(ps: pd.DataFrame) -> pd.Series:
    sort_col = "primary_all" if "primary_all" in ps.columns else ("mAP50_all" if "mAP50_all" in ps.columns else "mAP_all")
    non_ctrl = ps[ps["exp"] != "E0_continue"]
    pool = non_ctrl if len(non_ctrl) else ps
    return pool.sort_values(sort_col, ascending=False).iloc[0]


def fig_07_weak_slice_heatmap(diag_dir: Path, cfg: dict, out: Path):
    tw_f = diag_dir / "timeofday_weather_matrix.csv"
    ca_f = diag_dir / "condition_attribute_matrix.csv"
    if not tw_f.exists() or not ca_f.exists():
        return
    tw = pd.read_csv(tw_f)
    ca = pd.read_csv(ca_f)
    primary = str(cfg.get("winner_metric", "mAP50"))
    col_pref = f"{primary}_" if any(c.startswith(f"{primary}_") for c in tw.columns) else "mAP_"
    disp_metric = _metric_label(col_pref.rstrip("_"))

    ps_f = diag_dir / "plasticity_stability_gate.csv"
    best_lbl = None
    if ps_f.exists():
        ps = pd.read_csv(ps_f)
        if len(ps):
            best_r = _pick_best_row(ps)
            cand_lbl = f"R{int(best_r['round'])}_{best_r['exp']}" if int(best_r["round"]) > 0 else "baseline"
            if f"{col_pref}{cand_lbl}" in tw.columns:
                best_lbl = cand_lbl
    m_cols = [c for c in tw.columns if c.startswith(col_pref) and c != f"{col_pref}baseline"]
    best_tw_col = f"{col_pref}{best_lbl}" if best_lbl else (m_cols[-1] if m_cols else f"{col_pref}baseline")
    best_lbl = best_tw_col.replace(col_pref, "")

    tods = ["daytime", "dawn/dusk", "night"]
    weathers = ["clear", "partly cloudy", "overcast", "rainy", "snowy"]
    piv_m = tw.pivot(index="timeofday", columns="weather", values=best_tw_col).reindex(index=tods, columns=weathers)
    piv_b = tw.pivot(index="timeofday", columns="weather", values=f"{col_pref}baseline").reindex(index=tods, columns=weathers)
    piv_n = tw.pivot(index="timeofday", columns="weather", values="n_images").reindex(index=tods, columns=weathers)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    arr1 = piv_m.to_numpy(dtype=float)
    valid1 = arr1[~np.isnan(arr1)]
    vmin1 = max(0.0, float(np.min(valid1)) - 4.0) if valid1.size else 20.0
    vmax1 = min(100.0, float(np.max(valid1)) + 4.0) if valid1.size else 85.0
    low_thr = float(np.median(valid1)) if valid1.size else 50.0
    im1 = ax1.imshow(arr1, cmap="YlOrRd_r", vmin=vmin1, vmax=vmax1, aspect="auto")
    ax1.set_xticks(range(len(weathers)), weathers, rotation=20, ha="right")
    ax1.set_yticks(range(len(tods)), tods)
    ax1.grid(False)
    for i in range(len(tods)):
        for j in range(len(weathers)):
            v = arr1[i, j]
            n = int(piv_n.iloc[i, j]) if not np.isnan(piv_n.iloc[i, j]) else 0
            if np.isnan(v):
                ax1.text(j, i, f"n={n}\n(ít mẫu)", ha="center", va="center", fontsize=8, color="#777")
            else:
                dv = v - piv_b.iloc[i, j] if not np.isnan(piv_b.iloc[i, j]) else 0.0
                delta_str = f"\n({dv:+.1f})" if best_tw_col != f"{col_pref}baseline" else ""
                ax1.text(j, i, f"n={n}\n{v:.1f}%{delta_str}", ha="center", va="center", fontsize=8.5,
                         fontweight="bold" if v < low_thr else "normal", color="#111")
    ax1.set_title(f"Timeofday × Weather — {disp_metric} ({best_lbl}, Δ vs baseline)")
    fig.colorbar(im1, ax=ax1, shrink=0.85, label=f"{disp_metric} (%)")

    conds = ["daytime", "dawn/dusk", "night", "rain_snow"]
    attrs = ["large", "medium", "small", "occluded", "truncated", "crowded"]
    rec_cols = [c for c in ca.columns if c.startswith("recall_") and c != "recall_baseline"]
    best_ca_col = f"recall_{best_lbl}" if f"recall_{best_lbl}" in ca.columns else (rec_cols[-1] if rec_cols else "recall_baseline")
    piv_r = ca.pivot(index="condition", columns="attribute", values=best_ca_col).reindex(index=conds, columns=attrs)
    piv_rb = ca.pivot(index="condition", columns="attribute", values="recall_baseline").reindex(index=conds, columns=attrs)
    piv_w = ca.pivot(index="condition", columns="attribute", values="is_weak_baseline").reindex(index=conds, columns=attrs)

    arr2 = piv_r.to_numpy(dtype=float)
    valid2 = arr2[~np.isnan(arr2)]
    vmin2 = max(0.0, float(np.min(valid2)) - 5.0) if valid2.size else 35.0
    vmax2 = min(100.0, float(np.max(valid2)) + 3.0) if valid2.size else 95.0
    im2 = ax2.imshow(arr2, cmap="YlGnBu", vmin=vmin2, vmax=vmax2, aspect="auto")
    ax2.set_xticks(range(len(attrs)), attrs, rotation=20, ha="right")
    ax2.set_yticks(range(len(conds)), conds)
    ax2.grid(False)
    for i in range(len(conds)):
        for j in range(len(attrs)):
            v = arr2[i, j]
            if np.isnan(v):
                continue
            dv = v - piv_rb.iloc[i, j]
            mark = "▼ " if bool(piv_w.iloc[i, j]) else ""
            txt_c = "#ffffff" if v > (vmin2 + 0.62 * (vmax2 - vmin2)) else "#111111"
            ax2.text(j, i, f"{mark}{v:.1f}%\n({dv:+.1f})", ha="center", va="center", fontsize=8.3,
                     fontweight="bold" if mark else "normal", color=txt_c)
    ax2.set_title(f"Điều kiện × Thuộc tính — Recall@0.30 ({best_lbl}, ▼ = weak slice)")
    fig.colorbar(im2, ax=ax2, shrink=0.85, label="Recall (%)")

    fig.suptitle("Ma trận điểm yếu thực tế trên BDD100K D_test", x=0.01, ha="left", fontweight="bold")
    save(fig, out, "07_weak_slice_heatmap.png")


def fig_08_confusion_and_tide(diag_dir: Path, cfg: dict, out: Path):
    tide_f = diag_dir / "tide_oracle_baseline.csv"
    cm_files = sorted(diag_dir.glob("confusion_matrix_*.csv"))
    if not tide_f.exists() or not cm_files:
        return
    ps_f = diag_dir / "plasticity_stability_gate.csv"
    cm_f = None
    if ps_f.exists():
        ps = pd.read_csv(ps_f)
        if len(ps):
            br = _pick_best_row(ps)
            cand = diag_dir / f"confusion_matrix_R{int(br['round'])}_{br['exp']}.csv"
            if cand.exists():
                cm_f = cand
    if cm_f is None:
        non_base = [f for f in cm_files if "baseline" not in f.name]
        cm_f = non_base[-1] if non_base else cm_files[0]
    cm_lbl = cm_f.stem.replace("confusion_matrix_", "")
    cm = pd.read_csv(cm_f, index_col=0)
    keep_cls = [c for c in cm.index if c != "train"]
    mat = cm.loc[keep_cls, keep_cls + ["Miss"]]

    tide = pd.read_csv(tide_f).iloc[::-1]
    primary = str(tide["primary_metric"].iloc[0]) if "primary_metric" in tide.columns and len(tide) else str(cfg.get("winner_metric", "mAP50"))
    dcol = "delta_primary_pts" if "delta_primary_pts" in tide.columns else "delta_mAP_pts"
    disp_metric = _metric_label(primary)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.3, 0.95]})
    im = ax1.imshow(mat.to_numpy(float), cmap="Blues", vmin=0, vmax=95, aspect="auto")
    ax1.set_xticks(range(len(mat.columns)), mat.columns, rotation=30, ha="right", fontsize=9)
    ax1.set_yticks(range(len(mat.index)), mat.index, fontsize=9.5)
    ax1.grid(False)
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            v = mat.iloc[i, j]
            if v >= 0.5:
                txt_c = "#ffffff" if v > 52 else "#111111"
                ax1.text(j, i, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center",
                         fontsize=8.5, fontweight="bold" if (i == j or j == len(mat.columns) - 1) else "normal",
                         color=txt_c)
    ax1.axvline(len(keep_cls) - 0.5, color="#f47230", lw=1.8, ls="--")
    ax1.set_title(f"Confusion Matrix (% theo hàng + cột Miss) — {cm_lbl}")
    ax1.set_xlabel("Dự đoán (Predicted / Miss)")
    ax1.set_ylabel("Nhãn thật (Ground Truth)")
    fig.colorbar(im, ax=ax1, shrink=0.82, label="% GT theo hàng")

    colors = ["#f47230" if i == len(tide) - 1 else "#8fa3b0" for i in range(len(tide))]
    bars = ax2.barh(tide["error_type"], tide[dcol], color=colors, height=0.58)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel(f"Δ {disp_metric} (điểm %) nếu sửa hoàn toàn lỗi")
    ax2.set_title(f"TIDE Oracle Δ {disp_metric} theo loại lỗi — Baseline")
    max_val = max(float(tide[dcol].max()), 1.0)
    for b, v, cnt in zip(bars, tide[dcol], tide["count"]):
        v_disp = 0.0 if abs(v) < 0.005 else v
        ax2.text(max(v_disp, 0) + 0.03 * max_val, b.get_y() + b.get_height() / 2, f"+{v_disp:.2f} pts ({int(cnt):,})",
                 va="center", fontsize=8.5, color=TEXT)
    ax2.set_xlim(0, max_val * 1.42)

    fig.suptitle("Chẩn đoán lỗi chuyên sâu trên BDD100K", x=0.01, ha="left", fontweight="bold")
    save(fig, out, "08_confusion_and_tide.png")


def fig_09_plasticity_vs_stability(diag_dir: Path, cfg: dict, out: Path):
    ps_f = diag_dir / "plasticity_stability_gate.csv"
    vru_f = diag_dir / "vru_metrics.csv"
    if not ps_f.exists():
        return
    ps = pd.read_csv(ps_f)
    pts = ps[ps["round"] > 0].copy()
    if pts.empty or pts["delta_test_normal"].isna().all():
        return
    primary = str(pts["primary_metric"].iloc[0]) if "primary_metric" in pts.columns else str(cfg.get("winner_metric", "mAP50"))
    disp_metric = _metric_label(primary)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    xmin = min(-0.5, float(pts["delta_test_normal"].min()) - 0.25)
    xmax = max(1.2, float(pts["delta_test_normal"].max()) + 0.35)
    ymin = min(-0.5, float(pts["delta_test_hard"].min()) - 0.25)
    ymax = max(1.4, float(pts["delta_test_hard"].max()) + 0.35)
    ax1.axvspan(0, xmax, ymin=(0 - ymin) / max(ymax - ymin, 1e-6), ymax=1.0, color="#e8f8f5", alpha=0.65, zorder=0)
    ax1.axhline(0, color="#666", lw=1.0, ls="--")
    ax1.axvline(0, color="#666", lw=1.0, ls="--")

    for idx_r, (_, r) in enumerate(pts.iterrows()):
        c = "#00b894" if r["round"] >= 3 else ("#f47230" if r["round"] == 2 else ("#257de0" if r["release_gate"] == "PASS" else "#ec4647"))
        mk = "*" if r["round"] >= 2 else ("o" if r["release_gate"] == "PASS" else "X")
        ms = 200 if r["round"] >= 2 else 95
        ax1.scatter(r["delta_test_normal"], r["delta_test_hard"], c=c, marker=mk, s=ms, zorder=4, edgecolors="#191919", lw=0.7)
        dy = 10 if (idx_r % 2 == 0) else -18
        ax1.annotate(f"{r['label']}\n({r['delta_test_normal']:+.2f}, {r['delta_test_hard']:+.2f})",
                     (r["delta_test_normal"], r["delta_test_hard"]),
                     textcoords="offset points", xytext=(8, dy), fontsize=8.0, color=TEXT,
                     arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6, shrinkA=0, shrinkB=4))
    ax1.text(xmax - 0.04, ymin + 0.06 * (ymax - ymin), "VÙNG WIN-WIN\n(Cứu cảnh khó +\nKhông quên cảnh thường)",
             ha="right", va="bottom", fontsize=8.4, fontweight="bold", color="#00796b",
             bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec="#00b894", alpha=0.85))
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xlabel(f"Stability: Δ {disp_metric} trên Test_normal (điểm % vs Baseline)")
    ax1.set_ylabel(f"Plasticity: Δ {disp_metric} trên Test_hard (điểm % vs Baseline)")
    ax1.set_title("Trade-off Plasticity vs. Stability (Release Gate)")

    # Right: Safety (Pedestrian VRU) & Rare-Class (Bus/Truck) AP progression
    if vru_f.exists():
        vru = pd.read_csv(vru_f)
        ap_pref = "ap50_" if primary == "mAP50" and any(c.startswith("ap50_") for c in vru.columns) else "ap_"
        ap_lbl = "AP@0.50 (%)" if ap_pref == "ap50_" else "AP@0.5:0.95 (%)"
        show = vru[(vru["exp"] == "baseline")
                   | ((vru["round"] == 1) & vru["exp"].isin(["E1_random", "E2_hard100", "E3_mix70", "E4_mix50", "E5_uncertainty"]))
                   | (vru["round"] >= 2)].copy()
        show["lbl"] = np.where(show["round"] == 0, "Baseline", "R" + show["round"].astype(str) + " " + show["exp"])
        target_cls = [c for c in ["pedestrian", "bus", "truck", "traffic sign"] if c in class_names(cfg)]
        if not target_cls:
            target_cls = class_names(cfg)
        cols = [f"{ap_pref}{c.replace(' ', '_')}" for c in target_cls if f"{ap_pref}{c.replace(' ', '_')}" in show.columns]
        labels_x = [c.replace(ap_pref, "").replace("_", " ").title() for c in cols]
        x = np.arange(len(labels_x))
        w = 0.78 / max(len(show), 1)
        for i, (_, r) in enumerate(show.iterrows()):
            vals = [r[c] for c in cols]
            ax2.bar(x + (i - (len(show) - 1) / 2) * w, vals, width=w - 0.012, color=SERIES[i % len(SERIES)], label=r["lbl"])
        ax2.set_xticks(x, labels_x)
        ax2.grid(axis="x", visible=False)
        ax2.set_ylabel(ap_lbl)
        ax2.set_title("An toàn VRU (Pedestrian) & Class hiếm (Bus / Truck)")
        ax2.legend(fontsize=7.8, loc="lower right", ncol=2)

    fig.suptitle(f"Đánh giá Plasticity vs. Stability & An toàn ADAS ({disp_metric}, Test_hard / Test_normal độc lập)",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, out, "09_plasticity_vs_stability.png")


def fig_10_noise_audit_and_rescued(diag_dir: Path, out: Path):
    audit_f = diag_dir / "label_noise_audit.json"
    resc_f = diag_dir / "rescued_summary.json"
    if not audit_f.exists() and not resc_f.exists():
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 6.2), gridspec_kw={"height_ratios": [0.95, 1.15]})

    if audit_f.exists():
        audit = json.loads(audit_f.read_text(encoding="utf-8"))
        buckets = audit.get("buckets", [])
        if buckets and audit.get("total_reviewed", 0) > 0:
            bcolors = ["#00897b", "#5c6bc0", "#f47230", "#9e9e9e"]
            left = 0.0
            for b, col in zip(buckets, bcolors):
                pct = float(b["pct"])
                ax1.barh([0], [pct], left=left, color=col, height=0.45, edgecolor="#ffffff", lw=1.5,
                         label=f"{b['label']} ({b['count']} ảnh)")
                if pct >= 5:
                    ax1.text(left + pct / 2, 0, f"{pct:.1f}%\n({b['count']} ảnh)" if pct >= 8 else f"{pct:.0f}%\n({b['count']})",
                             ha="center", va="center", color="#ffffff", fontweight="bold", fontsize=9.0)
                left += pct
            noise_pct = audit.get("label_issue_pct", 0.0)
            ax1.axvline(noise_pct, color="#191919", lw=1.5, ls="--")
            ax1.text(noise_pct / 2, 0.34, f"◀━━ {noise_pct:.1f}% VẤN ĐỀ Ở DỮ LIỆU (NHIỄU NHÃN BDD100K) ━━▶",
                     ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#00695c")
            ax1.text(noise_pct + (100 - noise_pct) / 2, 0.34, f"◀━ {100-noise_pct:.1f}% LỖI THẬT CỦA MODEL ━▶",
                     ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#555555")
            ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=8.8)
        else:
            ax1.text(50, 0, "Chưa chấm thủ công review_sheet.csv (điền cột label_issue = y/n rồi chạy lại diagnostics)",
                     ha="center", va="center", fontsize=10, color=TEXT2)
        ax1.set_xlim(0, 100)
        ax1.set_ylim(-0.62, 0.55)
        ax1.axis("off")
        _n_rev = int(audit.get("total_reviewed", 0) or 200)
        ax1.set_title(f"Audit thủ công Top-{_n_rev} ảnh khó nhất Vòng 1", pad=6)

    if resc_f.exists():
        resc = json.loads(resc_f.read_text(encoding="utf-8"))
        labels = list(resc.keys())
        if labels:
            x = np.arange(len(labels))
            w = 0.28
            fn_tp = [resc[k]["rescued_fn_to_tp"] for k in labels]
            fp_elim = [max(-resc[k]["fp_delta"], 0) for k in labels]
            net_vru = [resc[k]["net_rescued_vru"] for k in labels]

            b1 = ax2.bar(x - w / 2, fn_tp, width=w, color="#00b894", label="Cứu được vật bị bỏ sót (FN → TP)")
            b2 = ax2.bar(x + w / 2, fp_elim, width=w, color="#257de0", label="Giảm báo nhầm False Positive (ΔFP giảm)")
            y_top = max(max(fn_tp, default=1), max(fp_elim, default=1), 100)
            for b in b1:
                h = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, h + 0.025 * y_top, f"+{int(h):,}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#00796b")
            for b in b2:
                h = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, h + 0.025 * y_top, f"-{int(h):,} FP", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1d4ed8")
            for i, nv in enumerate(net_vru):
                badge_c = "#065f46" if nv >= 0 else "#991b1b"
                badge_bg = "#d1fae5" if nv >= 0 else "#fee2e2"
                ax2.text(x[i], max(fn_tp[i], fp_elim[i]) + 0.16 * y_top, f"Net VRU: {nv:+d}", ha="center", va="bottom",
                         fontsize=8.5, fontweight="bold", color=badge_c,
                         bbox=dict(boxstyle="round,pad=0.25", fc=badge_bg, ec=badge_c, lw=0.8))
            ax2.set_xticks(x, labels)
            ax2.set_ylim(0, y_top * 1.38)
            ax2.grid(axis="x", visible=False)
            ax2.set_ylabel("Số đối tượng trên D_test (conf ≥ 0.30)")
            ax2.set_title("Phân tích cấp đối tượng so với Baseline: Cứu FN → TP, Giảm FP & Ròng VRU")
            ax2.legend(loc="upper left", ncol=2)

    save(fig, out, "10_noise_audit_and_rescued.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--out", default=str(ROOT / "reports" / "figures"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    paths = Paths(cfg)
    diag_dir = paths.runs / "diagnostics"
    if not (diag_dir / "plasticity_stability_gate.csv").exists() and (Path("/content/work/runs/diagnostics/plasticity_stability_gate.csv")).exists():
        diag_dir = Path("/content/work/runs/diagnostics")
    out = Path(a.out)
    fig_07_weak_slice_heatmap(diag_dir, cfg, out)
    fig_08_confusion_and_tide(diag_dir, cfg, out)
    fig_09_plasticity_vs_stability(diag_dir, cfg, out)
    fig_10_noise_audit_and_rescued(diag_dir, out)


if __name__ == "__main__":
    main()
