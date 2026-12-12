"""Make report/slide figures from runs/ into reports/figures/.

  01_edge_case_impact.png     which edge cases cost the baseline the most
  02_map_by_experiment.png    mAP of every experiment on all / test_hard / night / has_rare
  03_class_ap_delta.png       per-class AP change vs baseline (diverging heatmap)
  04_selection_composition.png  what the hard set contains vs the pool
  05_rounds.png               mAP across rounds (baseline -> round winners)
  06_bootstrap_ci.png         Δ mAP vs references with 95% paired-bootstrap CI (needs pipeline.significance)

Usage:  python scripts/make_figures.py [--round 1]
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.common import ROOT, Paths, class_names, collect_results, find_run_file, find_winner_file, load_config  # noqa: E402

# Validated categorical order (fixed, never cycled) + diverging pair with gray midpoint.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
NOTE_ONLY_CLASSES: list[str] = []
DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])  # worse <- 0 -> better

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def save(fig, out: Path, name: str, rect=None):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(out / name, dpi=180)
    plt.close(fig)
    print("saved", out / name)


def fig_impact(paths: Paths, cfg, out: Path, top: int = 12):
    f = paths.runs / "baseline" / "eval" / "edge_case_impact.csv"
    if not f.exists():
        return
    metric = cfg.get("winner_metric", "mAP50")
    d = pd.read_csv(f)
    d = d[(d["impact"] > 0) & (~d["edge_case"].isin(["test_hard", "test_normal"]))]
    dropped = d[(d["type"] == "class") & d["edge_case"].isin(NOTE_ONLY_CLASSES)]
    d = d.drop(dropped.index)
    # two units -> two panels, never one shared axis
    panels = [(f"{metric} bị mất (lát cắt ảnh + class)", d[d["type"].isin(["image_slice", "class"])]),
              ("recall bị mất (lát cắt box)", d[d["type"].str.startswith("box_")])]
    panels = [(t, p.head(top // 2 + 2).iloc[::-1]) for t, p in panels if len(p)]
    rows = max(len(p) for _, p in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 0.42 * rows + 1.4), squeeze=False)
    for ax, (title, p) in zip(axes[0], panels):
        label = np.where(p["type"] == "class", "class: " + p["edge_case"], p["edge_case"])
        ax.barh(label, p["impact"], color=SERIES[0], height=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("impact")
        ax.set_title(title, fontsize=11)
    fig.suptitle("Edge case ảnh hưởng điểm nhiều nhất — baseline", x=0.01, ha="left", fontweight="bold")
    if len(dropped):
        note = ", ".join(f"{r.edge_case} (AP = {r.value:.2f})" for r in dropped.itertuples())
        fig.text(0.01, 0.005, f"Không hiển thị class quá hiếm, chỉ ghi chú: {note}", ha="left", va="bottom",
                 fontsize=8, color=TEXT2)
    save(fig, out, "01_edge_case_impact.png", rect=(0, 0.04, 1, 1) if len(dropped) else None)


def fig_map(df: pd.DataFrame, cfg, out: Path, rnd: int):
    metric = cfg.get("winner_metric", "mAP50")
    if metric not in df.columns:
        metric = "mAP"
    ylabel = "mAP@0.50" if metric == "mAP50" else ("mAP@0.5:0.95" if metric == "mAP" else metric)
    slices = [s for s in ["all", "test_hard", "test_normal", "night", "has_rare"] if s in df["slice"].unique()]
    d = df[df["round"].isin([0, rnd]) & df["slice"].isin(slices)]
    if d.empty:
        return
    exps = list(dict.fromkeys(d.sort_values(["round", "exp"])["exp"]))
    piv = d.pivot_table(index="exp", columns="slice", values=metric).reindex(index=exps, columns=slices)
    x = np.arange(len(exps))
    w = 0.8 / len(slices)
    fig, ax = plt.subplots(figsize=(max(1.6 * len(exps) + 3, 7.5), 4.6))   # wide enough for the legend
    for i, s in enumerate(slices):
        ax.bar(x + (i - (len(slices) - 1) / 2) * w, piv[s], width=w - 0.02, color=SERIES[i], label=s)
    base = piv.loc["baseline", "all"] if "baseline" in piv.index else None
    if base is not None:
        ax.axhline(base, color=TEXT2, lw=1, ls="--", label=f"baseline (all) = {base:.3f}")
    ax.set_xticks(x, exps)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{metric} theo thí nghiệm — vòng {rnd}")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12))
    save(fig, out, "02_map_by_experiment.png")


def fig_class_delta(df: pd.DataFrame, cfg, out: Path, rnd: int, sl: str = "all"):
    metric = cfg.get("winner_metric", "mAP50")
    prefix = "ap50_" if metric == "mAP50" and any(c.startswith("ap50_") for c in df.columns) else "ap_"
    cols = [f"{prefix}{n.replace(' ', '_')}" for n in class_names(cfg)]
    d = df[(df["slice"] == sl) & df["round"].isin([0, rnd])].set_index("exp")
    if "baseline" not in d.index or len(d) < 2:
        return
    delta = (d[cols].drop(index="baseline") - d.loc["baseline", cols]) * 100
    lim = max(float(np.nanmax(np.abs(delta.to_numpy()))), 0.1)
    fig, ax = plt.subplots(figsize=(len(cols) * 0.9 + 2, 0.55 * len(delta) + 1.6))
    im = ax.imshow(delta.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(len(cols)), class_names(cfg), rotation=30, ha="right")
    ax.set_yticks(range(len(delta)), delta.index)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(delta.to_numpy()):
        if not np.isnan(v):
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8, color=TEXT)
    ap_lbl = "AP@0.50" if prefix == "ap50_" else "AP"
    fig.colorbar(im, ax=ax, label=f"Δ {ap_lbl} so với baseline (điểm %)")
    ax.set_title(f"Thay đổi {ap_lbl} từng class — vòng {rnd}, slice={sl}")
    save(fig, out, "03_class_ap_delta.png")


def fig_selection(paths: Paths, out: Path, rnd: int):
    files = sorted(paths.round_dir(rnd).glob("*/selection_summary.csv"))
    if not files:
        return
    d = pd.concat([pd.read_csv(f) for f in files])
    metrics = ["timeofday=night", "weather=rainy", "weather=snowy", "has_rare"]
    d = d[d["metric"].isin(metrics)].drop_duplicates(["set", "metric"])
    piv = d.pivot_table(index="metric", columns="set", values="value").reindex(metrics)
    sets = ["pool"] + [c for c in piv.columns if c != "pool"]
    piv = piv[sets]
    x = np.arange(len(metrics))
    w = 0.8 / len(sets)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, s in enumerate(sets):
        ax.bar(x + (i - (len(sets) - 1) / 2) * w, piv[s] * 100, width=w - 0.02, color=SERIES[i], label=s)
    ax.set_xticks(x, ["ban đêm", "mưa", "tuyết", "có class hiếm"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("% ảnh trong tập")
    ax.set_title(f"Tập được chọn chứa gì so với pool — vòng {rnd}")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=min(len(sets), 4))
    save(fig, out, "04_selection_composition.png")


def fig_rounds(df: pd.DataFrame, cfg, paths: Paths, out: Path):
    metric = cfg.get("winner_metric", "mAP50")
    if metric not in df.columns:
        metric = "mAP"
    ylabel = "mAP@0.50" if metric == "mAP50" else ("mAP@0.5:0.95" if metric == "mAP" else metric)
    pts = [("baseline", 0, "baseline")]
    r = 1
    while True:
        wf = find_winner_file(paths, r)
        if wf is None:
            break
        w = json.loads(wf.read_text(encoding="utf-8"))
        pts.append((f"vòng {r}\n{w['exp']}", r, w["exp"]))
        r += 1
    if len(pts) < 2:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    round_slices = [s for s in ["all", "test_hard", "test_normal"] if s in df["slice"].unique()]
    for i, s in enumerate(round_slices):
        ys = [df[(df["round"] == rr) & (df["exp"] == e) & (df["slice"] == s)][metric].mean() for _, rr, e in pts]
        ax.plot(range(len(pts)), ys, color=SERIES[i], lw=2, marker="o", ms=8, label=s)
        ax.annotate(f"{ys[-1]:.3f}", (len(pts) - 1, ys[-1]), textcoords="offset points", xytext=(8, 0),
                    va="center", color=TEXT)
    ax.set_xticks(range(len(pts)), [p[0] for p in pts])
    ax.set_ylabel(ylabel)
    ax.set_title(f"Tiến bộ {metric} qua các vòng")
    ax.legend(loc="upper left")
    save(fig, out, "05_rounds.png")


def fig_bootstrap(paths: Paths, cfg, out: Path, rnd: int):
    f = find_run_file(paths, f"round_{rnd}", "significance", "bootstrap_ci.csv")
    if not f.exists():
        return
    d = pd.read_csv(f)
    metric = str(d["metric"].iloc[0]) if "metric" in d.columns and len(d) else cfg.get("winner_metric", "mAP50")
    slices = [s for s in ["all", "test_hard", "test_normal"] if s in set(d["slice"])]
    refs = list(dict.fromkeys(d["reference"]))
    if not slices:
        return
    fig, axes = plt.subplots(1, len(slices), figsize=(6 * len(slices), 0.5 * d["exp"].nunique() * len(refs) + 1.6),
                             squeeze=False, sharey=True)
    for ax, s in zip(axes[0], slices):
        sub = d[d["slice"] == s]
        exps = list(dict.fromkeys(sub["exp"]))
        h = 0.8 / len(refs)
        for j, r in enumerate(refs):
            rr = sub[sub["reference"] == r].set_index("exp").reindex(exps)
            y = np.arange(len(exps)) + (j - (len(refs) - 1) / 2) * h
            ax.errorbar(rr["delta"] * 100, y, xerr=[((rr["delta"] - rr["ci_low"]) * 100).clip(lower=0), ((rr["ci_high"] - rr["delta"]) * 100).clip(lower=0)],
                        fmt="o", color=SERIES[j], ms=6, capsize=3, lw=1.5, label=f"so với {r}")
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_yticks(range(len(exps)), exps)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"Δ {metric} (điểm %) — khoảng tin cậy 95%")
        ax.set_title(f"slice = {s}", fontsize=11)
    axes[0][0].legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=len(refs))
    fig.suptitle(f"Chênh lệch có thật không? (paired bootstrap) — vòng {rnd}", x=0.01, ha="left", fontweight="bold")
    save(fig, out, "06_bootstrap_ci.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "reports" / "figures"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    paths = Paths(cfg)
    out = Path(a.out)
    df = collect_results(paths)
    fig_impact(paths, cfg, out)
    fig_selection(paths, out, a.round)
    fig_bootstrap(paths, cfg, out, a.round)
    if not df.empty:
        fig_map(df, cfg, out, a.round)
        fig_class_delta(df, cfg, out, a.round)
        fig_rounds(df, cfg, paths, out)


if __name__ == "__main__":
    main()
