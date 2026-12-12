"""End-to-end smoke test on synthetic data with a FAKE model (no GPU, no download, ~1 min).

Covers: prepare_data -> verify_data -> mine -> build_mix -> review -> evaluate (baseline + E0..E5) -> winner -> significance
-> figures.
The fake model misses more objects at night and on rare classes, so the miner should pick more
night / rare images than the pool average — the test asserts that.

Usage:  python tests/smoke_test.py [--keep DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def fake_preds(images: pd.DataFrame, boxes: pd.DataFrame, cfg, quality: float, seed: int) -> pd.DataFrame:
    """Simulated detector: miss rate grows at night / for rare & small objects; adds jitter and false positives."""
    rng = np.random.default_rng(seed)
    names = cfg["classes"]
    rare = {names.index(c) for c in cfg["rare_classes"]}
    night = set(images.loc[images["timeofday"] == "night", "name"])
    b = boxes[boxes["name"].isin(set(images["name"]))].reset_index(drop=True)
    p_miss = 0.15 + 0.35 * b["name"].isin(night) + 0.30 * b["cls"].isin(rare) + 0.15 * (b["area"] < 1024)
    p_miss = np.clip(p_miss * (1 - quality), 0, 0.95)
    keep = rng.random(len(b)) > p_miss
    k = b[keep].copy()
    jit = rng.normal(0, 0.06 * (1 - quality / 2), (len(k), 4)) * np.c_[k.x2 - k.x1, k.y2 - k.y1, k.x2 - k.x1, k.y2 - k.y1]
    k[["x1", "y1", "x2", "y2"]] = k[["x1", "y1", "x2", "y2"]].to_numpy() + jit
    k["conf"] = rng.uniform(0.35, 0.99, len(k))
    swap = rng.random(len(k)) < 0.05
    k.loc[swap, "cls"] = rng.integers(0, len(names), swap.sum())
    n_fp = int(len(images) * 2 * (1 - quality))
    fp = pd.DataFrame({"name": rng.choice(images["name"], n_fp), "cls": rng.integers(0, len(names), n_fp),
                       "conf": rng.uniform(0.05, 0.8, n_fp)})
    x, y = rng.uniform(0, 1100, n_fp), rng.uniform(0, 600, n_fp)
    fp["x1"], fp["y1"], fp["x2"], fp["y2"] = x, y, x + rng.uniform(10, 150, n_fp), y + rng.uniform(10, 100, n_fp)
    return pd.concat([k[["name", "cls", "conf", "x1", "y1", "x2", "y2"]], fp], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", help="write everything to this dir and keep it")
    a = ap.parse_args()
    doc = ROOT / "docs" / "03b_chon_du_lieu_va_ly_do.md"          # real report may exist; must stay untouched
    read_doc = lambda: doc.read_bytes() if doc.exists() else None  # noqa: E731
    doc_before = read_doc()
    tmp = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="hem_smoke_"))
    os.environ.update({"BDD_ROOT": str(tmp / "bdd100k"), "WORK_DIR": str(tmp / "work"), "RUNS_DIR": str(tmp / "runs")})
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_synthetic_bdd.py"), str(tmp / "bdd100k")], check=True)

    from pipeline import build_mix, evaluate, mine, prepare_data, review
    from pipeline.common import Paths, load_config, load_split
    import run_round

    cfg = load_config()
    cfg["split"].update({"n_base": 120, "n_pool": 200, "n_dev": 30, "n_test": None, "link_mode": "copy"})
    cfg["experiments"] = {"E0_continue": {"source": "none", "n_new": 0, "n_easy": 40, "control": True},
                          "E1_random": {"source": "random", "n_new": 40, "n_easy": 0},
                          "E2_hard100": {"source": "hard", "n_new": 40, "n_easy": 0},
                          "E3_mix70": {"source": "hard", "n_new": 28, "n_easy": 12},
                          "E4_mix50": {"source": "hard", "n_new": 20, "n_easy": 20},
                          "E5_uncertainty": {"source": "uncertainty", "n_new": 28, "n_easy": 12}}
    cfg["mining"]["review_top_n"] = 8
    paths = Paths(cfg)

    # a labelled frame with no image file: dropped before sampling (split unchanged), counted in the report
    det_train = tmp / "bdd100k" / "labels" / "det_20" / "det_train.json"
    frames = json.loads(det_train.read_text())
    frames.append({"name": "ghost_00000.jpg", "attributes": {"timeofday": "daytime", "weather": "clear"},
                   "labels": [{"category": "car", "box2d": {"x1": 10, "y1": 10, "x2": 200, "y2": 150}}]})
    det_train.write_text(json.dumps(frames))
    # find_images: bdd100k_images_100k.zip unpacks to 100k/{train,val} WITHOUT an images/ parent
    import copy
    flat = tmp / "flat_layout"
    for sp in ("train", "val"):
        (flat / "100k" / sp).mkdir(parents=True, exist_ok=True)
        shutil.copy(next((tmp / "bdd100k" / "images" / "100k" / sp).glob("*.jpg")), flat / "100k" / sp)
        (flat / "labels" / "100k" / sp).mkdir(parents=True, exist_ok=True)       # decoy: no .jpg -> never picked
        (flat / "labels" / "100k" / sp / "x.json").write_text("{}")
    fcfg = copy.deepcopy(cfg)
    fcfg["paths"]["bdd_root"] = str(flat)
    for sp in ("train", "val"):
        got = prepare_data.find_images(Paths(fcfg), sp)
        assert got == flat / "100k" / sp, f"find_images({sp}) -> {got}"
    shutil.rmtree(flat)

    prepare_data.run(cfg, overwrite=True)
    from pipeline import verify_data
    assert verify_data.run(cfg, sample=50, grid=8), "verify_data failed on clean synthetic data"
    assert (paths.meta / "sample_boxes_check.jpg").exists(), "sample_boxes_check.jpg not rendered"
    # CLI exit code: 0 when clean, 1 after corrupting one label line (restored afterwards)
    cli = [sys.executable, "-m", "pipeline.verify_data", "--sample", "10", "--grid", "4"]
    assert subprocess.run(cli, cwd=ROOT, capture_output=True).returncode == 0, "verify_data CLI should pass"
    lbl = sorted((paths.yolo / "labels" / "dev").glob("*.txt"))[0]
    orig = lbl.read_text()
    lbl.write_text(orig + "12 0.5 0.5 1.5 0.1" + chr(10))
    assert subprocess.run(cli, cwd=ROOT, capture_output=True).returncode == 1, "verify_data CLI should fail"
    lbl.write_text(orig)
    pool_img, pool_box = load_split(paths, "pool")
    scores = mine.run(cfg, 1, preds=fake_preds(pool_img, pool_box, cfg, 0.0, 1))
    for e in cfg["experiments"]:
        build_mix.build(cfg, 1, e, scores)
    review.render(cfg, 1)

    test_img, test_box = load_split(paths, "test")
    test_preds = {"baseline": fake_preds(test_img, test_box, cfg, 0.0, 2)}
    evaluate.run(cfg, "fake_baseline.pt", 0, "baseline", preds=test_preds["baseline"])
    # E0 gets the best fake quality on purpose: a control must never be picked as winner
    quality = {"E0_continue": .55, "E1_random": .15, "E2_hard100": .25, "E3_mix70": .45, "E4_mix50": .30,
               "E5_uncertainty": .20}
    seeds = {"E1_random": 10, "E2_hard100": 11, "E3_mix70": 12, "E4_mix50": 13, "E0_continue": 14,
             "E5_uncertainty": 15}
    for e, q in quality.items():
        test_preds[e] = fake_preds(test_img, test_box, cfg, q, seeds[e])
        evaluate.run(cfg, f"fake_{e}.pt", 1, e, preds=test_preds[e])
    w = run_round.pick_winner(cfg, paths, 1)
    from pipeline import significance
    sig_disk = significance.run(cfg, 1, n_boot=5, slices=["all"])  # real usage: discovers preds_test.csv.gz
    assert set(sig_disk["exp"]) == set(cfg["experiments"]), sig_disk["exp"].unique()
    sig = significance.run(cfg, 1, n_boot=30, slices=["all", "test_hard"], preds=test_preds)

    # ---- assertions
    top = scores.head(40)
    assert top["timeofday"].eq("night").mean() > scores["timeofday"].eq("night").mean(), "miner should favour night"
    assert top["has_rare"].mean() >= scores["has_rare"].mean(), "miner should favour rare classes"
    res = pd.read_csv(paths.results_csv)
    assert set(res["exp"]) == {"baseline", *cfg["experiments"]}
    assert {"all", "test_hard", "night"} <= set(res["slice"])
    assert w["exp"] == "E3_mix70" and w["metric"] == "mAP50", w
    # E0: replay only, no pool image ; E5: picked without GT, scores present
    assert (paths.round_dir(1) / "E0_continue" / "new_images.txt").read_text().split() == []
    assert len((paths.round_dir(1) / "E0_continue" / "train.txt").read_text().split()) == 40
    assert scores["unc_score"].gt(0).any() and len((paths.round_dir(1) / "E5_uncertainty" / "new_images.txt")
                                                   .read_text().split()) == 28
    # class_weight_cap: rare -> no class heavier than the heaviest rare class (bus, truck)
    summ = json.loads((paths.round_dir(1) / "mining" / "mining_summary.json").read_text(encoding="utf-8"))
    cw = summ["class_weights"]
    assert summ["class_weight_cap"] == "rare" and max(cw.values()) <= max(cw[c] for c in cfg["rare_classes"]) + 1e-4, cw
    from pipeline.common import mining_class_weights
    bdd_base = pd.DataFrame({"cls": np.repeat(np.arange(5), [12739, 99839, 3898, 1701, 34449])})
    w_bdd = mining_class_weights(bdd_base, cfg)
    assert w_bdd.max() <= max(w_bdd[2], w_bdd[3]) + 1e-12 and abs(w_bdd.mean() - 1) < 1e-9, w_bdd
    # ADAS ROI min_box_size=16 applied identically to train and val
    for bdf in (pool_box, test_box):
        assert ((bdf["x2"] - bdf["x1"]) >= 16).all() and ((bdf["y2"] - bdf["y1"]) >= 16).all(), "min_box_size=16 violated"
    # bootstrap: point estimate must reproduce pycocotools mAP50 (primary) & mAP (secondary)
    assert (sig["metric"] == "mAP50").all(), sig["metric"].unique()
    chk = sig[["slice", "exp", "mAP50", "mAP"]].drop_duplicates().merge(
        res[res["round"] == 1], on=["slice", "exp"], suffixes=("", "_eval"))
    assert len(chk) and (chk["mAP50"] - chk["mAP50_eval"]).abs().max() < 1e-6, chk[["exp", "mAP50", "mAP50_eval"]]
    assert (chk["mAP"] - chk["mAP_eval"]).abs().max() < 1e-6, chk[["exp", "mAP", "mAP_eval"]]
    assert {"E1_random", "baseline", "E0_continue"} <= set(sig["reference"])
    assert (sig["ci_low"] <= sig["ci_high"]).all() and sig["significant"].dtype == bool
    for f in ["mining/hard_scores.csv", "mining/review/review_sheet.csv", "E3_mix70/train.txt",
              "E3_mix70/data.yaml", "E3_mix70/selection_summary.csv"]:
        assert (paths.round_dir(1) / f).exists(), f
    assert (paths.runs / "baseline" / "eval" / "edge_case_impact.csv").exists()
    report = (paths.meta / "data_selection_report.md").read_text(encoding="utf-8")
    for section in ["## 1. Nguồn dữ liệu và tiền xử lý", "## 2. Giao thức chia 4 bộ",
                    "## 3. Lý do chọn số lượng và định nghĩa lát cắt", "## 4. Kiểm chứng phân phối",
                    "Detection 2020", "5 class mục tiêu", "min_box_size` = 16 px",
                    "`other vehicle`", "Tổng trùng = **0**", "D_test_hard", "Số box theo class"]:
        assert section in report, f"report missing: {section}"
    assert "| Không có file ảnh trên đĩa → bỏ | 1 | 0 |" in report, "missing-image count wrong"
    assert read_doc() == doc_before, "smoke test must not write into docs/03b_chon_du_lieu_va_ly_do.md"
    n_train = len((paths.round_dir(1) / "E3_mix70" / "train.txt").read_text().split())
    assert n_train == 40 and all(Path(p).exists() for p in (paths.round_dir(1) / "E3_mix70" / "train.txt").read_text().split())

    fig_dir = tmp / "figures"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py"), "--out", str(fig_dir)], check=True)
    figs = sorted(p.name for p in fig_dir.glob("*.png"))
    assert len(figs) == 6, figs

    # Round 2 multi-trajectory setup (scen1_* + scen2_*): per-exp init, exclude_exp, mining_tag
    from pipeline.common import read_list
    r2_cfg = load_config()
    r2_cfg["experiments"].update({
        "scen1_E2_hard100": {"source": "hard", "n_new": 40, "n_easy": 0, "init_exp": "round_1/E2_hard100", "exclude_exp": "round_1/E2_hard100", "mining_tag": "from_E2"},
        "scen1_E3_mix70":   {"source": "hard", "n_new": 28, "n_easy": 12, "init_exp": "round_1/E2_hard100", "exclude_exp": "round_1/E2_hard100", "mining_tag": "from_E2"},
        "scen1_E1_random":  {"source": "random", "n_new": 40, "n_easy": 0, "init_exp": "round_1/E2_hard100", "exclude_exp": "round_1/E2_hard100", "mining_tag": "from_E2"},
        "scen2_E3_mix70":   {"source": "hard", "n_new": 28, "n_easy": 12, "init_exp": "round_1/E3_mix70", "exclude_exp": "round_1/E3_mix70", "mining_tag": "from_E3"},
        "scen2_E1_random":  {"source": "random", "n_new": 40, "n_easy": 0, "init_exp": "round_1/E1_random", "exclude_exp": "round_1/E1_random"},
    })
    for tag, r1_exp, seed_i in (("from_E2", "E2_hard100", 21), ("from_E3", "E3_mix70", 22)):
        excl = set(read_list(paths.round_dir(1) / r1_exp / "new_images.txt"))
        p_sub = pool_img[~pool_img["name"].isin(excl)]
        mine.run(r2_cfg, 2, preds=fake_preds(p_sub, pool_box, r2_cfg, 0.2, seed_i), exclude=excl,
                 out_dir=paths.round_dir(2) / f"mining_{tag}")
        review.render(r2_cfg, 2, mdir=paths.round_dir(2) / f"mining_{tag}")
    for r2_exp, r1_exp in [("scen1_E2_hard100", "E2_hard100"), ("scen1_E3_mix70", "E2_hard100"),
                           ("scen1_E1_random", "E2_hard100"), ("scen2_E3_mix70", "E3_mix70"),
                           ("scen2_E1_random", "E1_random")]:
        build_mix.build(r2_cfg, 2, r2_exp)
        assert run_round.exp_init_weights(r2_cfg, paths, 2, r2_exp) == paths.runs / "round_1" / r1_exp / "train" / "weights" / "best.pt"
        r1_new = set(read_list(paths.round_dir(1) / r1_exp / "new_images.txt"))
        r2_new = set(read_list(paths.round_dir(2) / r2_exp / "new_images.txt"))
        assert not (r1_new & r2_new), f"{r2_exp} overlaps round_1/{r1_exp}"
        assert len(read_list(paths.round_dir(2) / r2_exp / "train.txt")) == 40

    print(f"\nSMOKE TEST PASSED  ({tmp})")
    print(f"night share: pool={scores['timeofday'].eq('night').mean():.2f}  top-40={top['timeofday'].eq('night').mean():.2f}")
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
