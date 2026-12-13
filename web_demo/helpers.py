"""Self-contained read-only helpers for web_demo/app.py.

Keeps Tùng's live image/video inference web app 100% isolated from `demo/` (Gradio & Học's Streamlit branch)
and avoids modifying `pipeline/` or writing back to shared Google Drive folders.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import pandas as pd

from pipeline.common import Paths, all_slices as _base_all_slices, class_names

VRU_CLASSES = ["pedestrian"]
ARCHIVE_SUFFIXES = ("_4K", "_bak", "_backup", "_old")


def is_active_exp_dir(name: str) -> bool:
    """Exclude archived backup experiment folders while keeping active experiments."""
    return not name.endswith(ARCHIVE_SUFFIXES)


def find_winner_file(paths: Paths, rnd: int) -> Path | None:
    """Locate round_r/winner.json in RUNS_DIR or local /content/work fallbacks."""
    for base in [paths.runs, Path("/content/work/web_demo_runs"), Path("/content/work/runs")]:
        p = base / f"round_{rnd}" / "winner.json"
        if p.exists():
            return p
    return None


def find_run_file(paths: Paths, *parts: str) -> Path:
    """Locate a file under RUNS_DIR or fall back to local /content/work caches."""
    for base in [paths.runs, Path("/content/work/web_demo_runs"), Path("/content/work/runs")]:
        p = base.joinpath(*parts)
        if p.exists():
            return p
    return paths.runs.joinpath(*parts)


def all_slices_with_normal(images: pd.DataFrame, cfg: dict) -> dict[str, pd.Series]:
    """Wrap pipeline.common.all_slices and ensure `test_normal` (~test_hard) is always present."""
    out = dict(_base_all_slices(images, cfg))
    if "test_normal" not in out and "test_hard" in out:
        out["test_normal"] = ~out["test_hard"]
    return out


def export_cvat_xml(
    image_names: list[str],
    gt_boxes: pd.DataFrame | None,
    pred_boxes: pd.DataFrame | None,
    cfg: dict,
    conf_thr: float = 0.30,
    task_name: str = "bdd100k_live_web_demo",
) -> str:
    """Export valid CVAT 1.1 for Images XML containing manual GT boxes + auto candidate detections."""
    names = class_names(cfg)
    W, H = cfg["image_size"]
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(image_names))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "created").text = datetime.now().isoformat(timespec="seconds")
    labels_el = ET.SubElement(task, "labels")
    for n in names:
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = n

    gt_grp = gt_boxes.groupby("name") if gt_boxes is not None and len(gt_boxes) else None
    pr_f = pred_boxes[pred_boxes["conf"] >= conf_thr] if pred_boxes is not None and len(pred_boxes) else None
    pr_grp = pr_f.groupby("name") if pr_f is not None and len(pr_f) else None

    for idx, img_name in enumerate(image_names):
        img_el = ET.SubElement(root, "image", id=str(idx), name=str(img_name), width=str(W), height=str(H))
        if gt_grp is not None and img_name in gt_grp.groups:
            for r in gt_grp.get_group(img_name).itertuples():
                box_el = ET.SubElement(
                    img_el,
                    "box",
                    label=names[int(r.cls)],
                    source="manual",
                    occluded=str(int(bool(getattr(r, "occluded", 0)))),
                    xtl=f"{float(r.x1):.2f}",
                    ytl=f"{float(r.y1):.2f}",
                    xbr=f"{float(r.x2):.2f}",
                    ybr=f"{float(r.y2):.2f}",
                    z_order="0",
                )
                ET.SubElement(box_el, "attribute", name="origin").text = "bdd100k_gt"
        if pr_grp is not None and img_name in pr_grp.groups:
            for r in pr_grp.get_group(img_name).itertuples():
                box_el = ET.SubElement(
                    img_el,
                    "box",
                    label=names[int(r.cls)],
                    source="auto",
                    occluded="0",
                    xtl=f"{float(r.x1):.2f}",
                    ytl=f"{float(r.y1):.2f}",
                    xbr=f"{float(r.x2):.2f}",
                    ybr=f"{float(r.y2):.2f}",
                    z_order="1",
                )
                ET.SubElement(box_el, "attribute", name="confidence").text = f"{float(r.conf):.3f}"
                if hasattr(r, "status"):
                    ET.SubElement(box_el, "attribute", name="error_status").text = str(r.status)

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode")
