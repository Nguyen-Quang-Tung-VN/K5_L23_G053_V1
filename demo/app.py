"""Gradio demo: baseline vs fine-tuned side by side, results table, hard-example gallery.

Usage:  python demo/app.py [--config configs/project.yaml] [--share]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.common import ROOT, Paths, all_slices, collect_results, load_config  # noqa: E402

_MODELS: dict[str, object] = {}


def find_weights(paths: Paths) -> dict[str, str]:
    out = {}
    if paths.baseline_weights().exists():
        out["baseline"] = str(paths.baseline_weights())
    for w in sorted(paths.runs.glob("round_*/*/train/weights/best.pt")):
        out[f"{w.parents[3].name}/{w.parents[2].name}"] = str(w)
    return out


def get_model(path: str):
    from ultralytics import YOLO
    if path not in _MODELS:
        _MODELS[path] = YOLO(path)
    return _MODELS[path]


def example_images(cfg, paths: Paths, per_slice: int = 8) -> dict[str, str]:
    f = paths.images_csv("test")
    if not f.exists():
        return {}
    images = pd.read_csv(f)
    masks = all_slices(images, cfg)
    ex = {}
    for s in ["night", "rain_snow", "has_rare", "many_small", "crowded"]:
        if s in masks:
            for n in images.loc[masks[s], "name"].head(per_slice):
                ex[f"[{s}] {n}"] = str(paths.image_path("test", n))
    return ex


def build_ui(cfg):
    import gradio as gr

    paths = Paths(cfg)
    weights = find_weights(paths)
    examples = example_images(cfg, paths)
    names = list(weights)
    default_b = names[-1] if names else None

    def compare(model_a, model_b, example, upload, conf):
        src = upload if upload is not None else examples.get(example)
        if src is None:
            raise gr.Error("Chọn ảnh mẫu hoặc tải ảnh lên.")
        outs, rows = [], []
        for m in (model_a, model_b):
            r = get_model(weights[m]).predict(src, conf=conf, imgsz=cfg["eval"]["imgsz"], verbose=False)[0]
            outs.append(r.plot()[:, :, ::-1])
            counts = pd.Series([r.names[int(c)] for c in r.boxes.cls]).value_counts()
            rows.append(counts.rename(m))
        table = pd.concat(rows, axis=1).fillna(0).astype(int).reset_index(names="class")
        return outs[0], outs[1], table

    def results(slice_name):
        df = collect_results(paths)
        if df.empty:
            return pd.DataFrame({"info": ["Chưa có kết quả — chạy pipeline.evaluate trước."]})
        cols = ["round", "exp", "slice", "n_images", "mAP50", "mAP", "APs", "APm", "APl"]
        metric = cfg.get("winner_metric", "mAP50")
        prefix = "ap50_" if metric == "mAP50" and any(c.startswith("ap50_") for c in df.columns) else "ap_"
        ap_cols = [c for c in df.columns if c.startswith(prefix)]
        d = df[df["slice"] == slice_name][cols + ap_cols]
        return d.round(4)

    def gallery(rnd):
        d = paths.round_dir(int(rnd)) / "mining" / "review"
        return [str(p) for p in sorted(d.glob("*.jpg"))[:60]]

    with gr.Blocks(title="Hard Example Fine-Tuning — BDD100K ADAS (5-class)") as ui:
        gr.Markdown("# Hard Example Fine-Tuning trên BDD100K ADAS (5-class)\n"
                    "Chỉ fine-tune trên các ảnh model đang làm sai — so sánh trước / sau (chỉ số chính: `mAP@50`).")
        with gr.Tab("So sánh model"):
            with gr.Row():
                a = gr.Dropdown(names, value=names[0] if names else None, label="Model A")
                b = gr.Dropdown(names, value=default_b, label="Model B")
                conf = gr.Slider(0.05, 0.9, value=0.3, step=0.05, label="Ngưỡng confidence")
            with gr.Row():
                ex = gr.Dropdown(list(examples), label="Ảnh mẫu từ D_test (theo lát cắt khó)")
                up = gr.Image(type="filepath", label="…hoặc tải ảnh lên")
            btn = gr.Button("Chạy", variant="primary")
            with gr.Row():
                out_a = gr.Image(label="Model A")
                out_b = gr.Image(label="Model B")
            tbl = gr.Dataframe(label="Số object phát hiện theo class")
            btn.click(compare, [a, b, ex, up, conf], [out_a, out_b, tbl])
        with gr.Tab("Kết quả số liệu"):
            sl = gr.Dropdown(["all", "test_hard", "test_normal", "night", "daytime", "rain_snow", "has_rare", "many_small", "crowded"],
                             value="all", label="Lát cắt")
            res = gr.Dataframe()
            sl.change(results, sl, res)
            ui.load(results, sl, res)
            figs = sorted((ROOT / "reports" / "figures").glob("*.png"))
            if figs:
                gr.Gallery([str(f) for f in figs], label="Biểu đồ", columns=2, height="auto")
        with gr.Tab("Hard examples"):
            gr.Markdown("Vàng = bỏ sót · Đỏ = báo nhầm · Cam = nhầm class · Xanh = đúng")
            rnd = gr.Number(value=1, precision=0, label="Vòng")
            gal = gr.Gallery(columns=3, height="auto")
            rnd.change(gallery, rnd, gal)
            ui.load(gallery, rnd, gal)
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--share", action="store_true", help="public link (useful on Colab)")
    a = ap.parse_args()
    build_ui(load_config(a.config)).launch(share=a.share)


if __name__ == "__main__":
    main()
