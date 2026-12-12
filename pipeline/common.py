"""Shared helpers: config, paths, class names, IO, prediction, slices, result collection."""
from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PRED_COLS = ["name", "cls", "conf", "x1", "y1", "x2", "y2"]
ARCHIVE_SUFFIXES = ("_4K", "_bak", "_backup", "_old")


def is_active_exp_dir(name: str) -> bool:
    """Exclude archived backup folders (e.g. E2_hard100_4K) while keeping active R2_mix70_4k / R3_mix70_4k."""
    return not name.endswith(ARCHIVE_SUFFIXES)


def find_winner_file(paths: "Paths", rnd: int) -> Path | None:
    """Locate round_r/winner.json on Drive or local /content/work fallback (guards against Drive FUSE cache drops)."""
    p = paths.round_dir(rnd) / "winner.json"
    if p.exists():
        return p
    local_p = Path("/content/work/runs") / f"round_{rnd}" / "winner.json"
    if local_p.exists():
        return local_p
    return None


def find_run_file(paths: "Paths", *parts: str) -> Path:
    """Locate a file under runs/ on Drive or fall back to local /content/work/runs/ (Drive FUSE safeguard)."""
    p = paths.runs.joinpath(*parts)
    if p.exists():
        return p
    local_p = Path("/content/work/runs").joinpath(*parts)
    if local_p.exists():
        return local_p
    return p


# ----------------------------------------------------------------------------- config
def load_config(path: str | os.PathLike = "configs/project.yaml") -> dict:
    if str(path) == "configs/project.yaml" and os.environ.get("PROJECT_CONFIG"):
        path = os.environ["PROJECT_CONFIG"]
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for env, key in (("BDD_ROOT", "bdd_root"), ("WORK_DIR", "work_dir"), ("RUNS_DIR", "runs_dir")):
        if os.environ.get(env):
            cfg["paths"][key] = os.environ[env]
    cfg["rounds"] = {int(k): v for k, v in (cfg.get("rounds") or {}).items()}
    return cfg


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


class Paths:
    """All file locations derived from the config, in one place."""

    def __init__(self, cfg: dict):
        pc = cfg["paths"]
        self.bdd_root = resolve(pc["bdd_root"])
        self.images_train = self.bdd_root / pc["images_train"]
        self.images_val = self.bdd_root / pc["images_val"]
        self.labels_train = pc["labels_train"]   # 'auto' or a path relative to bdd_root
        self.labels_val = pc["labels_val"]
        self.work = resolve(pc["work_dir"]).resolve()
        self.yolo = self.work / "yolo"
        self.meta = self.work / "meta"
        self.runs = resolve(pc["runs_dir"]).resolve()

    def split_images_dir(self, split: str) -> Path:
        return self.yolo / "images" / split

    def image_path(self, split: str, name: str) -> Path:
        return self.split_images_dir(split) / name

    def images_csv(self, split: str) -> Path:
        return self.meta / f"images_{split}.csv"

    def boxes_csv(self, split: str) -> Path:
        return self.meta / f"boxes_{split}.csv"

    def round_dir(self, r: int) -> Path:
        return self.runs / f"round_{r}"

    def baseline_weights(self) -> Path:
        return self.runs / "baseline" / "train" / "weights" / "best.pt"

    @property
    def results_csv(self) -> Path:
        return self.runs / "results.csv"


def class_names(cfg) -> list[str]:
    return list(cfg["classes"])


def class_col(name: str) -> str:
    return "n_" + name.replace(" ", "_")


def names_yaml_dict(cfg) -> dict:
    return {i: n for i, n in enumerate(class_names(cfg))}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


# ----------------------------------------------------------------------------- IO
def load_split(paths: Paths, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    images = pd.read_csv(paths.images_csv(split))
    boxes = pd.read_csv(paths.boxes_csv(split))
    return images, boxes


def write_list(path: Path, items) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(x) for x in items) + "\n", encoding="utf-8")


def read_list(path: Path) -> list[str]:
    if not Path(path).exists():
        return []
    return [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_data_yaml(path: Path, cfg, train, val) -> Path:
    data = {"path": str(Paths(cfg).yolo), "train": str(train), "val": str(val), "names": names_yaml_dict(cfg)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    return path


def save_preds(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip" if str(path).endswith(".gz") else None)


def load_preds(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


# ----------------------------------------------------------------------------- prediction
def predict_images(weights, image_paths, imgsz=640, conf=0.001, max_det=300, batch=32,
                   device=None, chunk=1000) -> pd.DataFrame:
    """Run a YOLO model over image files; return one row per predicted box (pixel xyxy)."""
    from tqdm import tqdm
    from ultralytics import YOLO

    model = YOLO(str(weights))
    paths = [str(p) for p in image_paths]
    parts = []
    for i in tqdm(range(0, len(paths), chunk), desc=f"predict {Path(str(weights)).name}"):
        for r in model.predict(paths[i:i + chunk], imgsz=imgsz, conf=conf, max_det=max_det, batch=batch,
                               device=device, stream=True, verbose=False):
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy()
            parts.append(pd.DataFrame({
                "name": Path(r.path).name, "cls": b.cls.cpu().numpy().astype(int),
                "conf": b.conf.cpu().numpy(),
                "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2], "y2": xyxy[:, 3]}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=PRED_COLS)


# ----------------------------------------------------------------------------- slices
def slice_mask(images: pd.DataFrame, spec: dict) -> pd.Series:
    m = pd.Series(True, index=images.index)
    for k, v in spec.items():
        if k in ("timeofday", "weather", "scene"):
            m &= images[k].isin(v)
        elif k == "has_rare":
            m &= images["has_rare"].astype(bool) == bool(v)
        elif k == "min_small":
            m &= images["n_small"] >= v
        elif k == "min_boxes":
            m &= images["n_boxes"] >= v
        else:
            raise KeyError(f"Unknown slice key: {k}")
    return m


def all_slices(images: pd.DataFrame, cfg) -> dict[str, pd.Series]:
    """'all' + every configured slice + 'test_hard' (union) + 'test_normal' (complement)."""
    out = {"all": pd.Series(True, index=images.index)}
    for name, spec in (cfg.get("slices") or {}).items():
        out[name] = slice_mask(images, spec)
    union = pd.Series(False, index=images.index)
    for name in cfg.get("test_hard_union") or []:
        union |= out[name]
    out["test_hard"] = union
    out["test_normal"] = ~union
    return out


def class_weights(boxes: pd.DataFrame, n_classes: int, power: float, cap=None,
                  rare_ids: list[int] | None = None) -> np.ndarray:
    """w_c = (1/freq_c)^power, normalised so the mean over classes is 1.

    cap: None   -> no cap
         "rare" -> no class may weigh more than the heaviest of rare_ids (stops an ultra-rare class such as
                   BDD 'train', 25 boxes in D_base, from dominating: uncapped it weighs 63x 'car')
         float  -> no class may weigh more than cap x the mean weight
    After capping the weights are re-normalised to mean 1 (a global rescale: ranks between the uncapped
    classes do not change).
    """
    counts = np.bincount(boxes["cls"].to_numpy(), minlength=n_classes).astype(float)
    nonzero = counts[counts > 0]
    counts[counts == 0] = nonzero.min() if nonzero.size else 1.0  # unseen class -> treat as rarest
    w = (counts.sum() / (n_classes * counts)) ** power
    w = w / w.mean()
    if cap is not None:
        if cap == "rare":
            if not rare_ids:
                raise ValueError("class_weight_cap: rare needs rare_classes in the config")
            limit = float(w[list(rare_ids)].max())
        else:
            limit = float(cap)
        w = np.minimum(w, limit)
        w = w / w.mean()
    return w


def mining_class_weights(boxes: pd.DataFrame, cfg) -> np.ndarray:
    """class_weights() with the mining settings of the config (power + optional cap)."""
    names = class_names(cfg)
    mcfg = cfg["mining"]
    rare_ids = [names.index(c) for c in cfg.get("rare_classes") or [] if c in names]
    return class_weights(boxes, len(names), mcfg["class_weight_power"], mcfg.get("class_weight_cap"), rare_ids)


# ----------------------------------------------------------------------------- results
def collect_results(paths: Paths) -> pd.DataFrame:
    """Merge every runs/**/eval/metrics_rows.csv into runs/results.csv (safe for parallel runs and Drive FUSE)."""
    patterns = ["baseline/eval/metrics_rows.csv", "round_*/*/eval/metrics_rows.csv"]
    files = sorted({
        p for pat in patterns for p in paths.runs.glob(pat)
        if p.is_file() and (p.parent.parent.name == "baseline" or is_active_exp_dir(p.parent.parent.name))
    })
    local_runs = Path("/content/work/runs")
    if paths.runs.as_posix().startswith("/content/drive/") and local_runs.is_dir():
        files += sorted({
            p for pat in patterns for p in local_runs.glob(pat)
            if p.is_file() and (p.parent.parent.name == "baseline" or is_active_exp_dir(p.parent.parent.name))
        })
    if not files:
        files = sorted(
            p for p in paths.runs.rglob("eval/metrics_rows.csv")
            if p.parent.parent.name == "baseline" or is_active_exp_dir(p.parent.parent.name)
        )
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["round", "exp", "slice"], keep="last")
    df = df.sort_values(["round", "exp", "slice"]).reset_index(drop=True)
    paths.results_csv.parent.mkdir(parents=True, exist_ok=True)
    work = Path("/content/work")
    if paths.results_csv.as_posix().startswith("/content/drive/") and work.is_dir():
        tmp_csv = work / "runs" / "results.csv"
        tmp_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(tmp_csv, index=False)
        shutil.copyfile(tmp_csv, paths.results_csv)
    else:
        df.to_csv(paths.results_csv, index=False)
    return df
