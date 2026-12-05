#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""特徴量構成ごとの融合分類checkpointを複数動画で比較し、動画・CSVを生成する。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

DEFAULT_COLORS = {
    "normal": (0, 255, 0),
    "cluster_disconnection": (255, 0, 0),
    "hotspot": (0, 0, 255),
}


@dataclass
class VideoConfig:
    name: str
    path: Path
    output_name: str | None = None
    max_frames: int | None = None
    tags: dict[str, Any] = field(default_factory=dict)

    @property
    def directory_name(self):
        return self.output_name or self.name


@dataclass
class Panel:
    x1: int
    y1: int
    x2: int
    y2: int
    cx: float
    cy: float
    width: int
    height: int
    det_conf: float
    crop_rgb: np.ndarray
    left_indices: list[int] = field(default_factory=list)
    right_indices: list[int] = field(default_factory=list)
    neighbor_cosine_similarities: list[float] = field(default_factory=list)
    neighbor_euclidean_similarities: list[float] = field(default_factory=list)
    neighbor_manhattan_distances: list[float] = field(default_factory=list)
    neighbor_pearson_distances: list[float] = field(default_factory=list)

    @property
    def neighbor_similarities(self):
        """旧処理との互換用。コサイン類似度を返す。"""
        return self.neighbor_cosine_similarities


@dataclass
class Prediction:
    label: str
    confidence: float


@dataclass
class ExperimentConfig:
    name: str
    feature_group: str
    fusion_model: Path
    display_name: str | None = None
    last_n: int = 3
    pretrained_yolo: str | None = None
    imgsz: int | None = None
    enabled: bool = True
    tags: dict[str, Any] = field(default_factory=dict)
    colors: dict[str, tuple[int, int, int]] = field(default_factory=dict)

    @property
    def title(self):
        return self.display_name or self.name


@dataclass
class LoadedExperiment:
    config: ExperimentConfig
    model: nn.Module
    labels: list[str]
    feature_columns: list[str]
    image_size: int
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    colors: dict[str, tuple[int, int, int]]


@dataclass
class RuntimeOptions:
    det_conf: float
    det_iou: float
    infer_every: int
    batch: int
    row_tolerance: float
    neighbors_each_side: int
    no_neighbor_value: float
    line_width: int
    codec: str
    comparison_codec: str
    comparison_columns: int
    comparison_cell_width: int
    comparison_cell_height: int
    title_height: int
    max_frames: int
    save_individual: bool
    save_group_comparison: bool
    save_all_comparison: bool
    save_csv: bool
    show_label: bool
    show_confidence: bool
    show_det_confidence: bool
    draw_neighbor_links: bool


def parse_args():
    p = argparse.ArgumentParser(description="使用特徴量別に融合分類結果動画を生成する")
    p.add_argument("--config", type=Path)
    p.add_argument("--video", type=Path, action="append")
    p.add_argument("--det-model", type=Path)
    p.add_argument("--similarity-model", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--device", default=None)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--write-example-config", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    return p.parse_args()


def resolve_path(value, base):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def safe_name(value):
    return re.sub(r"[^0-9A-Za-z._-]+", "_", str(value).strip()).strip("._") or "item"


def unique_name(value, used):
    base = safe_name(value)
    candidate = base
    n = 2
    while candidate in used:
        candidate = f"{base}_{n}"
        n += 1
    used.add(candidate)
    return candidate


def read_config(args):
    if args.config is None:
        raise ValueError("--configを指定してください")
    path = args.config.expanduser().resolve()
    return json.loads(path.read_text(encoding="utf-8")), path.parent


def parse_videos(data, base, args):
    raw = args.video or data.get("videos") or ([data["video"]] if "video" in data else [])
    if not raw:
        raise ValueError("videosがありません")
    output = []
    used = set()
    for item in raw:
        item = {"path": item} if isinstance(item, (str, Path)) else item
        if not item.get("enabled", True):
            continue
        path = resolve_path(item["path"], Path.cwd() if args.video else base)
        name = unique_name(item.get("name", path.stem), used)
        output.append(
            VideoConfig(
                name=name,
                path=path,
                output_name=safe_name(item["output_name"]) if item.get("output_name") else name,
                max_frames=int(item["max_frames"]) if item.get("max_frames") is not None else None,
                tags=dict(item.get("tags", {})),
            )
        )
    return output


def parse_experiments(data, base):
    output = []
    used = set()
    for item in data.get("experiments", []):
        if not item.get("enabled", True):
            continue
        name = str(item["name"])
        if name in used:
            raise ValueError(f"実験名が重複: {name}")
        used.add(name)
        colors = {k: tuple(map(int, v)) for k, v in item.get("colors", {}).items()}
        output.append(
            ExperimentConfig(
                name=name,
                feature_group=safe_name(item.get("feature_group", name)),
                fusion_model=resolve_path(item["fusion_model"], base),
                display_name=item.get("display_name"),
                last_n=int(item.get("last_n", 3)),
                pretrained_yolo=item.get("pretrained_yolo"),
                imgsz=int(item["imgsz"]) if item.get("imgsz") is not None else None,
                tags=dict(item.get("tags", {})),
                colors=colors,
            )
        )
    if not output:
        raise ValueError("有効なexperimentsがありません")
    return output


def runtime_options(data, args):
    r = data.get("runtime", {})
    o = RuntimeOptions(
        float(r.get("det_conf", 0.25)),
        float(r.get("det_iou", 0.45)),
        int(r.get("infer_every", 3)),
        int(r.get("batch", 64)),
        float(r.get("row_tolerance", 0.3)),
        int(r.get("neighbors_each_side", 2)),
        float(r.get("no_neighbor_value", 0)),
        int(r.get("line_width", 2)),
        str(r.get("codec", "mp4v")),
        str(r.get("comparison_codec", r.get("codec", "mp4v"))),
        int(r.get("comparison_columns", 3)),
        int(r.get("comparison_cell_width", 640)),
        int(r.get("comparison_cell_height", 360)),
        int(r.get("title_height", 44)),
        int(r.get("max_frames", 0) if args.max_frames is None else args.max_frames),
        bool(r.get("save_individual", True)),
        bool(r.get("save_group_comparison", True)),
        bool(r.get("save_all_comparison", True)),
        bool(r.get("save_csv", True)),
        bool(r.get("show_label", True)),
        bool(r.get("show_confidence", True)),
        bool(r.get("show_det_confidence", False)),
        bool(r.get("draw_neighbor_links", False)),
    )
    if o.infer_every < 1 or o.batch < 1 or o.neighbors_each_side < 1:
        raise ValueError("infer_every, batch, neighbors_each_sideは1以上")
    return o


def torch_device(value):
    text = str(value)
    if text.lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{text.split(',')[0]}")


def find_last_linear(module):
    linears = [(name, layer) for name, layer in module.named_modules() if isinstance(layer, nn.Linear)]
    if not linears:
        raise RuntimeError("nn.Linearが見つかりません")
    return linears[-1]


class FeatureExtractor(nn.Module):
    def __init__(self, model, linear):
        super().__init__()
        self.model = model
        self.captured = None
        linear.register_forward_pre_hook(self._hook)

    def _hook(self, _module, inputs):
        value = inputs[0]
        self.captured = torch.flatten(value, 1) if value.ndim > 2 else value

    def forward(self, x):
        self.captured = None
        self.model(x)
        if self.captured is None:
            raise RuntimeError("特徴を取得できません")
        return self.captured


class YOLOFeatureExtractor(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.image_model = YOLO(str(name)).model
        _, target_linear = find_last_linear(self.image_model)
        self.feature_dim = target_linear.in_features
        self.captured = None
        target_linear.register_forward_pre_hook(self._hook)
        for parameter in self.image_model.parameters():
            parameter.requires_grad = False

    def _hook(self, _module, inputs):
        value = inputs[0]
        self.captured = torch.flatten(value, 1) if value.ndim > 2 else value

    def train(self, mode=True):
        super().train(mode)
        self.image_model.eval()
        return self

    def forward(self, x):
        self.captured = None
        self.image_model(x)
        if self.captured is None:
            raise RuntimeError("特徴を取得できません")
        return self.captured


class FusionHead(nn.Module):
    def __init__(self, image_dim, metadata_dim, nclasses):
        super().__init__()
        self.metadata_dim = metadata_dim
        if metadata_dim > 0:
            self.meta = nn.Sequential(
                nn.Linear(metadata_dim, 32), nn.LayerNorm(32), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(32, 32), nn.ReLU(),
            )
            classifier_input_dim = image_dim + 32
        else:
            self.meta = None
            classifier_input_dim = image_dim
        self.cls = nn.Sequential(
            nn.Linear(classifier_input_dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, nclasses),
        )

    def forward(self, image_features, metadata):
        fused = image_features if self.meta is None else torch.cat([image_features, self.meta(metadata)], dim=1)
        return self.cls(fused)


class FullModel(nn.Module):
    def __init__(self, extractor, head):
        super().__init__()
        self.extractor = extractor
        self.head = head

    def forward(self, image, metadata):
        return self.head(self.extractor(image), metadata)

    def extract_image_features(self, image):
        return self.extractor(image)

    def classify_features(self, image_features, metadata):
        return self.head(image_features, metadata)


def load_checkpoint(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"checkpointがdictではありません: {path}")
    return checkpoint


def load_experiment(config, device):
    checkpoint = load_checkpoint(config.fusion_model)
    scaler = checkpoint.get("scaler")
    if not isinstance(scaler, dict):
        raise KeyError(f"checkpoint内にscalerがありません: {config.fusion_model}")

    columns = list(scaler["feature_columns"])
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    if mean.shape != (len(columns),) or scale.shape != (len(columns),):
        raise ValueError(f"Scaler長が不正: {config.name}")
    scale = np.where(scale == 0, 1, scale)

    labels = list(checkpoint.get("labels", ["normal", "cluster_disconnection", "hotspot"]))
    image_size = int(config.imgsz or checkpoint.get("image_size", 224))
    pretrained = config.pretrained_yolo or checkpoint.get("pretrained_model") or "yolo11n-cls.pt"

    extractor = YOLOFeatureExtractor(pretrained).to(device)
    head = FusionHead(extractor.feature_dim, len(columns), len(labels)).to(device)
    model = FullModel(extractor, head).to(device)

    original = checkpoint.get("model_state_dict")
    if not isinstance(original, dict):
        raise KeyError(f"checkpoint内にmodel_state_dictがありません: {config.fusion_model}")

    state_dict = {}
    for key, value in original.items():
        new_key = key
        if new_key.startswith("module."):
            new_key = new_key[len("module."):]
        if new_key.startswith("e."):
            new_key = "extractor." + new_key[len("e."):]
        elif new_key.startswith("h."):
            new_key = "head." + new_key[len("h."):]
        if new_key in state_dict:
            raise RuntimeError(f"state_dictキー変換後に重複: {key} -> {new_key}")
        state_dict[new_key] = value

    broken = [key for key in state_dict if ".pextractor." in key]
    if broken:
        raise RuntimeError(f"誤変換されたキーがあります: {broken[:5]}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [key for key in missing if "target_linear" not in key]
    unexpected = [key for key in unexpected if "target_linear" not in key]
    if missing or unexpected:
        raise RuntimeError(f"復元失敗 {config.name}: missing={missing}, unexpected={unexpected}")

    model.eval()
    colors = dict(DEFAULT_COLORS)
    colors.update(config.colors)
    print(f"[LOAD OK] {config.name}: features={columns}, image_size={image_size}, pretrained={pretrained}")
    return LoadedExperiment(config, model, labels, columns, image_size, mean, scale, colors)


def image_tensor(rgb, size):
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    array = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    tensor = torch.from_numpy(array).float() / 255.0
    mean = tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    return (tensor - mean) / std


def batch_panels(panels, start, end, size, device):
    return torch.stack([image_tensor(p.crop_rgb, size) for p in panels[start:end]]).to(device)


def detect(model, frame, options, device_text):
    height, width = frame.shape[:2]
    output = []
    for result in model.predict(frame, conf=options.det_conf, iou=options.det_iou, device=device_text, verbose=False):
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].detach().cpu().numpy().astype(int)
            x1 = int(np.clip(x1, 0, width - 1))
            y1 = int(np.clip(y1, 0, height - 1))
            x2 = int(np.clip(x2, x1 + 1, width))
            y2 = int(np.clip(y2, y1 + 1, height))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0 or min(crop.shape[:2]) < 10:
                continue
            confidence = float(box.conf[0].cpu()) if box.conf is not None else 0.0
            output.append(Panel(x1, y1, x2, y2, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1,
                                confidence, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    return output


def assign_neighbors(panels, tolerance, neighbors_each_side):
    if not panels:
        return
    threshold = max(5.0, float(np.median([p.height for p in panels])) * tolerance)
    rows, means = [], []
    for index in sorted(range(len(panels)), key=lambda k: panels[k].cy):
        candidates = [(abs(panels[index].cy - mean), row) for row, mean in enumerate(means)
                      if abs(panels[index].cy - mean) <= threshold]
        if not candidates:
            rows.append([index])
            means.append(panels[index].cy)
        else:
            row = min(candidates)[1]
            rows[row].append(index)
            means[row] = float(np.mean([panels[k].cy for k in rows[row]]))
    for row in rows:
        row.sort(key=lambda k: panels[k].cx)
        for position, index in enumerate(row):
            panels[index].left_indices = row[max(0, position-neighbors_each_side):position]
            panels[index].right_indices = row[position+1:position+1+neighbors_each_side]


def similarity_features(extractor, panels, batch, device, size):
    values = []
    with torch.inference_mode():
        for start in range(0, len(panels), batch):
            end = min(start + batch, len(panels))
            values.append(extractor(batch_panels(panels, start, end, size, device)))
    return torch.cat(values, dim=0)


def compute_similarities(panels, features):
    """4指標を全パネル間で計算し、左右近傍分だけPanelへ格納する。"""
    if not panels:
        return
    features = features.detach().float()

    normalized = F.normalize(features, p=2, dim=1)
    cosine = (normalized @ normalized.T).clamp(-1.0, 1.0)

    euclidean_distance = torch.cdist(features, features, p=2)
    euclidean_similarity = 1.0 / (1.0 + euclidean_distance)

    manhattan_distance = torch.cdist(features, features, p=1)

    centered = features - features.mean(dim=1, keepdim=True)
    centered_normalized = centered / torch.linalg.vector_norm(
        centered, ord=2, dim=1, keepdim=True
    ).clamp_min(1e-12)
    pearson_correlation = (centered_normalized @ centered_normalized.T).clamp(-1.0, 1.0)
    pearson_distance = 1.0 - pearson_correlation

    cosine = cosine.cpu().numpy()
    euclidean_similarity = euclidean_similarity.cpu().numpy()
    manhattan_distance = manhattan_distance.cpu().numpy()
    pearson_distance = pearson_distance.cpu().numpy()

    for i, panel in enumerate(panels):
        neighbors = panel.left_indices + panel.right_indices
        panel.neighbor_cosine_similarities = [float(cosine[i, j]) for j in neighbors]
        panel.neighbor_euclidean_similarities = [float(euclidean_similarity[i, j]) for j in neighbors]
        panel.neighbor_manhattan_distances = [float(manhattan_distance[i, j]) for j in neighbors]
        panel.neighbor_pearson_distances = [float(pearson_distance[i, j]) for j in neighbors]


def feature_value(column, panel, width, height, no_neighbor):
    key = column.strip().lower()
    cosine = panel.neighbor_cosine_similarities
    euclidean = panel.neighbor_euclidean_similarities
    manhattan = panel.neighbor_manhattan_distances
    pearson = panel.neighbor_pearson_distances
    left_count = len(panel.left_indices)

    def vmax(values): return max(values) if values else no_neighbor
    def vmin(values): return min(values) if values else no_neighbor
    def vmean(values): return float(np.mean(values)) if values else no_neighbor

    values = {
        "center_x": panel.cx, "x": panel.cx,
        "center_y": panel.cy, "y": panel.cy,
        "normalized_center_x": panel.cx / max(width, 1),
        "center_x_norm": panel.cx / max(width, 1),
        "normalized_center_y": panel.cy / max(height, 1),
        "center_y_norm": panel.cy / max(height, 1),
        "panel_width": panel.width, "panel_height": panel.height,
        "panel_width_normalized": panel.width / max(width, 1),
        "panel_height_normalized": panel.height / max(height, 1),
        "left_similarity": vmax(cosine[:left_count]),
        "right_similarity": vmax(cosine[left_count:]),
        "max_similarity": vmax(cosine), "max_neighbor_similarity": vmax(cosine),
        "mean_similarity": vmean(cosine), "average_similarity": vmean(cosine),
        "min_similarity": vmin(cosine), "min_neighbor_similarity": vmin(cosine),
        "max_neighbor_cosine_similarity": vmax(cosine),
        "mean_neighbor_cosine_similarity": vmean(cosine),
        "min_neighbor_cosine_similarity": vmin(cosine),
        "max_neighbor_euclidean_similarity": vmax(euclidean),
        "mean_neighbor_euclidean_similarity": vmean(euclidean),
        "min_neighbor_euclidean_similarity": vmin(euclidean),
        "left_euclidean_similarity": vmax(euclidean[:left_count]),
        "right_euclidean_similarity": vmax(euclidean[left_count:]),
        "max_neighbor_manhattan_distance": vmax(manhattan),
        "mean_neighbor_manhattan_distance": vmean(manhattan),
        "min_neighbor_manhattan_distance": vmin(manhattan),
        "left_manhattan_distance": vmax(manhattan[:left_count]),
        "right_manhattan_distance": vmax(manhattan[left_count:]),
        "max_neighbor_pearson_distance": vmax(pearson),
        "mean_neighbor_pearson_distance": vmean(pearson),
        "min_neighbor_pearson_distance": vmin(pearson),
        "left_pearson_distance": vmax(pearson[:left_count]),
        "right_pearson_distance": vmax(pearson[left_count:]),
    }
    if key not in values:
        raise KeyError(f"生成できない特徴量: {column}; 生成可能={sorted(values)}")
    return float(values[key])


def predict(experiment, panels, width, height, options, device):
    if not panels:
        return [], np.empty((0, len(experiment.feature_columns)), dtype=np.float32)
    raw = np.asarray(
        [[feature_value(c, p, width, height, options.no_neighbor_value)
          for c in experiment.feature_columns] for p in panels],
        dtype=np.float32,
    )
    standardized = ((raw - experiment.scaler_mean) / experiment.scaler_scale).astype(np.float32)
    metadata = torch.from_numpy(standardized).to(device)
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(panels), options.batch):
            end = min(start + options.batch, len(panels))
            image_features = experiment.model.extract_image_features(
                batch_panels(panels, start, end, experiment.image_size, device)
            )
            logits = experiment.model.classify_features(image_features, metadata[start:end])
            confidence, index = torch.softmax(logits, dim=1).max(dim=1)
            predictions.extend(Prediction(experiment.labels[int(i)], float(c))
                               for i, c in zip(index.cpu(), confidence.cpu()))
    return predictions, raw


def draw(frame, panels, predictions, experiment, options):
    output = frame.copy()
    if options.draw_neighbor_links:
        for panel in panels:
            for j in panel.left_indices + panel.right_indices:
                cv2.line(output, (int(panel.cx), int(panel.cy)),
                         (int(panels[j].cx), int(panels[j].cy)), (160, 160, 160), 1)
    for panel, prediction in zip(panels, predictions):
        color = experiment.colors.get(prediction.label, (255, 255, 255))
        cv2.rectangle(output, (panel.x1, panel.y1), (panel.x2, panel.y2), color, options.line_width)
        parts = ([prediction.label] if options.show_label else [])
        parts += ([f"{prediction.confidence:.2f}"] if options.show_confidence else [])
        parts += ([f"det:{panel.det_conf:.2f}"] if options.show_det_confidence else [])
        if parts:
            cv2.putText(output, " ".join(parts), (panel.x1, max(15, panel.y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return output


def cell(frame, width, height):
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    rw, rh = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (rw, rh))
    output = np.zeros((height, width, 3), dtype=np.uint8)
    x, y = (width-rw)//2, (height-rh)//2
    output[y:y+rh, x:x+rw] = resized
    return output


def comparison(frames, titles, options):
    cells = []
    for frame, title in zip(frames, titles):
        image = cell(frame, options.comparison_cell_width, options.comparison_cell_height)
        image = cv2.copyMakeBorder(image, options.title_height, 0, 0, 0,
                                   cv2.BORDER_CONSTANT, value=(25, 25, 25))
        cv2.putText(image, title, (12, int(options.title_height*0.7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 2)
        cells.append(image)
    cols = options.comparison_columns
    rows = math.ceil(len(cells) / cols)
    blank = np.zeros_like(cells[0])
    cells += [blank] * (rows*cols - len(cells))
    return np.vstack([np.hstack(cells[row*cols:(row+1)*cols]) for row in range(rows)])


def writer(path, codec, fps, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not output.isOpened():
        raise RuntimeError(f"Writerを開けません: {path}")
    return output


def write_rows(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        output = csv.DictWriter(file, fieldnames=fields)
        output.writeheader()
        output.writerows(rows)


def metric_stats(values, no_neighbor):
    return (
        max(values) if values else no_neighbor,
        float(np.mean(values)) if values else no_neighbor,
        min(values) if values else no_neighbor,
    )


def process(video, output_root, detector, experiments, similarity_extractor,
            similarity_size, options, device, device_text, max_frames):
    cap = cv2.VideoCapture(str(video.path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or fps <= 0:
        raise RuntimeError(f"動画を開けません: {video.path}")

    output_dir = output_root / video.directory_name
    output_dir.mkdir(parents=True, exist_ok=True)
    limit = max_frames if max_frames is not None else (
        video.max_frames if video.max_frames is not None else options.max_frames
    )
    groups = {}
    for experiment in experiments:
        groups.setdefault(experiment.config.feature_group, []).append(experiment)

    individual_writers, group_writers, all_writer = {}, {}, None
    if options.save_individual:
        for experiment in experiments:
            individual_writers[experiment.config.name] = writer(
                output_dir / "feature_groups" / experiment.config.feature_group /
                "individual" / f"{experiment.config.name}.mp4",
                options.codec, fps, (width, height),
            )
    if options.save_group_comparison:
        for group, items in groups.items():
            rows = math.ceil(len(items) / options.comparison_columns)
            group_writers[group] = writer(
                output_dir / "feature_groups" / group / f"comparison_{group}.mp4",
                options.comparison_codec, fps,
                (options.comparison_cell_width * options.comparison_columns,
                 (options.comparison_cell_height + options.title_height) * rows),
            )
    if options.save_all_comparison:
        rows = math.ceil(len(experiments) / options.comparison_columns)
        all_writer = writer(
            output_dir / "comparison_all_features.mp4", options.comparison_codec, fps,
            (options.comparison_cell_width * options.comparison_columns,
             (options.comparison_cell_height + options.title_height) * rows),
        )

    previous_panels = []
    previous_predictions = {e.config.name: [] for e in experiments}
    csv_rows = []
    frame_index = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (limit > 0 and frame_index >= limit):
                break
            if frame_index % options.infer_every == 0:
                panels = detect(detector, frame, options, device_text)
                assign_neighbors(panels, options.row_tolerance, options.neighbors_each_side)
                if panels:
                    features = similarity_features(
                        similarity_extractor, panels, options.batch, device, similarity_size
                    )
                    compute_similarities(panels, features)

                for experiment in experiments:
                    predictions, raw = predict(experiment, panels, width, height, options, device)
                    previous_predictions[experiment.config.name] = predictions
                    if options.save_csv:
                        for panel_index, (panel, prediction, feature_values) in enumerate(
                            zip(panels, predictions, raw)
                        ):
                            cos_max, cos_mean, cos_min = metric_stats(panel.neighbor_cosine_similarities, options.no_neighbor_value)
                            euc_max, euc_mean, euc_min = metric_stats(panel.neighbor_euclidean_similarities, options.no_neighbor_value)
                            man_max, man_mean, man_min = metric_stats(panel.neighbor_manhattan_distances, options.no_neighbor_value)
                            pea_max, pea_mean, pea_min = metric_stats(panel.neighbor_pearson_distances, options.no_neighbor_value)
                            row = {
                                "video_name": video.name,
                                "feature_group": experiment.config.feature_group,
                                "experiment": experiment.config.name,
                                "frame_index": frame_index,
                                "timestamp_sec": frame_index / fps,
                                "panel_index": panel_index,
                                "center_x": panel.cx,
                                "center_y": panel.cy,
                                "neighbor_count": len(panel.left_indices) + len(panel.right_indices),
                                "max_neighbor_cosine_similarity": cos_max,
                                "mean_neighbor_cosine_similarity": cos_mean,
                                "min_neighbor_cosine_similarity": cos_min,
                                "max_neighbor_euclidean_similarity": euc_max,
                                "mean_neighbor_euclidean_similarity": euc_mean,
                                "min_neighbor_euclidean_similarity": euc_min,
                                "max_neighbor_manhattan_distance": man_max,
                                "mean_neighbor_manhattan_distance": man_mean,
                                "min_neighbor_manhattan_distance": man_min,
                                "max_neighbor_pearson_distance": pea_max,
                                "mean_neighbor_pearson_distance": pea_mean,
                                "min_neighbor_pearson_distance": pea_min,
                                "predicted_label": prediction.label,
                                "predicted_confidence": prediction.confidence,
                            }
                            row.update({f"model_feature_{c}": float(v)
                                        for c, v in zip(experiment.feature_columns, feature_values)})
                            csv_rows.append(row)
                previous_panels = panels

            rendered = {
                e.config.name: draw(frame, previous_panels, previous_predictions[e.config.name], e, options)
                for e in experiments
            }
            for name, output_writer in individual_writers.items():
                output_writer.write(rendered[name])
            for group, output_writer in group_writers.items():
                items = groups[group]
                output_writer.write(comparison(
                    [rendered[e.config.name] for e in items],
                    [e.config.title for e in items], options,
                ))
            if all_writer:
                all_writer.write(comparison(
                    [rendered[e.config.name] for e in experiments],
                    [f"{e.config.feature_group}: {e.config.title}" for e in experiments], options,
                ))
            frame_index += 1
    finally:
        cap.release()
        for output_writer in individual_writers.values(): output_writer.release()
        for output_writer in group_writers.values(): output_writer.release()
        if all_writer: all_writer.release()

    if options.save_csv:
        write_rows(output_dir / "predictions_all_features.csv", csv_rows)
    summary = {
        "status": "success",
        "video": str(video.path),
        "frame_count": frame_index,
        "processing_sec": time.perf_counter() - started,
        "feature_groups": {g: [e.config.name for e in items] for g, items in groups.items()},
        "experiments": [
            {"name": e.config.name, "feature_group": e.config.feature_group,
             "feature_columns": e.feature_columns, "checkpoint": str(e.config.fusion_model)}
            for e in experiments
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main():
    args = parse_args()
    if args.write_example_config:
        source = Path(__file__).with_name("feature_video_config.json")
        args.write_example_config.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        return

    data, base = read_config(args)
    videos = parse_videos(data, base, args)
    configs = parse_experiments(data, base)
    options = runtime_options(data, args)
    detector_path = resolve_path(args.det_model or data["det_model"], base)
    similarity_path = resolve_path(args.similarity_model or data["similarity_model"], base)
    output_root = resolve_path(args.output_dir or data.get("output_dir", "outputs"), base)
    device_text = str(args.device or data.get("device", "0"))
    device = torch_device(device_text)

    for path in [detector_path, similarity_path] + [x.fusion_model for x in configs] + [v.path for v in videos]:
        if not path.is_file():
            raise FileNotFoundError(path)

    loaded = [load_experiment(config, device) for config in configs]
    similarity_core = YOLO(str(similarity_path)).model.to(device).eval()
    _, similarity_linear = find_last_linear(similarity_core)
    similarity_extractor = FeatureExtractor(similarity_core, similarity_linear).to(device).eval()
    similarity_size = int(data.get("similarity_image_size", 224))

    print("特徴量グループ:", {
        group: [e.config.name for e in loaded if e.config.feature_group == group]
        for group in sorted({e.config.feature_group for e in loaded})
    })
    if args.dry_run:
        print("dry-run成功")
        return

    detector = YOLO(str(detector_path))
    summaries = []
    for video in videos:
        try:
            summaries.append(process(
                video, output_root, detector, loaded, similarity_extractor,
                similarity_size, options, device, device_text, args.max_frames,
            ))
        except Exception as error:
            summaries.append({"status": "failed", "video": str(video.path),
                              "error": f"{type(error).__name__}: {error}"})
            if not args.continue_on_error:
                raise

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "batch_summary.json").write_text(
        json.dumps({"videos": summaries}, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
