#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO trackerのIDごとに分類履歴を保持し、JSON設定に従って判定結果を描画する。"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict, deque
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

DEFAULT_ANOMALY_LABELS = {"cluster_disconnection", "hotspot"}
DEFAULT_ANOMALY_MIN_CONFIDENCE = 0.7
DEFAULT_MIN_VOTE_CONFIDENCE = 0.3
DEFAULT_VOTE_SELECTION_MODE = "threshold_all"  # "threshold_all" or "top1_anomaly_threshold"


@dataclass
class Panel:
    track_id: int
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
    left_index: int | None = None
    right_index: int | None = None
    left_similarity: float = 0.0
    right_similarity: float = 0.0
    neighbor_values: dict[str, float] = field(default_factory=dict)


@dataclass
class Prediction:
    label: str
    confidence: float


@dataclass
class ModelConfig:
    name: str
    checkpoint: Path
    display_name: str
    enabled: bool = True
    pretrained_yolo: str | None = None
    image_size: int | None = None
    feature_columns: list[str] | None = None
    checkpoint_format: str = "auto"
    scaler: Path | None = None
    colors: dict[str, tuple[int, int, int]] = field(default_factory=dict)


@dataclass
class LoadedModel:
    config: ModelConfig
    model: nn.Module
    labels: list[str]
    feature_columns: list[str]
    image_size: int
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    colors: dict[str, tuple[int, int, int]]


@dataclass
class VoteState:
    history: deque[tuple[str, float, int]]
    total_counts: Counter = field(default_factory=Counter)
    total_scores: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    last_seen_frame: int = -1
    observations: int = 0
    last_prediction: Prediction | None = None
    confirmed_label: str | None = None
    confirmed_frame: int | None = None
    confirmed_ratio: float = 0.0

    def add_batch(self, predictions: list[Prediction], frame_index: int, window: int) -> None:
        if not predictions:
            return
        for prediction in predictions:
            self.history.append((prediction.label, prediction.confidence, frame_index))
            self.total_counts[prediction.label] += 1
            self.total_scores[prediction.label] += prediction.confidence
        self.observations += 1
        self.last_seen_frame = frame_index
        self.last_prediction = max(predictions, key=lambda p: p.confidence)
        if window > 0:
            unique_frames = len({f for _, _, f in self.history})
            while unique_frames > window and self.history:
                oldest_frame = self.history[0][2]
                while self.history and self.history[0][2] == oldest_frame:
                    label, confidence, _ = self.history.popleft()
                    self.total_counts[label] -= 1
                    self.total_scores[label] -= confidence
                    if self.total_counts[label] <= 0:
                        del self.total_counts[label]
                        self.total_scores.pop(label, None)
                unique_frames -= 1

    @property
    def active_frames(self) -> int:
        if not self.history:
            return 0
        return len({f for _, _, f in self.history})

    def count(self, label: str) -> int:
        return int(self.total_counts.get(label, 0))

    def score(self, label: str) -> float:
        return float(self.total_scores.get(label, 0.0))

    def class_ratios(self, labels: list[str], method: str = "count") -> dict[str, float]:
        if method == "confidence_sum":
            total = float(sum(self.total_scores.values()))
            return {label: self.score(label) / total if total > 0 else 0.0 for label in labels}
        total = len(self.history)
        return {label: self.count(label) / total if total > 0 else 0.0 for label in labels}

    def winner(self, method: str, min_votes: int) -> tuple[str | None, float, int]:
        n_votes = len(self.history)
        n_frames = self.active_frames
        if n_frames < min_votes or not self.total_counts:
            return None, 0.0, n_votes
        if method == "confidence_sum":
            label = max(self.total_counts, key=lambda x: (self.total_scores[x], self.total_counts[x], x))
            denominator = sum(self.total_scores.values())
            ratio = self.total_scores[label] / denominator if denominator > 0 else 0.0
        elif method == "count":
            label = max(self.total_counts, key=lambda x: (self.total_counts[x], self.total_scores[x], x))
            ratio = self.total_counts[label] / n_votes
        else:
            raise ValueError("voting.methodは'count'または'confidence_sum'です")
        return label, float(ratio), n_votes


@dataclass
class DisplayDecision:
    label: str
    color: tuple[int, int, int]
    ratio: float
    vote_count: int
    rule_name: str
    confirmed: bool = False
    source_label: str | None = None


@dataclass
class FramePanelDrawRecord:
    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    state: VoteState | None
    snapshot_decision: DisplayDecision | None
    snapshot_prediction: Prediction | None
    snapshot_ratios: dict[str, float] | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO tracker ID単位の時系列履歴分類")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--video", type=Path, action="append", help="JSONのvideosを上書き。複数指定可")
    parser.add_argument("--model", action="append", help="使用する分類モデル名。複数指定可")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-example-config", type=Path)
    return parser.parse_args()


def resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def safe_name(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._") or "output"


def parse_color(value: Any, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if value is None:
        return default
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"色はOpenCVのBGR形式の3要素配列で指定してください: {value!r}")
    color = tuple(int(x) for x in value)
    if any(x < 0 or x > 255 for x in color):
        raise ValueError(f"色の値は0から255で指定してください: {value!r}")
    return color


def torch_device(text: str) -> torch.device:
    if text.lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{text.split(',')[0].strip()}")


def find_last_linear(module: nn.Module) -> tuple[str, nn.Linear]:
    found = [(name, layer) for name, layer in module.named_modules() if isinstance(layer, nn.Linear)]
    if not found:
        raise RuntimeError("YOLO分類モデル内にnn.Linearが見つかりません")
    return found[-1]


class ImageFeatureExtractor(nn.Module):
    def __init__(self, image_model: nn.Module, target_linear: nn.Linear):
        super().__init__()
        self.image_model = image_model
        self.captured: torch.Tensor | None = None
        self.handle = target_linear.register_forward_pre_hook(self._hook)

    def _hook(self, _module, inputs):
        self.captured = inputs[0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.captured = None
        _ = self.image_model(images)
        if self.captured is None:
            raise RuntimeError("分類ヘッド直前の画像特徴を取得できませんでした")
        return torch.flatten(self.captured, 1) if self.captured.ndim > 2 else self.captured


class YOLOFeatureExtractor(nn.Module):
    def __init__(self, pretrained_model_name: str):
        super().__init__()
        self.image_model = YOLO(str(pretrained_model_name)).model
        _, target_linear = find_last_linear(self.image_model)
        self.feature_dim = target_linear.in_features
        self.captured_feature: torch.Tensor | None = None
        self.hook_handle = target_linear.register_forward_pre_hook(self._capture)
        for parameter in self.image_model.parameters():
            parameter.requires_grad = False
        self.image_model.eval()

    def _capture(self, _module, inputs):
        feature = inputs[0]
        self.captured_feature = torch.flatten(feature, 1) if feature.ndim > 2 else feature

    def train(self, mode: bool = True):
        super().train(mode)
        self.image_model.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.captured_feature = None
        _ = self.image_model(images)
        if self.captured_feature is None:
            raise RuntimeError("分類Linear直前の特徴を取得できませんでした")
        return self.captured_feature


class PartialFusionHead(nn.Module):
    def __init__(self, image_dim: int, metadata_dim: int, num_classes: int):
        super().__init__()
        if metadata_dim > 0:
            self.meta = nn.Sequential(
                nn.Linear(metadata_dim, 32), nn.LayerNorm(32), nn.ReLU(),
                nn.Dropout(0.2), nn.Linear(32, 32), nn.ReLU(),
            )
            input_dim = image_dim + 32
        else:
            self.meta = None
            input_dim = image_dim
        self.cls = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(64, num_classes),
        )

    def forward(self, image_features, metadata):
        fused = image_features if self.meta is None else torch.cat([image_features, self.meta(metadata)], dim=1)
        return self.cls(fused)


class PartialFullModel(nn.Module):
    def __init__(self, extractor: YOLOFeatureExtractor, head: PartialFusionHead):
        super().__init__()
        self.extractor = extractor
        self.head = head

    def extract_image_features(self, images):
        return self.extractor(images)

    def classify_features(self, image_features, metadata):
        return self.head(image_features, metadata)

    def forward(self, images, metadata):
        return self.head(self.extractor(images), metadata)


def replace_module(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


class TwoStageFusionModel(nn.Module):
    def __init__(self, pretrained: str, metadata_dim: int, num_classes: int, device: torch.device):
        super().__init__()
        image_model = YOLO(str(pretrained)).model.to(device)
        linear_name, old_linear = find_last_linear(image_model)
        image_dim = old_linear.in_features
        replace_module(image_model, linear_name, nn.Linear(image_dim, num_classes).to(device))
        _, target_linear = find_last_linear(image_model)
        self.extractor = ImageFeatureExtractor(image_model, target_linear)
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 32), nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(32, 32), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(image_dim + 32, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(128, num_classes),
        )

    def extract_image_features(self, images):
        return self.extractor(images)

    def classify_features(self, image_features, metadata):
        return self.classifier(torch.cat([image_features, self.metadata_encoder(metadata)], dim=1))

    def forward(self, images, metadata):
        return self.classify_features(self.extract_image_features(images), metadata)


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        result = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        result = torch.load(path, map_location="cpu")
    if not isinstance(result, dict):
        raise TypeError(f"checkpointがdictではありません: {path}")
    return result


def load_scaler(checkpoint: dict[str, Any], config: ModelConfig) -> tuple[list[str], np.ndarray, np.ndarray]:
    info = checkpoint.get("scaler")
    if not isinstance(info, dict) and config.scaler is not None:
        info = json.loads(config.scaler.read_text(encoding="utf-8"))
    if not isinstance(info, dict):
        raise KeyError(f"Scalerがありません: {config.name}")
    columns = list(info["feature_columns"])
    if config.feature_columns is not None and list(config.feature_columns) != columns:
        raise ValueError(f"{config.name}: feature_columnsがScalerと一致しません。JSON={config.feature_columns}, Scaler={columns}")
    mean = np.asarray(info["mean"], dtype=np.float32)
    scale = np.asarray(info["scale"], dtype=np.float32)
    if mean.shape != (len(columns),) or scale.shape != (len(columns),):
        raise ValueError(f"{config.name}: Scaler次元が不正です")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError(f"{config.name}: ScalerにNaN/infがあります")
    return columns, mean, np.where(scale == 0, 1.0, scale)


def detect_checkpoint_format(checkpoint: dict[str, Any], requested: str) -> str:
    if requested != "auto":
        return requested
    keys = list(checkpoint.get("model_state_dict", {}))
    if any(k.startswith("metadata_encoder.") or k.startswith("classifier.") for k in keys):
        return "two_stage"
    if any(k.startswith(("extractor.", "head.", "e.", "h.")) for k in keys):
        return "partial"
    raise ValueError("checkpoint形式を自動判定できません。checkpoint_formatを指定してください")


def load_model(config: ModelConfig, device: torch.device) -> LoadedModel:
    checkpoint = load_checkpoint(config.checkpoint)
    columns, mean, scale = load_scaler(checkpoint, config)
    labels = list(checkpoint.get("labels", ["normal", "cluster_disconnection", "hotspot"]))
    pretrained = config.pretrained_yolo or checkpoint.get("pretrained_model", "yolo11n-cls.pt")
    image_size = int(config.image_size or checkpoint.get("image_size", 224))
    checkpoint_format = detect_checkpoint_format(checkpoint, config.checkpoint_format)
    if checkpoint_format == "two_stage":
        model = TwoStageFusionModel(str(pretrained), len(columns), len(labels), device).to(device)
    elif checkpoint_format == "partial":
        extractor = YOLOFeatureExtractor(str(pretrained)).to(device)
        model = PartialFullModel(extractor, PartialFusionHead(extractor.feature_dim, len(columns), len(labels)).to(device)).to(device)
    else:
        raise ValueError(f"未対応checkpoint_format: {checkpoint_format}")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise KeyError(f"model_state_dictがありません: {config.checkpoint}")
    if checkpoint_format == "partial":
        state = {
            (f"extractor.{k[2:]}" if k.startswith("e.") else f"head.{k[2:]}" if k.startswith("h.") else k): v
            for k, v in state.items()
        }
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if "target_linear" not in k]
    unexpected = [k for k in unexpected if "target_linear" not in k]
    if missing or unexpected:
        raise RuntimeError(f"{config.name}の復元に失敗しました。missing={missing}, unexpected={unexpected}")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    colors = dict(DEFAULT_COLORS)
    colors.update(config.colors)
    print(f"loaded: {config.name}, format={checkpoint_format}, features={columns}")
    return LoadedModel(config, model, labels, columns, image_size, mean, scale, colors)


def resize_rgb_with_cv2(image_rgb: np.ndarray, image_size: int) -> np.ndarray:
    if image_rgb.size == 0:
        raise ValueError("空のパネル画像です")
    h, w = image_rgb.shape[:2]
    interpolation = cv2.INTER_AREA if max(h, w) > image_size else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(image_rgb, (image_size, image_size), interpolation=interpolation))


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(image_rgb.transpose(2, 0, 1))).float().div_(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


def make_batch(panels: list[Panel], start: int, end: int, size: int, device: torch.device) -> torch.Tensor:
    items = [image_to_tensor(resize_rgb_with_cv2(p.crop_rgb, size)) for p in panels[start:end]]
    return torch.stack(items).to(device, non_blocking=True)


def panels_from_track_result(result, frame: np.ndarray, min_crop_size: int) -> list[Panel]:
    panels: list[Panel] = []
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return panels
    h, w = frame.shape[:2]
    xyxy = boxes.xyxy.detach().cpu().numpy()
    ids = boxes.id.detach().cpu().numpy().astype(int)
    confs = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.zeros(len(ids))
    for coords, track_id, confidence in zip(xyxy, ids, confs):
        x1, y1, x2, y2 = coords.astype(int)
        x1, y1 = int(np.clip(x1, 0, w - 1)), int(np.clip(y1, 0, h - 1))
        x2, y2 = int(np.clip(x2, x1 + 1, w)), int(np.clip(y2, y1 + 1, h))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or min(crop.shape[:2]) < min_crop_size:
            continue
        panels.append(Panel(int(track_id), x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2,
                            x2 - x1, y2 - y1, float(confidence), cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    return panels


def assign_rows(panels: list[Panel], multiplier: float) -> list[list[int]]:
    if not panels:
        return []
    tolerance = max(5.0, float(np.median([p.height for p in panels])) * multiplier)
    rows: list[list[int]] = []
    means: list[float] = []
    for index in sorted(range(len(panels)), key=lambda i: panels[i].cy):
        candidates = [(abs(panels[index].cy - mean), ri) for ri, mean in enumerate(means)
                      if abs(panels[index].cy - mean) <= tolerance]
        if candidates:
            _, row_id = min(candidates)
            rows[row_id].append(index)
            means[row_id] = float(np.mean([panels[i].cy for i in rows[row_id]]))
        else:
            rows.append([index])
            means.append(panels[index].cy)
    for row in rows:
        row.sort(key=lambda i: panels[i].cx)
    return rows


def assign_neighbors(panels: list[Panel], mode: str, tolerance: float) -> None:
    if mode == "global":
        groups = [sorted(range(len(panels)), key=lambda i: panels[i].cx)]
    elif mode == "row":
        groups = assign_rows(panels, tolerance)
    else:
        raise ValueError("runtime.neighbor_modeは'row'または'global'です")
    for group in groups:
        for pos, index in enumerate(group):
            panels[index].left_index = group[pos - 1] if pos > 0 else None
            panels[index].right_index = group[pos + 1] if pos + 1 < len(group) else None


def compute_similarities(extractor, panels: list[Panel], batch: int, device: torch.device,
                         image_size: int, no_neighbor: float) -> None:
    if not panels:
        return
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(panels), batch):
            chunks.append(extractor(make_batch(panels, start, min(start + batch, len(panels)), image_size, device)))
    x = torch.cat(chunks).float()
    cosine = (F.normalize(x, p=2, dim=1) @ F.normalize(x, p=2, dim=1).T).clamp(-1, 1).cpu().numpy()
    euclidean = torch.cdist(x, x, p=2).cpu().numpy()
    manhattan = torch.cdist(x, x, p=1).cpu().numpy()
    centered = x - x.mean(dim=1, keepdim=True)
    corr = ((centered / centered.norm(dim=1, keepdim=True).clamp_min(1e-12)) @
            (centered / centered.norm(dim=1, keepdim=True).clamp_min(1e-12)).T).clamp(-1, 1)
    pearson_distance = (1.0 - corr).cpu().numpy()

    def pair(matrix, i, j):
        return float(matrix[i, j]) if j is not None else float(no_neighbor)

    for i, panel in enumerate(panels):
        values = {
            "cosine_similarity": (pair(cosine, i, panel.left_index), pair(cosine, i, panel.right_index)),
            "euclidean_distance": (pair(euclidean, i, panel.left_index), pair(euclidean, i, panel.right_index)),
            "manhattan_distance": (pair(manhattan, i, panel.left_index), pair(manhattan, i, panel.right_index)),
            "pearson_distance": (pair(pearson_distance, i, panel.left_index), pair(pearson_distance, i, panel.right_index)),
        }
        panel.left_similarity, panel.right_similarity = values["cosine_similarity"]
        for metric, (left, right) in values.items():
            available = []
            if panel.left_index is not None:
                available.append(left)
            if panel.right_index is not None:
                available.append(right)
            nearest = (max(available) if metric == "cosine_similarity" else min(available)) if available else no_neighbor
            farthest = (min(available) if metric == "cosine_similarity" else max(available)) if available else no_neighbor
            mean = float(np.mean(available)) if available else no_neighbor
            panel.neighbor_values.update({
                f"left_{metric}": left, f"right_{metric}": right,
                f"nearest_neighbor_{metric}": float(nearest),
                f"farthest_neighbor_{metric}": float(farthest),
                f"mean_neighbor_{metric}": mean,
            })
        panel.neighbor_values.update({
            "max_neighbor_similarity": panel.neighbor_values["nearest_neighbor_cosine_similarity"],
            "max_neighbor_euclidean_similarity": panel.neighbor_values["nearest_neighbor_euclidean_distance"],
            "max_neighbor_manhattan_distance": panel.neighbor_values["farthest_neighbor_manhattan_distance"],
            "max_neighbor_pearson_distance": panel.neighbor_values["farthest_neighbor_pearson_distance"],
        })


def feature_value(name: str, panel: Panel, frame_width: int, frame_height: int) -> float:
    key = name.strip().lower()
    available = []
    if panel.left_index is not None:
        available.append(panel.left_similarity)
    if panel.right_index is not None:
        available.append(panel.right_similarity)
    maximum = max(available) if available else max(panel.left_similarity, panel.right_similarity)
    average = float(np.mean(available)) if available else maximum
    values = {
        "center_x": panel.cx, "center_y": panel.cy, "x": panel.cx, "y": panel.cy,
        "normalized_center_x": panel.cx / max(frame_width, 1),
        "normalized_center_y": panel.cy / max(frame_height, 1),
        "center_x_normalized": panel.cx / max(frame_width, 1),
        "center_y_normalized": panel.cy / max(frame_height, 1),
        "center_x_norm": panel.cx / max(frame_width, 1),
        "center_y_norm": panel.cy / max(frame_height, 1),
        "left_similarity": panel.left_similarity, "similarity_left": panel.left_similarity,
        "right_similarity": panel.right_similarity, "similarity_right": panel.right_similarity,
        "max_similarity": maximum, "max_neighbor_similarity": maximum,
        "mean_similarity": average,
        "panel_width": panel.width, "panel_height": panel.height,
        "panel_width_normalized": panel.width / max(frame_width, 1),
        "panel_height_normalized": panel.height / max(frame_height, 1),
    }
    values.update(panel.neighbor_values)
    if key not in values:
        raise KeyError(f"生成できない特徴量です: {name!r}. available={sorted(values)}")
    return float(values[key])


def predict(model: LoadedModel, panels: list[Panel], width: int, height: int,
            batch: int, device: torch.device,
            anomaly_labels: set[str] = DEFAULT_ANOMALY_LABELS,
            anomaly_min_confidence: float = DEFAULT_ANOMALY_MIN_CONFIDENCE,
            min_vote_confidence: float = DEFAULT_MIN_VOTE_CONFIDENCE,
            vote_selection_mode: str = DEFAULT_VOTE_SELECTION_MODE) -> list[list[Prediction]]:
    if not panels:
        return []
    raw = np.asarray([[feature_value(c, p, width, height) for c in model.feature_columns] for p in panels], np.float32)
    metadata = torch.from_numpy(((raw - model.scaler_mean) / model.scaler_scale).astype(np.float32)).to(device)
    normal_idx = model.labels.index("normal") if "normal" in model.labels else None
    output: list[list[Prediction]] = []
    with torch.inference_mode():
        for start in range(0, len(panels), batch):
            end = min(start + batch, len(panels))
            images = make_batch(panels, start, end, model.image_size, device)
            image_features = model.model.extract_image_features(images)
            logits = model.model.classify_features(image_features, metadata[start:end])
            probs = torch.softmax(logits, 1).cpu().numpy()
            for prob_row in probs:
                sorted_indices = np.argsort(prob_row)[::-1]
                top_idx = int(sorted_indices[0])
                top_label = model.labels[top_idx]
                top_score = float(prob_row[top_idx])

                if vote_selection_mode == "threshold_all":
                    # min_vote_confidence(例: 0.3)以上のクラスをすべて取得
                    panel_preds = [
                        Prediction(model.labels[int(idx)], float(prob_row[idx]))
                        for idx in sorted_indices
                        if float(prob_row[idx]) >= min_vote_confidence
                    ]
                    if not panel_preds:
                        panel_preds = [Prediction(top_label, top_score)]
                    output.append(panel_preds)

                elif vote_selection_mode == "top1_anomaly_threshold":
                    # 従来のTop-1 + 異常クラス閾値判定
                    if top_label in anomaly_labels and top_score < anomaly_min_confidence:
                        fallback_score = float(prob_row[normal_idx]) if normal_idx is not None else float(1.0 - top_score)
                        output.append([Prediction("normal", fallback_score)])
                    else:
                        output.append([Prediction(top_label, top_score)])
                else:
                    raise ValueError(f"未対応のvote_selection_modeです: {vote_selection_mode}")
    return output


def update_confirmation(state: VoteState, frame_index: int, labels: list[str], confirmation: dict[str, Any]) -> None:
    if not confirmation.get("enabled", False):
        return
    lock = bool(confirmation.get("lock_after_confirmation", True))
    if lock and state.confirmed_label is not None:
        return
    method = str(confirmation.get("ratio_method", "count"))
    if method not in {"count", "confidence_sum"}:
        raise ValueError("confirmation.ratio_methodは'count'または'confidence_sum'です")
    ratios = state.class_ratios(labels, method)
    default_min_votes = int(confirmation.get("min_votes", 1))
    n_frames = state.active_frames
    candidates = []
    for label, rule in confirmation.get("classes", {}).items():
        if label not in labels:
            raise ValueError(f"confirmation.classesに未知のクラスがあります: {label}")
        if not rule.get("enabled", True):
            continue
        threshold = float(rule.get("ratio", 1.0))
        min_votes = int(rule.get("min_votes", default_min_votes))
        min_count = int(rule.get("min_count", 1))
        if n_frames >= min_votes and state.count(label) >= min_count and ratios.get(label, 0.0) >= threshold:
            ratio = ratios[label]
            candidates.append((int(rule.get("priority", 100)), -(ratio - threshold), -ratio, label))
    if not candidates:
        if not lock:
            state.confirmed_label = None
            state.confirmed_frame = None
            state.confirmed_ratio = 0.0
        return
    selected = min(candidates)[3]
    if selected != state.confirmed_label:
        state.confirmed_frame = frame_index
    state.confirmed_label = selected
    state.confirmed_ratio = float(ratios[selected])


def rule_matches(rule: dict[str, Any], state: VoteState, ratios: dict[str, float],
                 majority_label: str | None, majority_ratio: float, vote_count: int) -> bool:
    n_frames = state.active_frames
    if n_frames < int(rule.get("min_votes", 0)):
        return False
    if rule.get("max_votes") is not None and n_frames > int(rule["max_votes"]):
        return False
    if rule.get("majority_label") is not None and majority_label != str(rule["majority_label"]):
        return False
    if rule.get("min_majority_ratio") is not None and majority_ratio < float(rule["min_majority_ratio"]):
        return False
    if rule.get("max_majority_ratio") is not None and majority_ratio > float(rule["max_majority_ratio"]):
        return False
    for label, threshold in rule.get("min_ratios", {}).items():
        if ratios.get(label, 0.0) < float(threshold):
            return False
    for label, threshold in rule.get("max_ratios", {}).items():
        if ratios.get(label, 0.0) > float(threshold):
            return False
    for label, threshold in rule.get("min_counts", {}).items():
        if state.count(label) < int(threshold):
            return False
    for label, threshold in rule.get("max_counts", {}).items():
        if state.count(label) > int(threshold):
            return False
    return True


def choose_display_decision(state: VoteState | None, model: LoadedModel,
                            voting: dict[str, Any], drawing: dict[str, Any],
                            anomaly_labels: set[str] = DEFAULT_ANOMALY_LABELS) -> DisplayDecision | None:
    method = str(voting.get("method", "count"))
    min_votes = int(voting.get("min_votes", 3))
    show_collecting = bool(drawing.get("show_collecting_panel", True))
    if state is None:
        return (DisplayDecision(str(drawing.get("collecting_label", "collecting")),
                                parse_color(drawing.get("collecting_color"), (0, 255, 255)),
                                0.0, 0, "collecting") if show_collecting else None)
    confirmation = voting.get("confirmation", {})
    if state.confirmed_label is not None and state.confirmed_label in anomaly_labels:
        label = state.confirmed_label
        return DisplayDecision(
            str(confirmation.get("display_labels", {}).get(label, label)),
            parse_color(confirmation.get("colors", {}).get(label), model.colors.get(label, (255, 255, 255))),
            state.confirmed_ratio, len(state.history), "confirmed", True, label)
    majority, ratio, count = state.winner(method, min_votes)
    if majority is None:
        return (DisplayDecision(str(drawing.get("collecting_label", "collecting")),
                                parse_color(drawing.get("collecting_color"), (0, 255, 255)),
                                0.0, count, "collecting") if show_collecting else None)
    if state.confirmed_label is not None:
        label = state.confirmed_label
        return DisplayDecision(
            str(confirmation.get("display_labels", {}).get(label, label)),
            parse_color(confirmation.get("colors", {}).get(label), model.colors.get(label, (255, 255, 255))),
            state.confirmed_ratio, count, "confirmed", True, label)
    rules_config = drawing.get("display_rules", {})
    if rules_config.get("enabled", False):
        ratio_method = str(rules_config.get("ratio_method", method))
        ratios = state.class_ratios(model.labels, ratio_method)
        indexed = sorted(enumerate(rules_config.get("rules", [])), key=lambda x: (int(x[1].get("priority", 100)), x[0]))
        for _, rule in indexed:
            if rule.get("enabled", True) and rule_matches(rule, state, ratios, majority, ratio, count):
                name = str(rule.get("name", "unnamed_rule"))
                return DisplayDecision(str(rule.get("display_label", name)),
                                       parse_color(rule.get("color"), model.colors.get(majority, (255, 255, 255))),
                                       ratio, count, name, False, majority)
    return DisplayDecision(majority, model.colors.get(majority, (255, 255, 255)), ratio, count, "majority", False, majority)


def resolve_retroactive_anomaly_decision(state: VoteState | None, model: LoadedModel,
                                         voting: dict[str, Any], drawing: dict[str, Any],
                                         anomaly_labels: set[str]) -> DisplayDecision | None:
    """異常クラスで確定したトラックについて、動画開始時から表示するための判定を返す。"""
    if state is None:
        return None
    if state.confirmed_label in anomaly_labels:
        return choose_display_decision(state, model, voting, drawing, anomaly_labels)
    final_decision = choose_display_decision(state, model, voting, drawing, anomaly_labels)
    if final_decision is not None:
        resolved_label = final_decision.source_label or final_decision.label
        if resolved_label in anomaly_labels:
            return final_decision
    return None


def draw_records(frame: np.ndarray, records: list[FramePanelDrawRecord], model: LoadedModel,
                 voting: dict[str, Any], drawing: dict[str, Any],
                 anomaly_labels: set[str]) -> np.ndarray:
    output = frame.copy()
    for rec in records:
        retro_decision = resolve_retroactive_anomaly_decision(rec.state, model, voting, drawing, anomaly_labels)
        decision = retro_decision if retro_decision is not None else rec.snapshot_decision
        if decision is None:
            continue
        color = decision.color
        cv2.rectangle(output, (rec.x1, rec.y1), (rec.x2, rec.y2), color, int(drawing.get("line_width", 2)))
        parts = []
        if drawing.get("show_id", True):
            parts.append(f"ID:{rec.track_id}")
        if decision.confirmed and drawing.get("show_confirmed_prefix", True):
            parts.append(str(drawing.get("confirmed_prefix", "CONFIRMED")))
        if drawing.get("show_majority_label", True):
            parts.append(decision.label)
        if drawing.get("show_vote_ratio", True):
            parts.append(f"vote:{decision.ratio:.2f}({decision.vote_count})")
        if drawing.get("show_current_prediction", False) and rec.snapshot_prediction:
            parts.append(f"now:{rec.snapshot_prediction.label}:{rec.snapshot_prediction.confidence:.2f}")
        if drawing.get("show_class_ratios", False) and rec.snapshot_ratios:
            parts.append(",".join(f"{label}:{rec.snapshot_ratios.get(label, 0.0):.2f}" for label in model.labels))
        if drawing.get("show_rule_name", False):
            parts.append(f"rule:{decision.rule_name}")
        text = " ".join(parts)
        if not text:
            continue
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = float(drawing.get("font_scale", 0.45))
        thickness = int(drawing.get("font_thickness", 1))
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        tx, ty = rec.x1, max(th + 5, rec.y1 - 4)
        if drawing.get("show_text_background", True):
            bg = parse_color(drawing.get("text_background_color"), (0, 0, 0))
            cv2.rectangle(output, (tx, ty - th - 5), (min(output.shape[1] - 1, tx + tw + 5), ty + baseline), bg, -1)
        cv2.putText(output, text, (tx + 2, ty - 2), font, scale, color, thickness, cv2.LINE_AA)
    return output


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def open_writer(path: Path, codec: str, fps: float, size: tuple[int, int]):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriterを開けません: {path}")
    return writer


def parse_models(data: dict[str, Any], base: Path, selected: list[str] | None) -> list[ModelConfig]:
    result: list[ModelConfig] = []
    selected_set = set(selected or [])
    configured_names = {str(raw["name"]) for raw in data.get("classification_models", [])}
    unknown = selected_set - configured_names
    if unknown:
        raise ValueError(f"存在しないモデル名: {sorted(unknown)}")
    for raw in data.get("classification_models", []):
        name = str(raw["name"])
        if not raw.get("enabled", True) or (selected_set and name not in selected_set):
            continue
        result.append(ModelConfig(
            name=name,
            checkpoint=resolve_path(raw["checkpoint"], base),
            display_name=str(raw.get("display_name", name)),
            pretrained_yolo=raw.get("pretrained_yolo"),
            image_size=int(raw["image_size"]) if raw.get("image_size") is not None else None,
            feature_columns=list(raw["feature_columns"]) if raw.get("feature_columns") is not None else None,
            checkpoint_format=str(raw.get("checkpoint_format", "auto")),
            scaler=resolve_path(raw["scaler"], base) if raw.get("scaler") else None,
            colors={k: parse_color(v, (255, 255, 255)) for k, v in raw.get("colors", {}).items()},
        ))
    if not result:
        raise ValueError("選択条件に一致するclassification_modelsがありません")
    return result


def load_similarity(path: Path, device: torch.device):
    core = YOLO(str(path)).model.to(device).eval()
    name, linear = find_last_linear(core)
    for p in core.parameters():
        p.requires_grad = False
    return ImageFeatureExtractor(core, linear).to(device).eval(), name, linear.in_features


def process_video(video: Path, output_root: Path, detector_path: Path, tracker: str,
                  models: list[LoadedModel], similarity_extractor, config: dict[str, Any],
                  device: torch.device, device_text: str) -> list[dict[str, Any]]:
    runtime = config.get("runtime", {})
    voting = config.get("voting", {})
    drawing = config.get("drawing", {})
    codec = str(runtime.get("codec", "mp4v"))
    classify_every = int(runtime.get("classify_every", 1))
    batch = int(runtime.get("batch", 64))
    if classify_every < 1 or batch < 1:
        raise ValueError("classify_everyとbatchは1以上です")
    anomaly_labels = set(voting.get("anomaly_labels", DEFAULT_ANOMALY_LABELS))
    anomaly_min_conf = float(voting.get("anomaly_min_confidence", DEFAULT_ANOMALY_MIN_CONFIDENCE))
    min_vote_conf = float(voting.get("min_vote_confidence", DEFAULT_MIN_VOTE_CONFIDENCE))
    vote_selection_mode = str(voting.get("vote_selection_mode", DEFAULT_VOTE_SELECTION_MODE))

    output_dir = output_root / safe_name(video.stem)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"動画情報が不正です: {video}")

    detector = YOLO(str(detector_path))
    active_states: dict[str, dict[int, VoteState]] = {m.config.name: {} for m in models}
    frame_draw_history: dict[str, list[list[FramePanelDrawRecord]]] = {m.config.name: [] for m in models}
    rows: list[dict[str, Any]] = []
    row_state_refs: list[tuple[dict[str, Any], VoteState, LoadedModel]] = []

    frame_index = 0
    max_frames = int(runtime.get("max_frames", 0))
    history_window = int(voting.get("window", 0))
    stale_after = int(voting.get("stale_after_frames", 300))
    similarity_size = int(config.get("similarity", {}).get("image_size", models[0].image_size))
    start_time = time.perf_counter()

    # Pass 1: トラッキング・推論・投票・確定判定を全フレームに対して実行
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames > 0 and frame_index >= max_frames):
                break
            results = detector.track(source=frame, persist=True, tracker=tracker,
                                     conf=float(runtime.get("det_conf", 0.25)),
                                     iou=float(runtime.get("det_iou", 0.45)),
                                     device=device_text, verbose=False)
            panels = panels_from_track_result(results[0], frame, int(runtime.get("min_crop_size", 10))) if results else []
            assign_neighbors(panels, str(runtime.get("neighbor_mode", "row")), float(runtime.get("row_tolerance", 0.65)))
            should_classify = frame_index % classify_every == 0
            if should_classify and panels and similarity_extractor is not None:
                compute_similarities(similarity_extractor, panels, batch, device, similarity_size,
                                     float(runtime.get("no_neighbor_value", 0.0)))
            if should_classify:
                for model in models:
                    predictions_list = predict(
                        model, panels, width, height, batch, device,
                        anomaly_labels=anomaly_labels,
                        anomaly_min_confidence=anomaly_min_conf,
                        min_vote_confidence=min_vote_conf,
                        vote_selection_mode=vote_selection_mode,
                    )
                    for panel, panel_preds in zip(panels, predictions_list):
                        state = active_states[model.config.name].setdefault(panel.track_id, VoteState(deque()))
                        state.add_batch(panel_preds, frame_index, history_window)
                        update_confirmation(state, frame_index, model.labels, voting.get("confirmation", {}))
                        majority, ratio, count = state.winner(str(voting.get("method", "count")), int(voting.get("min_votes", 3)))
                        decision = choose_display_decision(state, model, voting, drawing, anomaly_labels)
                        count_ratios = state.class_ratios(model.labels, "count")
                        conf_ratios = state.class_ratios(model.labels, "confidence_sum")
                        top_pred = panel_preds[0]
                        voted_labels_str = ",".join(f"{p.label}:{p.confidence:.2f}" for p in panel_preds)
                        row: dict[str, Any] = {
                            "video": str(video), "frame_index": frame_index, "timestamp_sec": frame_index / fps,
                            "model": model.config.name, "track_id": panel.track_id,
                            "current_label": top_pred.label, "current_confidence": top_pred.confidence,
                            "voted_labels": voted_labels_str,
                            "majority_label": majority or "", "majority_ratio": ratio, "vote_count": count,
                            "observed_frames": state.active_frames,
                            "confirmed": state.confirmed_label is not None,
                            "confirmed_label": state.confirmed_label or "",
                            "confirmed_frame": state.confirmed_frame if state.confirmed_frame is not None else "",
                            "confirmed_ratio": state.confirmed_ratio,
                            "display_label": decision.label if decision else "",
                            "display_rule": decision.rule_name if decision else "hidden",
                            "x1": panel.x1, "y1": panel.y1, "x2": panel.x2, "y2": panel.y2,
                            "left_similarity": panel.left_similarity, "right_similarity": panel.right_similarity,
                        }
                        for label in model.labels:
                            key = safe_name(label)
                            row[f"count_{key}"] = state.count(label)
                            row[f"ratio_{key}"] = count_ratios[label]
                            row[f"confidence_ratio_{key}"] = conf_ratios[label]
                        rows.append(row)
                        row_state_refs.append((row, state, model))

            for model in models:
                records: list[FramePanelDrawRecord] = []
                ratio_method = str(drawing.get("class_ratio_method", voting.get("method", "count")))
                for panel in panels:
                    state = active_states[model.config.name].get(panel.track_id)
                    snap_decision = choose_display_decision(state, model, voting, drawing, anomaly_labels)
                    snap_pred = state.last_prediction if state else None
                    snap_ratios = state.class_ratios(model.labels, ratio_method) if state else None
                    records.append(FramePanelDrawRecord(
                        track_id=panel.track_id,
                        x1=panel.x1, y1=panel.y1, x2=panel.x2, y2=panel.y2,
                        state=state,
                        snapshot_decision=snap_decision,
                        snapshot_prediction=snap_pred,
                        snapshot_ratios=snap_ratios,
                    ))
                frame_draw_history[model.config.name].append(records)

            if stale_after > 0:
                visible = {p.track_id for p in panels}
                for model_states in active_states.values():
                    for track_id in list(model_states):
                        if track_id not in visible and frame_index - model_states[track_id].last_seen_frame > stale_after:
                            del model_states[track_id]

            frame_index += 1
            if frame_index % 100 == 0:
                elapsed = time.perf_counter() - start_time
                print(f"{video.name} [Pass 1/2]: {frame_index} frames, {frame_index / max(elapsed, 1e-9):.2f} fps")
    finally:
        cap.release()

    # Pass 1 終了後、異常確定したトラックのCSV表示ラベルも最初から一致させる
    for row, state, model in row_state_refs:
        retro_decision = resolve_retroactive_anomaly_decision(state, model, voting, drawing, anomaly_labels)
        if retro_decision is not None:
            row["confirmed"] = True
            row["confirmed_label"] = retro_decision.source_label or retro_decision.label
            row["display_label"] = retro_decision.label
            row["display_rule"] = retro_decision.rule_name

    # Pass 2: 確定結果を反映して最初からラベルを描画・動画出力
    cap_draw = cv2.VideoCapture(str(video))
    if not cap_draw.isOpened():
        raise RuntimeError(f"描画用に動画を再度開けません: {video}")
    writers = {m.config.name: open_writer(output_dir / f"{m.config.name}.mp4", codec, fps, (width, height)) for m in models}
    try:
        for draw_idx in range(frame_index):
            ok, frame = cap_draw.read()
            if not ok:
                break
            for model in models:
                records = frame_draw_history[model.config.name][draw_idx]
                writers[model.config.name].write(draw_records(frame, records, model, voting, drawing, anomaly_labels))
            if (draw_idx + 1) % 100 == 0:
                elapsed = time.perf_counter() - start_time
                print(f"{video.name} [Pass 2/2]: {draw_idx + 1}/{frame_index} frames, {(draw_idx + 1) / max(elapsed, 1e-9):.2f} fps")
    finally:
        cap_draw.release()
        for writer in writers.values():
            writer.release()

    write_rows(output_dir / "predictions.csv", rows)
    elapsed = time.perf_counter() - start_time
    summary = {"video": str(video), "frames": frame_index, "fps": fps, "size": [width, height],
               "models": [m.config.name for m in models], "elapsed_sec": elapsed,
               "processing_fps": frame_index / max(elapsed, 1e-9), "voting": voting, "drawing": drawing}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def validate_config(data: dict[str, Any]) -> None:
    voting = data.get("voting", {})
    method = str(voting.get("method", "count"))
    if method not in {"count", "confidence_sum"}:
        raise ValueError("voting.methodは'count'または'confidence_sum'です")
    window = int(voting.get("window", 0))
    min_votes = int(voting.get("min_votes", 3))
    if window < 0 or min_votes < 1:
        raise ValueError("windowは0以上、min_votesは1以上です")
    if window > 0 and min_votes > window:
        raise ValueError("voting.min_votesがwindowを超えています")
    anomaly_min_conf = float(voting.get("anomaly_min_confidence", DEFAULT_ANOMALY_MIN_CONFIDENCE))
    if not (0.0 <= anomaly_min_conf <= 1.0):
        raise ValueError("voting.anomaly_min_confidenceは0.0から1.0で指定してください")
    min_vote_conf = float(voting.get("min_vote_confidence", DEFAULT_MIN_VOTE_CONFIDENCE))
    if not (0.0 <= min_vote_conf <= 1.0):
        raise ValueError("voting.min_vote_confidenceは0.0から1.0で指定してください")
    mode = str(voting.get("vote_selection_mode", DEFAULT_VOTE_SELECTION_MODE))
    if mode not in {"threshold_all", "top1_anomaly_threshold"}:
        raise ValueError("voting.vote_selection_modeは'threshold_all'または'top1_anomaly_threshold'です")


def main() -> None:
    args = parse_args()
    if args.write_example_config:
        args.write_example_config.parent.mkdir(parents=True, exist_ok=True)
        source = Path(__file__).with_name("tracker_majority_config.json")
        args.write_example_config.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"設定例を出力しました: {args.write_example_config}")
        if not args.config.exists():
            return
    config_path = args.config.expanduser().resolve()
    data = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(data)
    base = config_path.parent
    device_text = str(args.device or data.get("device", "0"))
    device = torch_device(device_text)
    detector_path = resolve_path(data["det_model"], base)
    tracker_value = str(data.get("tracker", "bytetrack.yaml"))
    tracker_candidate = base / tracker_value
    tracker = str(tracker_candidate.resolve()) if tracker_value.endswith((".yaml", ".yml")) and tracker_candidate.exists() else tracker_value
    output_root = resolve_path(data.get("output_dir", "outputs/tracker_majority"), base)
    raw_videos = args.video or data.get("videos", [])
    videos = [resolve_path(x, Path.cwd() if args.video else base) for x in raw_videos]
    model_configs = parse_models(data, base, args.model)
    required = [detector_path, *videos, *(m.checkpoint for m in model_configs), *(m.scaler for m in model_configs if m.scaler)]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    loaded = [load_model(m, device) for m in model_configs]
    coordinate_features = {"center_x", "center_y", "x", "y", "normalized_center_x", "normalized_center_y",
                           "center_x_normalized", "center_y_normalized", "center_x_norm", "center_y_norm",
                           "panel_width", "panel_height", "panel_width_normalized", "panel_height_normalized"}
    needs_similarity = any(any(c.lower() not in coordinate_features for c in m.feature_columns) for m in loaded)
    similarity_extractor = None
    if needs_similarity:
        similarity_path = resolve_path(data["similarity"]["model"], base)
        if not similarity_path.is_file():
            raise FileNotFoundError(similarity_path)
        similarity_extractor, linear_name, dim = load_similarity(similarity_path, device)
        print(f"類似度特徴: {linear_name}, dim={dim}")
    if args.dry_run:
        print("dry-run成功: 動画、モデル、特徴量列、Scaler、表示ルールを確認しました")
        return
    output_root.mkdir(parents=True, exist_ok=True)
    for video in videos:
        process_video(video, output_root, detector_path, tracker, loaded, similarity_extractor, data, device, device_text)


if __name__ == "__main__":
    main()