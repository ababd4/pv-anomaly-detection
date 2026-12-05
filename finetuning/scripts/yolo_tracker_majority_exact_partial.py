#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO trackerのIDごとに分類履歴を保持し、多数決結果を描画する。

- 検出・追跡はUltralytics YOLO track(persist=True)を使用
- IDごとに分類結果を蓄積し、最多クラス（または信頼度重み付き最多）を表示
- 融合分類checkpoint、特徴量列、Scalerの対応をJSONで厳密に検証
- パネル画像は必ずcv2.resizeしてからTensorへ変換
- 複数動画・複数分類モデルに対応
"""
from __future__ import annotations

import argparse
import csv
import json
import math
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
SIMILARITY_FEATURES = {
    "left_similarity", "right_similarity", "similarity_left", "similarity_right",
    "max_similarity", "max_neighbor_similarity", "mean_similarity",
}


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
    last_n: int = 3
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

    def add(self, prediction: Prediction, frame_index: int, window: int) -> None:
        item = (prediction.label, prediction.confidence, frame_index)
        self.history.append(item)
        self.total_counts[prediction.label] += 1
        self.total_scores[prediction.label] += prediction.confidence
        self.observations += 1
        self.last_seen_frame = frame_index
        self.last_prediction = prediction
        if window > 0:
            while len(self.history) > window:
                label, confidence, _ = self.history.popleft()
                self.total_counts[label] -= 1
                self.total_scores[label] -= confidence
                if self.total_counts[label] <= 0:
                    del self.total_counts[label]
                    self.total_scores.pop(label, None)

    def winner(self, method: str, min_votes: int) -> tuple[str | None, float, int]:
        n = len(self.history)
        if n < min_votes or not self.total_counts:
            return None, 0.0, n
        if method == "confidence_sum":
            label = max(self.total_counts, key=lambda x: (self.total_scores[x], self.total_counts[x], x))
            denominator = sum(self.total_scores.values())
            ratio = self.total_scores[label] / denominator if denominator > 0 else 0.0
        else:
            # 同数なら信頼度合計、それも同じならラベル名で決定し、実行ごとの揺れを防ぐ。
            label = max(self.total_counts, key=lambda x: (self.total_counts[x], self.total_scores[x], x))
            ratio = self.total_counts[label] / n
        return label, float(ratio), n


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO tracker ID単位の時系列多数決分類")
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


def torch_device(text: str) -> torch.device:
    if text.lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{text.split(',')[0].strip()}")


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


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
    """提示された学習コードと同じ属性名・モジュール構造で再構築する。"""
    def __init__(self, pretrained_model_name: str, last_n: int):
        super().__init__()
        self.image_model = YOLO(str(pretrained_model_name)).model
        _, self.target_linear = find_last_linear(self.image_model)
        self.feature_dim = self.target_linear.in_features
        self.captured = None
        self.target_linear.register_forward_pre_hook(self._hook)

        for parameter in self.image_model.parameters():
            parameter.requires_grad = False

        blocks = list(self.image_model.model)
        self.total_blocks = len(blocks)
        if not 1 <= last_n <= len(blocks):
            raise ValueError(f"last_n={last_n}, total_blocks={len(blocks)}")

        # 学習コードと同様に通常のlistとして保持する。
        # 各block自体はimage_model.modelにも登録済みなのでstate_dictには含まれる。
        self.trainable_blocks = blocks[-last_n:]
        for block in self.trainable_blocks:
            for parameter in block.parameters():
                parameter.requires_grad = True

        for parameter in self.target_linear.parameters():
            parameter.requires_grad = False

    def _hook(self, _module, inputs) -> None:
        value = inputs[0]
        self.captured = torch.flatten(value, 1) if value.ndim > 2 else value

    def train(self, mode: bool = True):
        super().train(mode)
        self.image_model.eval()
        if mode:
            for block in self.trainable_blocks:
                block.train()
            self.target_linear.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.captured = None
        self.image_model(x)
        if self.captured is None:
            raise RuntimeError("hook failed")
        return self.captured


class PartialFusionHead(nn.Module):
    """2本目の学習コードと同一構造。"""
    def __init__(self, image_dim: int, metadata_dim: int, num_classes: int):
        super().__init__()
        self.metadata_dim = metadata_dim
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
    """state_dictキーを extractor.* / head.* に合わせる。"""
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
    """1本目の2段階学習コードと同一のモジュール名・構造。"""
    def __init__(self, pretrained: str, metadata_dim: int, num_classes: int, device: torch.device):
        super().__init__()
        image_model = YOLO(str(pretrained)).model.to(device)
        linear_name, old_linear = find_last_linear(image_model)
        image_dim = old_linear.in_features
        new_linear = nn.Linear(image_dim, num_classes).to(device)
        replace_module(image_model, linear_name, new_linear)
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
        self.image_dim = image_dim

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


def _load_scaler(checkpoint: dict[str, Any], config: ModelConfig) -> tuple[list[str], np.ndarray, np.ndarray]:
    info = checkpoint.get("scaler")
    if not isinstance(info, dict) and config.scaler is not None:
        info = json.loads(config.scaler.read_text(encoding="utf-8"))
    if not isinstance(info, dict):
        # 1本目のstage2 checkpointにはscalerが埋め込まれていないため外部JSONが必要。
        raise KeyError(
            f"Scalerがありません: {config.name}. "
            "1本目の2段階モデルではclassification_models[].scalerにfeature_scaler.jsonを指定してください"
        )
    columns = list(info["feature_columns"])
    if config.feature_columns is not None and list(config.feature_columns) != columns:
        raise ValueError(
            f"{config.name}: feature_columnsがScalerと一致しません。\n"
            f"JSON={config.feature_columns}\nScaler={columns}"
        )
    mean = np.asarray(info["mean"], dtype=np.float32)
    scale = np.asarray(info["scale"], dtype=np.float32)
    if mean.shape != (len(columns),) or scale.shape != (len(columns),):
        raise ValueError(f"{config.name}: Scaler次元が不正です")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError(f"{config.name}: ScalerにNaN/infがあります")
    return columns, mean, np.where(scale == 0, 1.0, scale)


def _detect_checkpoint_format(checkpoint: dict[str, Any], requested: str) -> str:
    if requested != "auto":
        return requested
    state = checkpoint.get("model_state_dict", {})
    keys = list(state)
    if any(k.startswith("metadata_encoder.") or k.startswith("classifier.") for k in keys):
        return "two_stage"
    if any(k.startswith("extractor.") or k.startswith("head.") for k in keys):
        return "partial"
    raise ValueError("checkpoint形式を自動判定できません。checkpoint_formatを指定してください")


def _canonicalize_partial_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    """ラッパー由来の接頭辞だけを除去し、学習時のextractor/head名へ統一する。"""
    converted: dict[str, Any] = {}
    for original_key, value in state.items():
        key = original_key
        while key.startswith("module."):
            key = key[len("module."):]
        if key.startswith("model."):
            key = key[len("model."):]
        if key.startswith("e."):
            key = "extractor." + key[len("e."):]
        elif key.startswith("h."):
            key = "head." + key[len("h."):]
        if key in converted:
            raise KeyError(f"state_dictキー変換後に重複: {original_key} -> {key}")
        converted[key] = value
    return converted


def _state_diagnostics(model: nn.Module, state: dict[str, Any], name: str) -> None:
    expected = set(model.state_dict())
    actual = set(state)
    common = expected & actual
    print(f"checkpoint診断: {name}")
    print(f"  expected={len(expected)}, checkpoint={len(actual)}, matched={len(common)}")
    print(f"  match_ratio={len(common) / max(len(expected), 1):.2%}")
    if len(common) < max(1, len(expected) // 2):
        print("  checkpoint先頭キー:")
        for key in list(state)[:15]:
            print("   ", key)
        print("  model先頭キー:")
        for key in list(model.state_dict())[:15]:
            print("   ", key)


def load_model(config: ModelConfig, device: torch.device) -> LoadedModel:
    checkpoint = load_checkpoint(config.checkpoint)
    columns, mean, scale = _load_scaler(checkpoint, config)
    labels = list(checkpoint.get("labels", ["normal", "cluster_disconnection", "hotspot"]))
    # 提示されたbest.ptにはlabels/pretrained_model/image_size/last_nが保存されないため、
    # これらはJSON値（または学習コードと同じ既定値）を使用する。
    pretrained = config.pretrained_yolo or checkpoint.get("pretrained_model", "yolo11n-cls.pt")
    image_size = int(config.image_size or checkpoint.get("image_size", 224))
    checkpoint_format = _detect_checkpoint_format(checkpoint, config.checkpoint_format)

    if checkpoint_format == "two_stage":
        model = TwoStageFusionModel(str(pretrained), len(columns), len(labels), device).to(device)
    elif checkpoint_format == "partial":
        extractor = YOLOFeatureExtractor(str(pretrained), config.last_n).to(device)
        head = PartialFusionHead(extractor.feature_dim, len(columns), len(labels)).to(device)
        model = PartialFullModel(extractor, head).to(device)
    else:
        raise ValueError(f"未対応checkpoint_format: {checkpoint_format}")

    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise KeyError(f"model_state_dictがありません: {config.checkpoint}")
    if checkpoint_format == "partial":
        state = _canonicalize_partial_state_dict(state)
    _state_diagnostics(model, state, config.name)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # target_linearはimage_model内の最終Linearと同じModuleが別名でも登録されるため、
    # Ultralyticsの版差で生じる重複キーだけを許容する。
    missing = [k for k in missing if ".target_linear." not in k]
    unexpected = [k for k in unexpected if ".target_linear." not in k]
    if missing or unexpected:
        raise RuntimeError(
            f"{config.name} ({checkpoint_format}) の復元に失敗しました。\n"
            f"missing={missing}\nunexpected={unexpected}"
        )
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
    # RULE: Tensor化より前にcv2.resizeする。
    return np.ascontiguousarray(cv2.resize(image_rgb, (image_size, image_size), interpolation=interpolation))


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    array = np.ascontiguousarray(image_rgb.transpose(2, 0, 1))
    tensor = torch.from_numpy(array).float().div_(255.0)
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
        panels.append(Panel(
            int(track_id), x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2,
            x2 - x1, y2 - y1, float(confidence), cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
        ))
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
    groups = [sorted(range(len(panels)), key=lambda i: panels[i].cx)] if mode == "global" else assign_rows(panels, tolerance)
    for group in groups:
        for pos, index in enumerate(group):
            panels[index].left_index = group[pos - 1] if pos > 0 else None
            panels[index].right_index = group[pos + 1] if pos + 1 < len(group) else None


def compute_similarities(extractor, panels: list[Panel], batch: int, device: torch.device,
                         image_size: int, no_neighbor: float) -> None:
    """同一の埋め込みから各距離を一度だけ計算する。"""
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
    denom = centered.norm(dim=1, keepdim=True).clamp_min(1e-12)
    corr = ((centered / denom) @ (centered / denom).T).clamp(-1, 1)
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
            if panel.left_index is not None: available.append(left)
            if panel.right_index is not None: available.append(right)
            # similarityはmax、distanceは通常minが最も近い隣接パネル。
            nearest = (max(available) if metric == "cosine_similarity" else min(available)) if available else no_neighbor
            farthest = (min(available) if metric == "cosine_similarity" else max(available)) if available else no_neighbor
            mean = float(np.mean(available)) if available else no_neighbor
            panel.neighbor_values.update({
                f"left_{metric}": left, f"right_{metric}": right,
                f"nearest_neighbor_{metric}": float(nearest),
                f"farthest_neighbor_{metric}": float(farthest),
                f"mean_neighbor_{metric}": mean,
            })
        # 既存CSV名との互換エイリアス。学習時定義が別ならfeature_aliasesで上書きすること。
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
            batch: int, device: torch.device) -> list[Prediction]:
    if not panels:
        return []
    raw = np.asarray([[feature_value(c, p, width, height) for c in model.feature_columns] for p in panels], np.float32)
    metadata = torch.from_numpy(((raw - model.scaler_mean) / model.scaler_scale).astype(np.float32)).to(device)
    output: list[Prediction] = []
    with torch.inference_mode():
        for start in range(0, len(panels), batch):
            end = min(start + batch, len(panels))
            images = make_batch(panels, start, end, model.image_size, device)
            image_features = model.model.extract_image_features(images)
            logits = model.model.classify_features(image_features, metadata[start:end])
            scores, ids = torch.softmax(logits, 1).max(1)
            output.extend(Prediction(model.labels[int(i)], float(s)) for i, s in zip(ids.cpu(), scores.cpu()))
    return output


def draw(frame: np.ndarray, panels: list[Panel], states: dict[int, VoteState], model: LoadedModel,
         voting: dict[str, Any], drawing: dict[str, Any]) -> np.ndarray:
    output = frame.copy()
    method = str(voting.get("method", "count"))
    min_votes = int(voting.get("min_votes", 3))
    for panel in panels:
        state = states.get(panel.track_id)
        majority, ratio, n = state.winner(method, min_votes) if state else (None, 0.0, 0)
        label = majority or "collecting"
        color = model.colors.get(majority, tuple(drawing.get("collecting_color", [0, 255, 255])))
        cv2.rectangle(output, (panel.x1, panel.y1), (panel.x2, panel.y2), color, int(drawing.get("line_width", 2)))
        parts = []
        if drawing.get("show_id", True):
            parts.append(f"ID:{panel.track_id}")
        if drawing.get("show_majority_label", True):
            parts.append(label)
        if drawing.get("show_vote_ratio", True):
            parts.append(f"vote:{ratio:.2f}({n})")
        if drawing.get("show_current_prediction", False) and state and state.last_prediction:
            parts.append(f"now:{state.last_prediction.label}:{state.last_prediction.confidence:.2f}")
        text = " ".join(parts)
        if text:
            font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, float(drawing.get("font_scale", 0.45)), 1
            (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
            tx, ty = panel.x1, max(th + 5, panel.y1 - 4)
            cv2.rectangle(output, (tx, ty - th - 5), (min(output.shape[1] - 1, tx + tw + 5), ty + baseline), (0, 0, 0), -1)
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
    result = []
    selected_set = set(selected or [])
    for raw in data.get("classification_models", []):
        name = str(raw["name"])
        if not raw.get("enabled", True) or (selected_set and name not in selected_set):
            continue
        colors = {k: tuple(map(int, v)) for k, v in raw.get("colors", {}).items()}
        result.append(ModelConfig(
            name=name,
            checkpoint=resolve_path(raw["checkpoint"], base),
            display_name=str(raw.get("display_name", name)),
            pretrained_yolo=raw.get("pretrained_yolo"),
            image_size=int(raw["image_size"]) if raw.get("image_size") is not None else None,
            last_n=int(raw.get("last_n", 3)),
            feature_columns=list(raw["feature_columns"]) if raw.get("feature_columns") is not None else None,
            checkpoint_format=str(raw.get("checkpoint_format", "auto")),
            scaler=resolve_path(raw["scaler"], base) if raw.get("scaler") else None,
            colors=colors,
        ))
    if not result:
        raise ValueError("選択条件に一致するclassification_modelsがありません")
    unknown = selected_set - {x.name for x in result}
    if unknown:
        raise ValueError(f"存在しない、または無効なモデル名: {sorted(unknown)}")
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
    if classify_every < 1:
        raise ValueError("classify_everyは1以上です")
    batch = int(runtime.get("batch", 64))
    output_dir = output_root / safe_name(video.stem)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"動画情報が不正です: {video}")

    # 動画をまたいでtracker状態を持ち越さない。
    detector = YOLO(str(detector_path))
    writers = {m.config.name: open_writer(output_dir / f"{m.config.name}.mp4", codec, fps, (width, height)) for m in models}
    states: dict[str, dict[int, VoteState]] = {m.config.name: {} for m in models}
    rows: list[dict[str, Any]] = []
    frame_index = 0
    max_frames = int(runtime.get("max_frames", 0))
    history_window = int(voting.get("window", 0))
    stale_after = int(voting.get("stale_after_frames", 300))
    similarity_size = int(config.get("similarity", {}).get("image_size", models[0].image_size))
    start_time = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames > 0 and frame_index >= max_frames):
                break
            # trackerは毎フレーム更新する。分類だけをclassify_everyで間引く。
            results = detector.track(
                source=frame,
                persist=True,
                tracker=tracker,
                conf=float(runtime.get("det_conf", 0.25)),
                iou=float(runtime.get("det_iou", 0.45)),
                device=device_text,
                verbose=False,
            )
            panels = panels_from_track_result(results[0], frame, int(runtime.get("min_crop_size", 10))) if results else []
            assign_neighbors(panels, str(runtime.get("neighbor_mode", "row")), float(runtime.get("row_tolerance", 0.65)))

            should_classify = frame_index % classify_every == 0
            if should_classify and panels and similarity_extractor is not None:
                compute_similarities(
                    similarity_extractor, panels, batch, device, similarity_size,
                    float(runtime.get("no_neighbor_value", 0.0)),
                )
            if should_classify:
                for model in models:
                    predictions = predict(model, panels, width, height, batch, device)
                    for panel, prediction in zip(panels, predictions):
                        state = states[model.config.name].setdefault(panel.track_id, VoteState(deque()))
                        state.add(prediction, frame_index, history_window)
                        majority, ratio, count = state.winner(str(voting.get("method", "count")), int(voting.get("min_votes", 3)))
                        rows.append({
                            "video": str(video), "frame_index": frame_index, "timestamp_sec": frame_index / fps,
                            "model": model.config.name, "track_id": panel.track_id,
                            "current_label": prediction.label, "current_confidence": prediction.confidence,
                            "majority_label": majority or "", "majority_ratio": ratio, "vote_count": count,
                            "x1": panel.x1, "y1": panel.y1, "x2": panel.x2, "y2": panel.y2,
                            "left_similarity": panel.left_similarity, "right_similarity": panel.right_similarity,
                        })

            if stale_after > 0:
                visible = {p.track_id for p in panels}
                for model_states in states.values():
                    for track_id in list(model_states):
                        state = model_states[track_id]
                        if track_id not in visible and frame_index - state.last_seen_frame > stale_after:
                            del model_states[track_id]

            for model in models:
                writers[model.config.name].write(draw(frame, panels, states[model.config.name], model, voting, drawing))
            frame_index += 1
            if frame_index % 100 == 0:
                elapsed = time.perf_counter() - start_time
                print(f"{video.name}: {frame_index} frames, {frame_index / max(elapsed, 1e-9):.2f} fps")
    finally:
        cap.release()
        for writer in writers.values():
            writer.release()
    write_rows(output_dir / "predictions.csv", rows)
    summary = {
        "video": str(video), "frames": frame_index, "fps": fps, "size": [width, height],
        "models": [m.config.name for m in models], "elapsed_sec": time.perf_counter() - start_time,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def example_config() -> dict[str, Any]:
    return {
        "videos": ["input/test01.mp4"],
        "det_model": "models/panel_detector.pt",
        "tracker": "bytetrack.yaml",
        "similarity": {"model": "models/similarity.pt", "image_size": 224},
        "output_dir": "outputs/tracker_majority",
        "device": "0",
        "classification_models": [
            {
                "name": "cosine_xyz",
                "display_name": "座標+左右コサイン類似度",
                "checkpoint": "models/two_stage/stage2_fusion_head_only.pt",
                "checkpoint_format": "two_stage",
                "scaler": "models/two_stage/feature_scaler.json",
                "pretrained_yolo": "yolo11n-cls.pt",
                "image_size": 224,
                "feature_columns": ["center_x", "center_y", "max_similarity"],
                "enabled": True
            },
            {
                "name": "position_only",
                "display_name": "座標のみ",
                "checkpoint": "models/partial/epochs300/best.pt",
                "checkpoint_format": "partial",
                "feature_columns": ["max_neighbor_euclidean_similarity"],
                "enabled": False
            }
        ],
        "runtime": {
            "det_conf": 0.25, "det_iou": 0.45, "classify_every": 3, "batch": 64,
            "neighbor_mode": "row", "row_tolerance": 0.65, "no_neighbor_value": 0.0,
            "min_crop_size": 10, "codec": "mp4v", "max_frames": 0
        },
        "voting": {
            "method": "count", "window": 30, "min_votes": 3, "stale_after_frames": 300
        },
        "drawing": {
            "show_id": True, "show_majority_label": True, "show_vote_ratio": True,
            "show_current_prediction": False, "line_width": 2, "font_scale": 0.45,
            "collecting_color": [0, 255, 255]
        }
    }


def main() -> None:
    args = parse_args()
    if args.write_example_config:
        args.write_example_config.parent.mkdir(parents=True, exist_ok=True)
        args.write_example_config.write_text(json.dumps(example_config(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"設定例を出力しました: {args.write_example_config}")
    config_path = args.config.expanduser().resolve()
    data = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent
    device_text = str(args.device or data.get("device", "0"))
    device = torch_device(device_text)
    detector_path = resolve_path(data["det_model"], base)
    tracker_value = str(data.get("tracker", "bytetrack.yaml"))
    tracker = str(resolve_path(tracker_value, base)) if tracker_value.endswith((".yaml", ".yml")) and (base / tracker_value).exists() else tracker_value
    output_root = resolve_path(data.get("output_dir", "outputs/tracker_majority"), base)
    raw_videos = args.video or data.get("videos", [])
    videos = [resolve_path(x, Path.cwd() if args.video else base) for x in raw_videos]
    model_configs = parse_models(data, base, args.model)
    for path in [detector_path, *videos, *(m.checkpoint for m in model_configs)]:
        if not path.is_file():
            raise FileNotFoundError(path)
    loaded = [load_model(m, device) for m in model_configs]
    coordinate_features = {"center_x", "center_y", "x", "y", "normalized_center_x", "normalized_center_y", "center_x_normalized", "center_y_normalized", "center_x_norm", "center_y_norm", "panel_width", "panel_height", "panel_width_normalized", "panel_height_normalized"}
    needs_similarity = any(any(c.lower() not in coordinate_features for c in m.feature_columns) for m in loaded)
    similarity_extractor = None
    if needs_similarity:
        similarity_path = resolve_path(data["similarity"]["model"], base)
        if not similarity_path.is_file():
            raise FileNotFoundError(similarity_path)
        similarity_extractor, linear_name, dim = load_similarity(similarity_path, device)
        print(f"類似度特徴: {linear_name}, dim={dim}")
    if args.dry_run:
        print("dry-run成功: 動画、モデル、特徴量列、Scaler、状態辞書の設定を確認しました")
        return
    output_root.mkdir(parents=True, exist_ok=True)
    for video in videos:
        process_video(video, output_root, detector_path, tracker, loaded, similarity_extractor,
                      data, device, device_text)


if __name__ == "__main__":
    main()
