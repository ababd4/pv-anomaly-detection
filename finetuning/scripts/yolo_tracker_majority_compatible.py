#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
YOLO trackerのIDごとに分類履歴を保持し、履歴に基づく判定結果を描画する。

主な機能
- Ultralytics YOLO track(persist=True)による検出・追跡
- トラッキングIDごとに分類履歴を保持
- 単純多数決または信頼度合計による判定
- 指定割合を超えた異常クラスの確定
- 異常確定後の判定固定
- クラス比率に応じた細かな表示ラベル・色分け
- 未判定パネルの表示・非表示
- JSONによる表示ルールの変更
- 複数動画・複数分類モデルへの対応
- 融合分類checkpoint、特徴量列、Scalerの対応を検証
- パネル画像はcv2.resize後にTensorへ変換
"""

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

    neighbor_values: dict[str, float] = field(
        default_factory=dict
    )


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

    colors: dict[str, tuple[int, int, int]] = field(
        default_factory=dict
    )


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

    total_counts: Counter = field(
        default_factory=Counter
    )

    total_scores: dict[str, float] = field(
        default_factory=lambda: defaultdict(float)
    )

    last_seen_frame: int = -1
    observations: int = 0
    last_prediction: Prediction | None = None

    confirmed_label: str | None = None
    confirmed_frame: int | None = None
    confirmed_ratio: float = 0.0

    def add(
        self,
        prediction: Prediction,
        frame_index: int,
        window: int,
    ) -> None:
        item = (
            prediction.label,
            prediction.confidence,
            frame_index,
        )

        self.history.append(item)

        self.total_counts[prediction.label] += 1
        self.total_scores[prediction.label] += (
            prediction.confidence
        )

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

    def count(self, label: str) -> int:
        return int(
            self.total_counts.get(label, 0)
        )

    def score(self, label: str) -> float:
        return float(
            self.total_scores.get(label, 0.0)
        )

    def ratio(self, label: str) -> float:
        total = len(self.history)

        if total <= 0:
            return 0.0

        return self.count(label) / total

    def confidence_ratio(self, label: str) -> float:
        total_score = float(
            sum(self.total_scores.values())
        )

        if total_score <= 0:
            return 0.0

        return self.score(label) / total_score

    def class_ratios(
        self,
        labels: list[str],
        method: str = "count",
    ) -> dict[str, float]:
        if method == "confidence_sum":
            return {
                label: self.confidence_ratio(label)
                for label in labels
            }

        return {
            label: self.ratio(label)
            for label in labels
        }

    def winner(
        self,
        method: str,
        min_votes: int,
    ) -> tuple[str | None, float, int]:
        vote_count = len(self.history)

        if (
            vote_count < min_votes
            or not self.total_counts
        ):
            return None, 0.0, vote_count

        if method == "confidence_sum":
            label = max(
                self.total_counts,
                key=lambda name: (
                    self.total_scores[name],
                    self.total_counts[name],
                    name,
                ),
            )

            denominator = float(
                sum(self.total_scores.values())
            )

            ratio = (
                self.total_scores[label] / denominator
                if denominator > 0
                else 0.0
            )

        elif method == "count":
            label = max(
                self.total_counts,
                key=lambda name: (
                    self.total_counts[name],
                    self.total_scores[name],
                    name,
                ),
            )

            ratio = (
                self.total_counts[label] / vote_count
            )

        else:
            raise ValueError(
                "voting.methodは'count'または"
                "'confidence_sum'を指定してください"
            )

        return label, float(ratio), vote_count


@dataclass
class DisplayDecision:
    label: str
    color: tuple[int, int, int]
    ratio: float
    vote_count: int
    rule_name: str

    confirmed: bool = False
    source_label: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "YOLO tracker ID単位の時系列履歴分類"
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--video",
        type=Path,
        action="append",
        help=(
            "JSONのvideosを上書き。複数指定可能"
        ),
    )

    parser.add_argument(
        "--model",
        action="append",
        help=(
            "使用する分類モデル名。複数指定可能"
        ),
    )

    parser.add_argument(
        "--device",
        default=None,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--write-example-config",
        type=Path,
    )

    return parser.parse_args()


def resolve_path(
    value: str | Path,
    base: Path,
) -> Path:
    path = Path(value).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (base / path).resolve()


def safe_name(value: str) -> str:
    result = re.sub(
        r"[^0-9A-Za-z._-]+",
        "_",
        value,
    )

    return result.strip("._") or "output"


def parse_color(
    value: Any,
    default: tuple[int, int, int],
) -> tuple[int, int, int]:
    if value is None:
        return default

    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
    ):
        raise ValueError(
            "色はOpenCVのBGR形式の3要素配列で"
            f"指定してください: {value!r}"
        )

    color = tuple(
        int(component)
        for component in value
    )

    if any(
        component < 0 or component > 255
        for component in color
    ):
        raise ValueError(
            "色の値は0から255で指定してください: "
            f"{value!r}"
        )

    return color


def torch_device(text: str) -> torch.device:
    if (
        text.lower() == "cpu"
        or not torch.cuda.is_available()
    ):
        return torch.device("cpu")

    device_index = text.split(",")[0].strip()

    return torch.device(
        f"cuda:{device_index}"
    )


def find_last_linear(
    module: nn.Module,
) -> tuple[str, nn.Linear]:
    found = [
        (name, layer)
        for name, layer in module.named_modules()
        if isinstance(layer, nn.Linear)
    ]

    if not found:
        raise RuntimeError(
            "YOLO分類モデル内にnn.Linearが"
            "見つかりません"
        )

    return found[-1]


class ImageFeatureExtractor(nn.Module):
    def __init__(
        self,
        image_model: nn.Module,
        target_linear: nn.Linear,
    ):
        super().__init__()

        self.image_model = image_model
        self.captured: torch.Tensor | None = None

        self.handle = (
            target_linear.register_forward_pre_hook(
                self._hook
            )
        )

    def _hook(
        self,
        _module,
        inputs,
    ):
        self.captured = inputs[0]

    def forward(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        self.captured = None

        _ = self.image_model(images)

        if self.captured is None:
            raise RuntimeError(
                "分類ヘッド直前の画像特徴を"
                "取得できませんでした"
            )

        if self.captured.ndim > 2:
            return torch.flatten(
                self.captured,
                1,
            )

        return self.captured


class YOLOFeatureExtractor(nn.Module):
    def __init__(
        self,
        pretrained_model_name: str,
    ):
        super().__init__()

        self.image_model = YOLO(
            str(pretrained_model_name)
        ).model

        _, target_linear = find_last_linear(
            self.image_model
        )

        self.feature_dim = (
            target_linear.in_features
        )

        self.captured_feature: (
            torch.Tensor | None
        ) = None

        self.hook_handle = (
            target_linear.register_forward_pre_hook(
                self._capture
            )
        )

        for parameter in (
            self.image_model.parameters()
        ):
            parameter.requires_grad = False

        self.image_model.eval()

    def _capture(
        self,
        _module,
        inputs,
    ):
        feature = inputs[0]

        if feature.ndim > 2:
            feature = torch.flatten(
                feature,
                1,
            )

        self.captured_feature = feature

    def train(
        self,
        mode: bool = True,
    ):
        super().train(mode)

        self.image_model.eval()

        return self

    def forward(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        self.captured_feature = None

        _ = self.image_model(images)

        if self.captured_feature is None:
            raise RuntimeError(
                "分類Linear直前の特徴を"
                "取得できませんでした"
            )

        return self.captured_feature


class PartialFusionHead(nn.Module):
    def __init__(
        self,
        image_dim: int,
        metadata_dim: int,
        num_classes: int,
    ):
        super().__init__()

        self.metadata_dim = metadata_dim

        if metadata_dim > 0:
            self.meta = nn.Sequential(
                nn.Linear(metadata_dim, 32),
                nn.LayerNorm(32),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 32),
                nn.ReLU(),
            )

            input_dim = image_dim + 32

        else:
            self.meta = None
            input_dim = image_dim

        self.cls = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        image_features,
        metadata,
    ):
        if self.meta is None:
            fused = image_features
        else:
            encoded_metadata = self.meta(metadata)

            fused = torch.cat(
                [
                    image_features,
                    encoded_metadata,
                ],
                dim=1,
            )

        return self.cls(fused)


class PartialFullModel(nn.Module):
    def __init__(
        self,
        extractor: YOLOFeatureExtractor,
        head: PartialFusionHead,
    ):
        super().__init__()

        self.extractor = extractor
        self.head = head

    def extract_image_features(
        self,
        images,
    ):
        return self.extractor(images)

    def classify_features(
        self,
        image_features,
        metadata,
    ):
        return self.head(
            image_features,
            metadata,
        )

    def forward(
        self,
        images,
        metadata,
    ):
        return self.head(
            self.extractor(images),
            metadata,
        )


def replace_module(
    root: nn.Module,
    dotted_name: str,
    new_module: nn.Module,
) -> None:
    parts = dotted_name.split(".")
    parent = root

    for part in parts[:-1]:
        if part.isdigit():
            parent = parent[int(part)]
        else:
            parent = getattr(
                parent,
                part,
            )

    last = parts[-1]

    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(
            parent,
            last,
            new_module,
        )


class TwoStageFusionModel(nn.Module):
    def __init__(
        self,
        pretrained: str,
        metadata_dim: int,
        num_classes: int,
        device: torch.device,
    ):
        super().__init__()

        image_model = YOLO(
            str(pretrained)
        ).model.to(device)

        linear_name, old_linear = find_last_linear(
            image_model
        )

        image_dim = old_linear.in_features

        new_linear = nn.Linear(
            image_dim,
            num_classes,
        ).to(device)

        replace_module(
            image_model,
            linear_name,
            new_linear,
        )

        _, target_linear = find_last_linear(
            image_model
        )

        self.extractor = ImageFeatureExtractor(
            image_model,
            target_linear,
        )

        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Linear(image_dim + 32, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

        self.image_dim = image_dim

    def extract_image_features(
        self,
        images,
    ):
        return self.extractor(images)

    def classify_features(
        self,
        image_features,
        metadata,
    ):
        encoded_metadata = (
            self.metadata_encoder(metadata)
        )

        fused = torch.cat(
            [
                image_features,
                encoded_metadata,
            ],
            dim=1,
        )

        return self.classifier(fused)

    def forward(
        self,
        images,
        metadata,
    ):
        image_features = (
            self.extract_image_features(images)
        )

        return self.classify_features(
            image_features,
            metadata,
        )


def load_checkpoint(
    path: Path,
) -> dict[str, Any]:
    try:
        result = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        result = torch.load(
            path,
            map_location="cpu",
        )

    if not isinstance(result, dict):
        raise TypeError(
            f"checkpointがdictではありません: {path}"
        )

    return result


def load_scaler(
    checkpoint: dict[str, Any],
    config: ModelConfig,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
]:
    info = checkpoint.get("scaler")

    if (
        not isinstance(info, dict)
        and config.scaler is not None
    ):
        info = json.loads(
            config.scaler.read_text(
                encoding="utf-8"
            )
        )

    if not isinstance(info, dict):
        raise KeyError(
            f"Scalerがありません: {config.name}. "
            "two_stageモデルでは"
            "classification_models[].scalerに"
            "feature_scaler.jsonを指定してください"
        )

    columns = list(
        info["feature_columns"]
    )

    if (
        config.feature_columns is not None
        and list(config.feature_columns) != columns
    ):
        raise ValueError(
            f"{config.name}: feature_columnsが"
            "Scalerと一致しません。\n"
            f"JSON={config.feature_columns}\n"
            f"Scaler={columns}"
        )

    mean = np.asarray(
        info["mean"],
        dtype=np.float32,
    )

    scale = np.asarray(
        info["scale"],
        dtype=np.float32,
    )

    expected_shape = (
        len(columns),
    )

    if (
        mean.shape != expected_shape
        or scale.shape != expected_shape
    ):
        raise ValueError(
            f"{config.name}: Scaler次元が不正です"
        )

    if (
        not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
    ):
        raise ValueError(
            f"{config.name}: ScalerにNaNまたは"
            "infがあります"
        )

    scale = np.where(
        scale == 0,
        1.0,
        scale,
    )

    return columns, mean, scale


def detect_checkpoint_format(
    checkpoint: dict[str, Any],
    requested: str,
) -> str:
    if requested != "auto":
        return requested

    state = checkpoint.get(
        "model_state_dict",
        {},
    )

    keys = list(state)

    if any(
        key.startswith("metadata_encoder.")
        or key.startswith("classifier.")
        for key in keys
    ):
        return "two_stage"

    if any(
        key.startswith("extractor.")
        or key.startswith("head.")
        for key in keys
    ):
        return "partial"

    raise ValueError(
        "checkpoint形式を自動判定できません。"
        "checkpoint_formatを指定してください"
    )


def load_model(
    config: ModelConfig,
    device: torch.device,
) -> LoadedModel:
    checkpoint = load_checkpoint(
        config.checkpoint
    )

    columns, mean, scale = load_scaler(
        checkpoint,
        config,
    )

    labels = list(
        checkpoint.get(
            "labels",
            [
                "normal",
                "cluster_disconnection",
                "hotspot",
            ],
        )
    )

    pretrained = (
        config.pretrained_yolo
        or checkpoint.get(
            "pretrained_model",
            "yolo11n-cls.pt",
        )
    )

    image_size = int(
        config.image_size
        or checkpoint.get(
            "image_size",
            224,
        )
    )

    checkpoint_format = (
        detect_checkpoint_format(
            checkpoint,
            config.checkpoint_format,
        )
    )

    if checkpoint_format == "two_stage":
        model = TwoStageFusionModel(
            str(pretrained),
            len(columns),
            len(labels),
            device,
        ).to(device)

    elif checkpoint_format == "partial":
        extractor = YOLOFeatureExtractor(
            str(pretrained)
        ).to(device)

        head = PartialFusionHead(
            extractor.feature_dim,
            len(columns),
            len(labels),
        ).to(device)

        model = PartialFullModel(
            extractor,
            head,
        ).to(device)

    else:
        raise ValueError(
            "未対応checkpoint_format: "
            f"{checkpoint_format}"
        )

    state = checkpoint.get(
        "model_state_dict"
    )

    if not isinstance(state, dict):
        raise KeyError(
            "model_state_dictがありません: "
            f"{config.checkpoint}"
        )

    missing, unexpected = (
        model.load_state_dict(
            state,
            strict=False,
        )
    )

    ignorable = (
        "target_linear",
    )

    missing = [
        key
        for key in missing
        if not any(
            name in key
            for name in ignorable
        )
    ]

    unexpected = [
        key
        for key in unexpected
        if not any(
            name in key
            for name in ignorable
        )
    ]

    if missing or unexpected:
        raise RuntimeError(
            f"{config.name} ({checkpoint_format}) "
            "の復元に失敗しました。\n"
            f"missing={missing}\n"
            f"unexpected={unexpected}"
        )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    colors = dict(DEFAULT_COLORS)
    colors.update(config.colors)

    print(
        f"loaded: {config.name}, "
        f"format={checkpoint_format}, "
        f"features={columns}"
    )

    return LoadedModel(
        config=config,
        model=model,
        labels=labels,
        feature_columns=columns,
        image_size=image_size,
        scaler_mean=mean,
        scaler_scale=scale,
        colors=colors,
    )


def resize_rgb_with_cv2(
    image_rgb: np.ndarray,
    image_size: int,
) -> np.ndarray:
    if image_rgb.size == 0:
        raise ValueError(
            "空のパネル画像です"
        )

    height, width = image_rgb.shape[:2]

    if max(height, width) > image_size:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR

    resized = cv2.resize(
        image_rgb,
        (image_size, image_size),
        interpolation=interpolation,
    )

    return np.ascontiguousarray(
        resized
    )


def image_to_tensor(
    image_rgb: np.ndarray,
) -> torch.Tensor:
    array = np.ascontiguousarray(
        image_rgb.transpose(
            2,
            0,
            1,
        )
    )

    tensor = (
        torch.from_numpy(array)
        .float()
        .div_(255.0)
    )

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    return (
        tensor - mean
    ) / std


def make_batch(
    panels: list[Panel],
    start: int,
    end: int,
    size: int,
    device: torch.device,
) -> torch.Tensor:
    items = [
        image_to_tensor(
            resize_rgb_with_cv2(
                panel.crop_rgb,
                size,
            )
        )
        for panel in panels[start:end]
    ]

    return torch.stack(
        items
    ).to(
        device,
        non_blocking=True,
    )


def panels_from_track_result(
    result,
    frame: np.ndarray,
    min_crop_size: int,
) -> list[Panel]:
    panels: list[Panel] = []

    boxes = result.boxes

    if (
        boxes is None
        or boxes.id is None
    ):
        return panels

    frame_height, frame_width = frame.shape[:2]

    xyxy = (
        boxes.xyxy
        .detach()
        .cpu()
        .numpy()
    )

    ids = (
        boxes.id
        .detach()
        .cpu()
        .numpy()
        .astype(int)
    )

    if boxes.conf is not None:
        confidences = (
            boxes.conf
            .detach()
            .cpu()
            .numpy()
        )
    else:
        confidences = np.zeros(
            len(ids)
        )

    for (
        coordinates,
        track_id,
        confidence,
    ) in zip(
        xyxy,
        ids,
        confidences,
    ):
        x1, y1, x2, y2 = (
            coordinates.astype(int)
        )

        x1 = int(
            np.clip(
                x1,
                0,
                frame_width - 1,
            )
        )

        y1 = int(
            np.clip(
                y1,
                0,
                frame_height - 1,
            )
        )

        x2 = int(
            np.clip(
                x2,
                x1 + 1,
                frame_width,
            )
        )

        y2 = int(
            np.clip(
                y2,
                y1 + 1,
                frame_height,
            )
        )

        crop = frame[
            y1:y2,
            x1:x2,
        ]

        if (
            crop.size == 0
            or min(crop.shape[:2]) < min_crop_size
        ):
            continue

        crop_rgb = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2RGB,
        )

        panels.append(
            Panel(
                track_id=int(track_id),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                cx=(x1 + x2) / 2,
                cy=(y1 + y2) / 2,
                width=x2 - x1,
                height=y2 - y1,
                det_conf=float(confidence),
                crop_rgb=crop_rgb,
            )
        )

    return panels


def assign_rows(
    panels: list[Panel],
    multiplier: float,
) -> list[list[int]]:
    if not panels:
        return []

    median_height = float(
        np.median(
            [
                panel.height
                for panel in panels
            ]
        )
    )

    tolerance = max(
        5.0,
        median_height * multiplier,
    )

    rows: list[list[int]] = []
    row_means: list[float] = []

    sorted_indices = sorted(
        range(len(panels)),
        key=lambda index: panels[index].cy,
    )

    for index in sorted_indices:
        candidates = [
            (
                abs(
                    panels[index].cy
                    - row_mean
                ),
                row_index,
            )
            for row_index, row_mean
            in enumerate(row_means)
            if abs(
                panels[index].cy
                - row_mean
            ) <= tolerance
        ]

        if candidates:
            _, row_index = min(candidates)

            rows[row_index].append(index)

            row_means[row_index] = float(
                np.mean(
                    [
                        panels[item].cy
                        for item
                        in rows[row_index]
                    ]
                )
            )

        else:
            rows.append([index])
            row_means.append(
                panels[index].cy
            )

    for row in rows:
        row.sort(
            key=lambda index: panels[index].cx
        )

    return rows


def assign_neighbors(
    panels: list[Panel],
    mode: str,
    tolerance: float,
) -> None:
    if mode == "global":
        groups = [
            sorted(
                range(len(panels)),
                key=lambda index: (
                    panels[index].cx
                ),
            )
        ]

    elif mode == "row":
        groups = assign_rows(
            panels,
            tolerance,
        )

    else:
        raise ValueError(
            "runtime.neighbor_modeは"
            "'row'または'global'です"
        )

    for group in groups:
        for position, index in enumerate(group):
            if position > 0:
                panels[index].left_index = (
                    group[position - 1]
                )
            else:
                panels[index].left_index = None

            if position + 1 < len(group):
                panels[index].right_index = (
                    group[position + 1]
                )
            else:
                panels[index].right_index = None


def compute_similarities(
    extractor,
    panels: list[Panel],
    batch: int,
    device: torch.device,
    image_size: int,
    no_neighbor: float,
) -> None:
    if not panels:
        return

    chunks: list[torch.Tensor] = []

    with torch.inference_mode():
        for start in range(
            0,
            len(panels),
            batch,
        ):
            end = min(
                start + batch,
                len(panels),
            )

            images = make_batch(
                panels,
                start,
                end,
                image_size,
                device,
            )

            chunks.append(
                extractor(images)
            )

    embeddings = torch.cat(
        chunks
    ).float()

    normalized = F.normalize(
        embeddings,
        p=2,
        dim=1,
    )

    cosine = (
        normalized
        @ normalized.T
    ).clamp(
        -1,
        1,
    ).cpu().numpy()

    euclidean = torch.cdist(
        embeddings,
        embeddings,
        p=2,
    ).cpu().numpy()

    manhattan = torch.cdist(
        embeddings,
        embeddings,
        p=1,
    ).cpu().numpy()

    centered = (
        embeddings
        - embeddings.mean(
            dim=1,
            keepdim=True,
        )
    )

    denominator = centered.norm(
        dim=1,
        keepdim=True,
    ).clamp_min(
        1e-12
    )

    normalized_centered = (
        centered / denominator
    )

    correlation = (
        normalized_centered
        @ normalized_centered.T
    ).clamp(
        -1,
        1,
    )

    pearson_distance = (
        1.0 - correlation
    ).cpu().numpy()

    def pair(
        matrix: np.ndarray,
        index: int,
        neighbor_index: int | None,
    ) -> float:
        if neighbor_index is None:
            return float(no_neighbor)

        return float(
            matrix[
                index,
                neighbor_index,
            ]
        )

    for index, panel in enumerate(panels):
        metric_values = {
            "cosine_similarity": (
                pair(
                    cosine,
                    index,
                    panel.left_index,
                ),
                pair(
                    cosine,
                    index,
                    panel.right_index,
                ),
            ),
            "euclidean_distance": (
                pair(
                    euclidean,
                    index,
                    panel.left_index,
                ),
                pair(
                    euclidean,
                    index,
                    panel.right_index,
                ),
            ),
            "manhattan_distance": (
                pair(
                    manhattan,
                    index,
                    panel.left_index,
                ),
                pair(
                    manhattan,
                    index,
                    panel.right_index,
                ),
            ),
            "pearson_distance": (
                pair(
                    pearson_distance,
                    index,
                    panel.left_index,
                ),
                pair(
                    pearson_distance,
                    index,
                    panel.right_index,
                ),
            ),
        }

        (
            panel.left_similarity,
            panel.right_similarity,
        ) = metric_values[
            "cosine_similarity"
        ]

        for metric, (
            left_value,
            right_value,
        ) in metric_values.items():
            available: list[float] = []

            if panel.left_index is not None:
                available.append(left_value)

            if panel.right_index is not None:
                available.append(right_value)

            if available:
                if metric == "cosine_similarity":
                    nearest = max(available)
                    farthest = min(available)
                else:
                    nearest = min(available)
                    farthest = max(available)

                mean_value = float(
                    np.mean(available)
                )

            else:
                nearest = no_neighbor
                farthest = no_neighbor
                mean_value = no_neighbor

            panel.neighbor_values.update(
                {
                    f"left_{metric}": left_value,
                    f"right_{metric}": right_value,
                    (
                        f"nearest_neighbor_{metric}"
                    ): float(nearest),
                    (
                        f"farthest_neighbor_{metric}"
                    ): float(farthest),
                    (
                        f"mean_neighbor_{metric}"
                    ): float(mean_value),
                }
            )

        panel.neighbor_values.update(
            {
                    "max_neighbor_similarity": (
                    panel.neighbor_values[
                        "nearest_neighbor_"
                        "cosine_similarity"
                    ]
                ),
                (
                    "max_neighbor_"
                    "euclidean_similarity"
                ): (
                    panel.neighbor_values[
                        "nearest_neighbor_"
                        "euclidean_distance"
                    ]
                ),
                (
                    "max_neighbor_"
                    "manhattan_distance"
                ): (
                    panel.neighbor_values[
                        "farthest_neighbor_"
                        "manhattan_distance"
                    ]
                ),
                (
                    "max_neighbor_"
                    "pearson_distance"
                ): (
                    panel.neighbor_values[
                        "farthest_neighbor_"
                        "pearson_distance"
                    ]
                ),
            }
        )


def feature_value(
    name: str,
    panel: Panel,
    frame_width: int,
    frame_height: int,
) -> float:
    key = name.strip().lower()

    available: list[float] = []

    if panel.left_index is not None:
        available.append(
            panel.left_similarity
        )

    if panel.right_index is not None:
        available.append(
            panel.right_similarity
        )

    if available:
        maximum = max(available)
        average = float(
            np.mean(available)
        )
    else:
        maximum = max(
            panel.left_similarity,
            panel.right_similarity,
        )

        average = maximum

    normalized_center_x = (
        panel.cx / max(frame_width, 1)
    )

    normalized_center_y = (
        panel.cy / max(frame_height, 1)
    )

    values = {
        "center_x": panel.cx,
        "center_y": panel.cy,
        "x": panel.cx,
        "y": panel.cy,

        "normalized_center_x": (
            normalized_center_x
        ),
        "normalized_center_y": (
            normalized_center_y
        ),

        "center_x_normalized": (
            normalized_center_x
        ),
        "center_y_normalized": (
            normalized_center_y
        ),

        "center_x_norm": (
            normalized_center_x
        ),
        "center_y_norm": (
            normalized_center_y
        ),

        "left_similarity": (
            panel.left_similarity
        ),
        "similarity_left": (
            panel.left_similarity
        ),

        "right_similarity": (
            panel.right_similarity
        ),
        "similarity_right": (
            panel.right_similarity
        ),

        "max_similarity": maximum,
        "max_neighbor_similarity": maximum,
        "mean_similarity": average,

        "panel_width": panel.width,
        "panel_height": panel.height,

        "panel_width_normalized": (
            panel.width
            / max(frame_width, 1)
        ),
        "panel_height_normalized": (
            panel.height
            / max(frame_height, 1)
        ),
    }

    values.update(
        panel.neighbor_values
    )

    if key not in values:
        raise KeyError(
            "生成できない特徴量です: "
            f"{name!r}. "
            f"available={sorted(values)}"
        )

    return float(
        values[key]
    )


def predict(
    model: LoadedModel,
    panels: list[Panel],
    width: int,
    height: int,
    batch: int,
    device: torch.device,
) -> list:
    if not panels:
        return []

    raw = np.asarray(
        [
            [
                feature_value(
                    column,
                    panel,
                    width,
                    height,
                )
                for column
                in model.feature_columns
            ]
            for panel in panels
        ],
        dtype=np.float32,
    )

    normalized_metadata = (
        raw - model.scaler_mean
    ) / model.scaler_scale

    metadata = torch.from_numpy(
        normalized_metadata.astype(
            np.float32
        )
    ).to(device)

    output: list[Prediction] = []

    with torch.inference_mode():
        for start in range(
            0,
            len(panels),
            batch,
        ):
            end = min(
                start + batch,
                len(panels),
            )

            images = make_batch(
                panels,
                start,
                end,
                model.image_size,
                device,
            )

            image_features = (
                model.model
                .extract_image_features(images)
            )

            logits = (
                model.model
                .classify_features(
                    image_features,
                    metadata[start:end],
                )
            )

            scores, class_ids = (
                torch.softmax(
                    logits,
                    dim=1,
                ).max(dim=1)
            )

            for class_id, score in zip(
                class_ids.cpu(),
                scores.cpu(),
            ):
                output.append(
                    Prediction(
                        label=model.labels[
                            int(class_id)
                        ],
                        confidence=float(score),
                    )
                )

    return output


def update_confirmation(
    state: VoteState,
    frame_index: int,
    labels: list[str],
    confirmation: dict[str, Any],
) -> None:
    if not confirmation.get(
        "enabled",
        False,
    ):
        return

    lock_after_confirmation = bool(
        confirmation.get(
            "lock_after_confirmation",
            True,
        )
    )

    if (
        lock_after_confirmation
        and state.confirmed_label is not None
    ):
        return

    default_min_votes = int(
        confirmation.get(
            "min_votes",
            1,
        )
    )

    ratio_method = str(
        confirmation.get(
            "ratio_method",
            "count",
        )
    )

    if ratio_method not in {
        "count",
        "confidence_sum",
    }:
        raise ValueError(
            "confirmation.ratio_methodは"
            "'count'または'confidence_sum'です"
        )

    class_ratios = state.class_ratios(
        labels,
        ratio_method,
    )

    class_rules = confirmation.get(
        "classes",
        {},
    )

    candidates: list[
        tuple[int, float, float, str]
    ] = []

    for label, rule in class_rules.items():
        if label not in labels:
            raise ValueError(
                "confirmation.classesに未知の"
                f"クラスがあります: {label!r}. "
                f"labels={labels}"
            )

        if not isinstance(rule, dict):
            raise TypeError(
                "confirmation.classes."
                f"{label}は辞書で指定してください"
            )

        if not rule.get(
            "enabled",
            True,
        ):
            continue

        threshold = float(
            rule.get(
                "ratio",
                1.0,
            )
        )

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"{label}の確定閾値は"
                f"0から1です: {threshold}"
            )

        class_min_votes = int(
            rule.get(
                "min_votes",
                default_min_votes,
            )
        )

        class_min_count = int(
            rule.get(
                "min_count",
                1,
            )
        )

        priority = int(
            rule.get(
                "priority",
                100,
            )
        )

        if len(state.history) < class_min_votes:
            continue

        if state.count(label) < class_min_count:
            continue

        ratio = float(
            class_ratios.get(
                label,
                0.0,
            )
        )

        if ratio >= threshold:
            excess = ratio - threshold

            candidates.append(
                (
                    priority,
                    -excess,
                    -ratio,
                    label,
                )
            )

    if not candidates:
        if (
            not lock_after_confirmation
            and state.confirmed_label is not None
        ):
            state.confirmed_label = None
            state.confirmed_frame = None
            state.confirmed_ratio = 0.0

        return

    _, _, _, selected_label = min(
        candidates
    )

    if state.confirmed_label != selected_label:
        state.confirmed_frame = frame_index

    state.confirmed_label = selected_label

    state.confirmed_ratio = float(
        class_ratios.get(
            selected_label,
            0.0,
        )
    )


def rule_matches(
    rule: dict[str, Any],
    state: VoteState,
    ratios: dict[str, float],
    majority_label: str | None,
    majority_ratio: float,
    vote_count: int,
) -> bool:
    min_votes = int(
        rule.get(
            "min_votes",
            0,
        )
    )

    if vote_count < min_votes:
        return False

    max_votes = rule.get(
        "max_votes"
    )

    if (
        max_votes is not None
        and vote_count > int(max_votes)
    ):
        return False

    required_majority = rule.get(
        "majority_label"
    )

    if (
        required_majority is not None
        and majority_label != str(
            required_majority
        )
    ):
        return False

    min_majority_ratio = rule.get(
        "min_majority_ratio"
    )

    if (
        min_majority_ratio is not None
        and majority_ratio
        < float(min_majority_ratio)
    ):
        return False

    max_majority_ratio = rule.get(
        "max_majority_ratio"
    )

    if (
        max_majority_ratio is not None
        and majority_ratio
        > float(max_majority_ratio)
    ):
        return False

    min_ratios = rule.get(
        "min_ratios",
        {},
    )

    for label, threshold in min_ratios.items():
        if (
            ratios.get(label, 0.0)
            < float(threshold)
        ):
            return False

    max_ratios = rule.get(
        "max_ratios",
        {},
    )

    for label, threshold in max_ratios.items():
        if (
            ratios.get(label, 0.0)
            > float(threshold)
        ):
            return False

    min_counts = rule.get(
        "min_counts",
        {},
    )

    for label, threshold in min_counts.items():
        if (
            state.count(label)
            < int(threshold)
        ):
            return False

    max_counts = rule.get(
        "max_counts",
        {},
    )

    for label, threshold in max_counts.items():
        if (
            state.count(label)
            > int(threshold)
        ):
            return False

    return True


def choose_display_decision(
    state: VoteState | None,
    model: LoadedModel,
    voting: dict[str, Any],
    drawing: dict[str, Any],
) -> DisplayDecision | None:
    min_votes = int(
        voting.get(
            "min_votes",
            3,
        )
    )

    method = str(
        voting.get(
            "method",
            "count",
        )
    )

    show_collecting_panel = bool(
        drawing.get(
            "show_collecting_panel",
            True,
        )
    )

    if state is None:
        if not show_collecting_panel:
            return None

        return DisplayDecision(
            label=str(
                drawing.get(
                    "collecting_label",
                    "collecting",
                )
            ),
            color=parse_color(
                drawing.get(
                    "collecting_color"
                ),
                (0, 255, 255),
            ),
            ratio=0.0,
            vote_count=0,
            rule_name="collecting",
            confirmed=False,
            source_label=None,
        )

    majority_label, majority_ratio, vote_count = (
        state.winner(
            method,
            min_votes,
        )
    )

    if majority_label is None:
        if not show_collecting_panel:
            return None

        return DisplayDecision(
            label=str(
                drawing.get(
                    "collecting_label",
                    "collecting",
                )
            ),
            color=parse_color(
                drawing.get(
                    "collecting_color"
                ),
                (0, 255, 255),
            ),
            ratio=0.0,
            vote_count=vote_count,
            rule_name="collecting",
            confirmed=False,
            source_label=None,
        )

    confirmation = voting.get(
        "confirmation",
        {},
    )

    if state.confirmed_label is not None:
        confirmed_label = (
            state.confirmed_label
        )

        confirmation_colors = (
            confirmation.get(
                "colors",
                {},
            )
        )

        confirmation_labels = (
            confirmation.get(
                "display_labels",
                {},
            )
        )

        color = parse_color(
            confirmation_colors.get(
                confirmed_label
            ),
            model.colors.get(
                confirmed_label,
                (255, 255, 255),
            ),
        )

        display_label = str(
            confirmation_labels.get(
                confirmed_label,
                confirmed_label,
            )
        )

        return DisplayDecision(
            label=display_label,
            color=color,
            ratio=state.confirmed_ratio,
            vote_count=vote_count,
            rule_name="confirmed",
            confirmed=True,
            source_label=confirmed_label,
        )

    display_rules_config = drawing.get(
        "display_rules",
        {},
    )

    if display_rules_config.get(
        "enabled",
        False,
    ):
        ratio_method = str(
            display_rules_config.get(
                "ratio_method",
                method,
            )
        )

        if ratio_method not in {
            "count",
            "confidence_sum",
        }:
            raise ValueError(
                "drawing.display_rules."
                "ratio_methodは'count'または"
                "'confidence_sum'です"
            )

        ratios = state.class_ratios(
            model.labels,
            ratio_method,
        )

        rules = display_rules_config.get(
            "rules",
            [],
        )

        indexed_rules = list(
            enumerate(rules)
        )

        indexed_rules.sort(
            key=lambda item: (
                int(
                    item[1].get(
                        "priority",
                        100,
                    )
                ),
                item[0],
            )
        )

        for _, rule in indexed_rules:
            if not rule.get(
                "enabled",
                True,
            ):
                continue

            if not rule_matches(
                rule=rule,
                state=state,
                ratios=ratios,
                majority_label=majority_label,
                majority_ratio=majority_ratio,
                vote_count=vote_count,
            ):
                continue

            rule_name = str(
                rule.get(
                    "name",
                    "unnamed_rule",
                )
            )

            display_label = str(
                rule.get(
                    "display_label",
                    rule_name,
                )
            )

            color = parse_color(
                rule.get("color"),
                model.colors.get(
                    majority_label,
                    (255, 255, 255),
                ),
            )

            return DisplayDecision(
                label=display_label,
                color=color,
                ratio=majority_ratio,
                vote_count=vote_count,
                rule_name=rule_name,
                confirmed=False,
                source_label=majority_label,
            )

    return DisplayDecision(
        label=majority_label,
        color=model.colors.get(
            majority_label,
            (255, 255, 255),
        ),
        ratio=majority_ratio,
        vote_count=vote_count,
        rule_name="majority",
        confirmed=False,
        source_label=majority_label,
    )


def draw(
    frame: np.ndarray,
    panels: list[Panel],
    states: dict[int, VoteState],
    model: LoadedModel,
    voting: dict[str, Any],
    drawing: dict[str, Any],
) -> np.ndarray:
    output = frame.copy()

    line_width = int(
        drawing.get(
            "line_width",
            2,
        )
    )

    font_scale = float(
        drawing.get(
            "font_scale",
            0.45,
        )
    )

    font_thickness = int(
        drawing.get(
            "font_thickness",
            1,
        )
    )

    show_text_background = bool(
        drawing.get(
            "show_text_background",
            True,
        )
    )

    text_background_color = parse_color(
        drawing.get(
            "text_background_color",
            [0, 0, 0],
        ),
        (0, 0, 0),
    )

    confirmed_prefix = str(
        drawing.get(
            "confirmed_prefix",
            "CONFIRMED",
        )
    )

    for panel in panels:
        state = states.get(
            panel.track_id
        )

        decision = (
            choose_display_decision(
                state=state,
                model=model,
                voting=voting,
                drawing=drawing,
            )
        )

        if decision is None:
            continue

        color = decision.color

        cv2.rectangle(
            output,
            (panel.x1, panel.y1),
            (panel.x2, panel.y2),
            color,
            line_width,
        )

        text_parts: list[str] = []

        if drawing.get(
            "show_id",
            True,
        ):
            text_parts.append(
                f"ID:{panel.track_id}"
            )

        if (
            decision.confirmed
            and drawing.get(
                "show_confirmed_prefix",
                True,
            )
        ):
            text_parts.append(
                confirmed_prefix
            )

        if drawing.get(
            "show_majority_label",
            True,
        ):
            text_parts.append(
                decision.label
            )

        if drawing.get(
            "show_vote_ratio",
            True,
        ):
            text_parts.append(
                f"vote:{decision.ratio:.2f}"
                f"({decision.vote_count})"
            )

        if (
            drawing.get(
                "show_current_prediction",
                False,
            )
            and state is not None
            and state.last_prediction is not None
        ):
            text_parts.append(
                "now:"
                f"{state.last_prediction.label}:"
                f"{state.last_prediction.confidence:.2f}"
            )

        if (
            drawing.get(
                "show_class_ratios",
                False,
            )
            and state is not None
        ):
            ratio_method = str(
                drawing.get(
                    "class_ratio_method",
                    voting.get(
                        "method",
                        "count",
                    ),
                )
            )

            ratios = state.class_ratios(
                model.labels,
                ratio_method,
            )

            ratio_text = ",".join(
                (
                    f"{label}:"
                    f"{ratios.get(label, 0.0):.2f}"
                )
                for label in model.labels
            )

            text_parts.append(
                ratio_text
            )

        if drawing.get(
            "show_rule_name",
            False,
        ):
            text_parts.append(
                f"rule:{decision.rule_name}"
            )

        text = " ".join(
            text_parts
        )

        if not text:
            continue

        font = cv2.FONT_HERSHEY_SIMPLEX

        (
            text_width,
            text_height,
        ), baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            font_thickness,
        )

        text_x = panel.x1

        text_y = max(
            text_height + 5,
            panel.y1 - 4,
        )

        if show_text_background:
            cv2.rectangle(
                output,
                (
                    text_x,
                    text_y - text_height - 5,
                ),
                (
                    min(
                        output.shape[1] - 1,
                        text_x + text_width + 5,
                    ),
                    text_y + baseline,
                ),
                text_background_color,
                -1,
            )

        cv2.putText(
            output,
            text,
            (
                text_x + 2,
                text_y - 2,
            ),
            font,
            font_scale,
            color,
            font_thickness,
            cv2.LINE_AA,
        )

    return output


def write_rows(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        return

    fields = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)


def open_writer(
    path: Path,
    codec: str,
    fps: float,
    size: tuple[int, int],
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(
            *codec
        ),
        fps,
        size,
    )

    if not writer.isOpened():
        raise RuntimeError(
            "VideoWriterを開けません: "
            f"{path}"
        )

    return writer


def parse_models(
    data: dict[str, Any],
    base: Path,
    selected: list[str] | None,
) -> list[ModelConfig]:
    result: list[ModelConfig] = []

    selected_set = set(selected or [])

    configured_names = {
        str(raw["name"])
        for raw in data.get(
            "classification_models",
            [],
        )
    }

    unknown = (
        selected_set
        - configured_names
    )

    if unknown:
        raise ValueError(
            "存在しないモデル名: "
            f"{sorted(unknown)}"
        )

    for raw in data.get(
        "classification_models",
        [],
    ):
        name = str(
            raw["name"]
        )

        if not raw.get(
            "enabled",
            True,
        ):
            continue

        if (
            selected_set
            and name not in selected_set
        ):
            continue

        colors = {
            label: parse_color(
                color,
                (255, 255, 255),
            )
            for label, color
            in raw.get(
                "colors",
                {},
            ).items()
        }

        scaler = None

        if raw.get("scaler"):
            scaler = resolve_path(
                raw["scaler"],
                base,
            )

        image_size = None

        if raw.get(
            "image_size"
        ) is not None:
            image_size = int(
                raw["image_size"]
            )

        feature_columns = None

        if raw.get(
            "feature_columns"
        ) is not None:
            feature_columns = list(
                raw["feature_columns"]
            )

        result.append(
            ModelConfig(
                name=name,
                checkpoint=resolve_path(
                    raw["checkpoint"],
                    base,
                ),
                display_name=str(
                    raw.get(
                        "display_name",
                        name,
                    )
                ),
                enabled=True,
                pretrained_yolo=raw.get(
                    "pretrained_yolo"
                ),
                image_size=image_size,
                last_n=int(
                    raw.get(
                        "last_n",
                        3,
                    )
                ),
                feature_columns=feature_columns,
                checkpoint_format=str(
                    raw.get(
                        "checkpoint_format",
                        "auto",
                    )
                ),
                scaler=scaler,
                colors=colors,
            )
        )

    if not result:
        raise ValueError(
            "選択条件に一致する"
            "classification_modelsがありません"
        )

    return result


def load_similarity(
    path: Path,
    device: torch.device,
):
    core = YOLO(
        str(path)
    ).model.to(
        device
    ).eval()

    linear_name, linear = find_last_linear(
        core
    )

    for parameter in core.parameters():
        parameter.requires_grad = False

    extractor = ImageFeatureExtractor(
        core,
        linear,
    ).to(
        device
    ).eval()

    return (
        extractor,
        linear_name,
        linear.in_features,
    )


def process_video(
    video: Path,
    output_root: Path,
    detector_path: Path,
    tracker: str,
    models: list[LoadedModel],
    similarity_extractor,
    config: dict[str, Any],
    device: torch.device,
    device_text: str,
) -> list[dict[str, Any]]:
    runtime = config.get(
        "runtime",
        {},
    )

    voting = config.get(
        "voting",
        {},
    )

    drawing = config.get(
        "drawing",
        {},
    )

    codec = str(
        runtime.get(
            "codec",
            "mp4v",
        )
    )

    classify_every = int(
        runtime.get(
            "classify_every",
            1,
        )
    )

    if classify_every < 1:
        raise ValueError(
            "classify_everyは1以上です"
        )

    batch = int(
        runtime.get(
            "batch",
            64,
        )
    )

    if batch < 1:
        raise ValueError(
            "runtime.batchは1以上です"
        )

    output_dir = (
        output_root
        / safe_name(video.stem)
    )

    capture = cv2.VideoCapture(
        str(video)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"動画を開けません: {video}"
        )

    fps = float(
        capture.get(
            cv2.CAP_PROP_FPS
        )
    )

    width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    if (
        fps <= 0
        or width <= 0
        or height <= 0
    ):
        capture.release()

        raise RuntimeError(
            f"動画情報が不正です: {video}"
        )

    detector = YOLO(
        str(detector_path)
    )

    writers = {
        model.config.name: open_writer(
            output_dir
            / f"{model.config.name}.mp4",
            codec,
            fps,
            (width, height),
        )
        for model in models
    }

    states: dict[
        str,
        dict[int, VoteState],
    ] = {
        model.config.name: {}
        for model in models
    }

    rows: list[
        dict[str, Any]
    ] = []

    frame_index = 0

    max_frames = int(
        runtime.get(
            "max_frames",
            0,
        )
    )

    history_window = int(
        voting.get(
            "window",
            0,
        )
    )

    stale_after = int(
        voting.get(
            "stale_after_frames",
            300,
        )
    )

    similarity_size = int(
        config.get(
            "similarity",
            {},
        ).get(
            "image_size",
            models[0].image_size,
        )
    )

    start_time = time.perf_counter()

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            if (
                max_frames > 0
                and frame_index >= max_frames
            ):
                break

            results = detector.track(
                source=frame,
                persist=True,
                tracker=tracker,
                conf=float(
                    runtime.get(
                        "det_conf",
                        0.25,
                    )
                ),
                iou=float(
                    runtime.get(
                        "det_iou",
                        0.45,
                    )
                ),
                device=device_text,
                verbose=False,
            )

            if results:
                panels = (
                    panels_from_track_result(
                        results[0],
                        frame,
                        int(
                            runtime.get(
                                "min_crop_size",
                                10,
                            )
                        ),
                    )
                )
            else:
                panels = []

            assign_neighbors(
                panels,
                str(
                    runtime.get(
                        "neighbor_mode",
                        "row",
                    )
                ),
                float(
                    runtime.get(
                        "row_tolerance",
                        0.65,
                    )
                ),
            )

            should_classify = (
                frame_index
                % classify_every
                == 0
            )

            if (
                should_classify
                and panels
                and similarity_extractor is not None
            ):
                compute_similarities(
                    extractor=similarity_extractor,
                    panels=panels,
                    batch=batch,
                    device=device,
                    image_size=similarity_size,
                    no_neighbor=float(
                        runtime.get(
                            "no_neighbor_value",
                            0.0,
                        )
                    ),
                )

            if should_classify:
                for model in models:
                    predictions = predict(
                        model=model,
                        panels=panels,
                        width=width,
                        height=height,
                        batch=batch,
                        device=device,
                    )

                    for panel, prediction in zip(
                        panels,
                        predictions,
                    ):
                        model_states = states[
                            model.config.name
                        ]

                        state = model_states.setdefault(
                            panel.track_id,
                            VoteState(
                                history=deque()
                            ),
                        )

                        state.add(
                            prediction=prediction,
                            frame_index=frame_index,
                            window=history_window,
                        )

                        update_confirmation(
                            state=state,
                            frame_index=frame_index,
                            labels=model.labels,
                            confirmation=voting.get(
                                "confirmation",
                                {},
                            ),
                        )

                        (
                            majority_label,
                            majority_ratio,
                            vote_count,
                        ) = state.winner(
                            str(
                                voting.get(
                                    "method",
                                    "count",
                                )
                            ),
                            int(
                                voting.get(
                                    "min_votes",
                                    3,
                                )
                            ),
                        )

                        display_decision = (
                            choose_display_decision(
                                state=state,
                                model=model,
                                voting=voting,
                                drawing=drawing,
                            )
                        )

                        count_ratios = (
                            state.class_ratios(
                                model.labels,
                                method="count",
                            )
                        )

                        confidence_ratios = (
                            state.class_ratios(
                                model.labels,
                                method=(
                                    "confidence_sum"
                                ),
                            )
                        )

                        row: dict[str, Any] = {
                            "video": str(video),
                            "frame_index": (
                                frame_index
                            ),
                            "timestamp_sec": (
                                frame_index / fps
                            ),
                            "model": (
                                model.config.name
                            ),
                            "track_id": (
                                panel.track_id
                            ),
                            "current_label": (
                                prediction.label
                            ),
                            "current_confidence": (
                                prediction.confidence
                            ),
                            "majority_label": (
                                majority_label or ""
                            ),
                            "majority_ratio": (
                                majority_ratio
                            ),
                            "vote_count": (
                                vote_count
                            ),
                            "confirmed": (
                                state.confirmed_label
                                is not None
                            ),
                            "confirmed_label": (
                                state.confirmed_label
                                or ""
                            ),
                            "confirmed_frame": (
                                state.confirmed_frame
                                if state.confirmed_frame
                                is not None
                                else ""
                            ),
                            "confirmed_ratio": (
                                state.confirmed_ratio
                            ),
                            "display_label": (
                                display_decision.label
                                if display_decision
                                is not None
                                else ""
                            ),
                            "display_rule": (
                                display_decision.rule_name
                                if display_decision
                                is not None
                                else "hidden"
                            ),
                            "display_source_label": (
                                display_decision.source_label
                                if (
                                    display_decision
                                    is not None
                                    and display_decision
                                    .source_label
                                    is not None
                                )
                                else ""
                            ),
                            "x1": panel.x1,
                            "y1": panel.y1,
                            "x2": panel.x2,
                            "y2": panel.y2,
                            "center_x": panel.cx,
                            "center_y": panel.cy,
                            "det_confidence": (
                                panel.det_conf
                            ),
                            "left_similarity": (
                                panel.left_similarity
                            ),
                            "right_similarity": (
                                panel.right_similarity
                            ),
                        }

                        if display_decision is not None:
                            row["display_color_b"] = (
                                display_decision.color[0]
                            )
                            row["display_color_g"] = (
                                display_decision.color[1]
                            )
                            row["display_color_r"] = (
                                display_decision.color[2]
                            )
                        else:
                            row["display_color_b"] = ""
                            row["display_color_g"] = ""
                            row["display_color_r"] = ""

                        for label in model.labels:
                            csv_label = safe_name(
                                label
                            )

                            row[
                                f"count_{csv_label}"
                            ] = state.count(label)

                            row[
                                f"ratio_{csv_label}"
                            ] = count_ratios.get(
                                label,
                                0.0,
                            )

                            row[
                                (
                                    "confidence_ratio_"
                                    f"{csv_label}"
                                )
                            ] = confidence_ratios.get(
                                label,
                                0.0,
                            )

                            row[
                                f"score_{csv_label}"
                            ] = state.score(label)

                        rows.append(row)

            if stale_after > 0:
                visible_ids = {
                    panel.track_id
                    for panel in panels
                }

                for model_states in states.values():
                    for track_id in list(
                        model_states
                    ):
                        state = model_states[
                            track_id
                        ]

                        not_visible = (
                            track_id
                            not in visible_ids
                        )

                        stale = (
                            frame_index
                            - state.last_seen_frame
                            > stale_after
                        )

                        if not_visible and stale:
                            del model_states[
                                track_id
                            ]

            for model in models:
                rendered = draw(
                    frame=frame,
                    panels=panels,
                    states=states[
                        model.config.name
                    ],
                    model=model,
                    voting=voting,
                    drawing=drawing,
                )

                writers[
                    model.config.name
                ].write(rendered)

            frame_index += 1

            if frame_index % 100 == 0:
                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                processing_fps = (
                    frame_index
                    / max(
                        elapsed,
                        1e-9,
                    )
                )

                print(
                    f"{video.name}: "
                    f"{frame_index} frames, "
                    f"{processing_fps:.2f} fps"
                )

    finally:
        capture.release()

        for writer in writers.values():
            writer.release()

    write_rows(
        output_dir / "predictions.csv",
        rows,
    )

    elapsed_seconds = (
        time.perf_counter()
        - start_time
    )

    summary = {
        "video": str(video),
        "frames": frame_index,
        "fps": fps,
        "size": [
            width,
            height,
        ],
        "models": [
            model.config.name
            for model in models
        ],
        "elapsed_sec": elapsed_seconds,
        "processing_fps": (
            frame_index
            / max(
                elapsed_seconds,
                1e-9,
            )
        ),
        "voting": voting,
        "drawing": drawing,
    }

    summary_path = (
        output_dir
        / "summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return rows


def example_config() -> dict[str, Any]:
    return {
        "videos": [
            "input/test01.mp4"
        ],
        "det_model": (
            "models/panel_detector.pt"
        ),
        "tracker": "bytetrack.yaml",
        "similarity": {
            "model": (
                "models/similarity.pt"
            ),
            "image_size": 224,
        },
        "output_dir": (
            "outputs/tracker_majority"
        ),
        "device": "0",

        "classification_models": [
            {
                "name": "cosine_xyz",
                "display_name": (
                    "座標+左右コサイン類似度"
                ),
                "checkpoint": (
                    "models/two_stage/"
                    "stage2_fusion_head_only.pt"
                ),
                "checkpoint_format": (
                    "two_stage"
                ),
                "scaler": (
                    "models/two_stage/"
                    "feature_scaler.json"
                ),
                "pretrained_yolo": (
                    "yolo11n-cls.pt"
                ),
                "image_size": 224,
                "feature_columns": [
                    "center_x",
                    "center_y",
                    "max_similarity",
                ],
                "enabled": True,
                "colors": {
                    "normal": [
                        0,
                        255,
                        0,
                    ],
                    "cluster_disconnection": [
                        255,
                        0,
                        0,
                    ],
                    "hotspot": [
                        0,
                        0,
                        255,
                    ],
                },
            }
        ],

        "runtime": {
            "det_conf": 0.25,
            "det_iou": 0.45,
            "classify_every": 3,
            "batch": 64,
            "neighbor_mode": "row",
            "row_tolerance": 0.65,
            "no_neighbor_value": 0.0,
            "min_crop_size": 10,
            "codec": "mp4v",
            "max_frames": 0,
        },

        "voting": {
            "method": "count",
            "window": 30,
            "min_votes": 3,
            "stale_after_frames": 300,

            "confirmation": {
                "enabled": True,
                "ratio_method": "count",
                "min_votes": 10,
                "lock_after_confirmation": True,

                "classes": {
                    "cluster_disconnection": {
                        "enabled": True,
                        "ratio": 0.7,
                        "min_votes": 10,
                        "min_count": 5,
                        "priority": 1,
                    },
                    "hotspot": {
                        "enabled": True,
                        "ratio": 0.6,
                        "min_votes": 10,
                        "min_count": 5,
                        "priority": 2,
                    },
                },

                "colors": {
                    "cluster_disconnection": [
                        255,
                        0,
                        0,
                    ],
                    "hotspot": [
                        0,
                        0,
                        255,
                    ],
                },

                "display_labels": {
                    "cluster_disconnection": (
                        "confirmed_cluster"
                    ),
                    "hotspot": (
                        "confirmed_hotspot"
                    ),
                },
            },
        },

        "drawing": {
            "show_collecting_panel": True,
            "collecting_label": "collecting",
            "collecting_color": [
                0,
                255,
                255,
            ],

            "show_id": True,
            "show_majority_label": True,
            "show_vote_ratio": True,
            "show_current_prediction": False,
            "show_class_ratios": False,
            "class_ratio_method": "count",
            "show_rule_name": False,

            "show_confirmed_prefix": True,
            "confirmed_prefix": "CONFIRMED",

            "line_width": 2,
            "font_scale": 0.45,
            "font_thickness": 1,

            "show_text_background": True,
            "text_background_color": [
                0,
                0,
                0,
            ],

            "display_rules": {
                "enabled": True,
                "ratio_method": "count",

                "rules": [
                    {
                        "name": "strong_normal",
                        "enabled": True,
                        "priority": 10,
                        "min_votes": 10,
                        "min_ratios": {
                            "normal": 0.8,
                        },
                        "display_label": (
                            "normal_stable"
                        ),
                        "color": [
                            0,
                            255,
                            0,
                        ],
                    },
                    {
                        "name": (
                            "normal_hotspot_mixed"
                        ),
                        "enabled": True,
                        "priority": 20,
                        "min_votes": 10,
                        "min_ratios": {
                            "normal": 0.3,
                            "hotspot": 0.5,
                        },
                        "max_ratios": {
                            "normal": 0.5,
                            "hotspot": 0.7,
                            (
                                "cluster_disconnection"
                            ): 0.2,
                        },
                        "display_label": (
                            "hotspot_warning"
                        ),
                        "color": [
                            0,
                            165,
                            255,
                        ],
                    },
                    {
                        "name": "weak_hotspot",
                        "enabled": True,
                        "priority": 30,
                        "min_votes": 10,
                        "min_ratios": {
                            "hotspot": 0.3,
                        },
                        "max_ratios": {
                            "hotspot": 0.5,
                        },
                        "display_label": (
                            "possible_hotspot"
                        ),
                        "color": [
                            0,
                            255,
                            255,
                        ],
                    },
                    {
                        "name": (
                            "cluster_warning"
                        ),
                        "enabled": True,
                        "priority": 40,
                        "min_votes": 10,
                        "min_ratios": {
                            (
                                "cluster_disconnection"
                            ): 0.4,
                        },
                        "max_ratios": {
                            (
                                "cluster_disconnection"
                            ): 0.7,
                        },
                        "display_label": (
                            "cluster_warning"
                        ),
                        "color": [
                            255,
                            128,
                            0,
                        ],
                    },
                ],
            },
        },
    }


def validate_config(
    data: dict[str, Any],
) -> None:
    voting = data.get(
        "voting",
        {},
    )

    method = str(
        voting.get(
            "method",
            "count",
        )
    )

    if method not in {
        "count",
        "confidence_sum",
    }:
        raise ValueError(
            "voting.methodは'count'または"
            "'confidence_sum'です"
        )

    min_votes = int(
        voting.get(
            "min_votes",
            3,
        )
    )

    if min_votes < 1:
        raise ValueError(
            "voting.min_votesは1以上です"
        )

    window = int(
        voting.get(
            "window",
            0,
        )
    )

    if window < 0:
        raise ValueError(
            "voting.windowは0以上です"
        )

    if (
        window > 0
        and min_votes > window
    ):
        raise ValueError(
            "voting.min_votesがwindowを"
            "超えています。"
            f"min_votes={min_votes}, "
            f"window={window}"
        )

    confirmation = voting.get(
        "confirmation",
        {},
    )

    if confirmation.get(
        "enabled",
        False,
    ):
        confirmation_method = str(
            confirmation.get(
                "ratio_method",
                "count",
            )
        )

        if confirmation_method not in {
            "count",
            "confidence_sum",
        }:
            raise ValueError(
                "confirmation.ratio_methodは"
                "'count'または"
                "'confidence_sum'です"
            )

        for label, rule in confirmation.get(
            "classes",
            {},
        ).items():
            threshold = float(
                rule.get(
                    "ratio",
                    1.0,
                )
            )

            if not 0.0 <= threshold <= 1.0:
                raise ValueError(
                    f"{label}のratioは"
                    f"0から1です: {threshold}"
                )

            class_min_votes = int(
                rule.get(
                    "min_votes",
                    confirmation.get(
                        "min_votes",
                        1,
                    ),
                )
            )

            if (
                window > 0
                and class_min_votes > window
            ):
                raise ValueError(
                    f"{label}のmin_votesが"
                    "voting.windowを超えています。"
                    f"min_votes={class_min_votes}, "
                    f"window={window}"
                )


def main() -> None:
    args = parse_args()

    if args.write_example_config:
        example_path = (
            args.write_example_config
            .expanduser()
            .resolve()
        )

        example_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        example_path.write_text(
            json.dumps(
                example_config(),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print(
            "設定例を出力しました: "
            f"{example_path}"
        )

    config_path = (
        args.config
        .expanduser()
        .resolve()
    )

    data = json.loads(
        config_path.read_text(
            encoding="utf-8"
        )
    )

    validate_config(data)

    base = config_path.parent

    device_text = str(
        args.device
        or data.get(
            "device",
            "0",
        )
    )

    device = torch_device(
        device_text
    )

    detector_path = resolve_path(
        data["det_model"],
        base,
    )

    tracker_value = str(
        data.get(
            "tracker",
            "bytetrack.yaml",
        )
    )

    tracker_candidate = (
        base / tracker_value
    )

    if (
        tracker_value.endswith(
            (".yaml", ".yml")
        )
        and tracker_candidate.exists()
    ):
        tracker = str(
            tracker_candidate.resolve()
        )
    else:
        tracker = tracker_value

    output_root = resolve_path(
        data.get(
            "output_dir",
            "outputs/tracker_majority",
        ),
        base,
    )

    raw_videos = (
        args.video
        or data.get(
            "videos",
            [],
        )
    )

    if not raw_videos:
        raise ValueError(
            "処理対象の動画がありません"
        )

    if args.video:
        video_base = Path.cwd()
    else:
        video_base = base

    videos = [
        resolve_path(
            path,
            video_base,
        )
        for path in raw_videos
    ]

    model_configs = parse_models(
        data,
        base,
        args.model,
    )

    required_paths = [
        detector_path,
        *videos,
        *[
            model.checkpoint
            for model in model_configs
        ],
        *[
            model.scaler
            for model in model_configs
            if model.scaler is not None
        ],
    ]

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(
                path
            )

    loaded_models = [
        load_model(
            model,
            device,
        )
        for model in model_configs
    ]

    coordinate_features = {
        "center_x",
        "center_y",
        "x",
        "y",
        "normalized_center_x",
        "normalized_center_y",
        "center_x_normalized",
        "center_y_normalized",
        "center_x_norm",
        "center_y_norm",
        "panel_width",
        "panel_height",
        "panel_width_normalized",
        "panel_height_normalized",
    }

    needs_similarity = any(
        any(
            column.lower()
            not in coordinate_features
            for column
            in model.feature_columns
        )
        for model in loaded_models
    )

    similarity_extractor = None

    if needs_similarity:
        similarity_config = data.get(
            "similarity"
        )

        if not isinstance(
            similarity_config,
            dict,
        ):
            raise KeyError(
                "類似度特徴量を使用しますが、"
                "similarity設定がありません"
            )

        similarity_path = resolve_path(
            similarity_config["model"],
            base,
        )

        if not similarity_path.is_file():
            raise FileNotFoundError(
                similarity_path
            )

        (
            similarity_extractor,
            linear_name,
            feature_dimension,
        ) = load_similarity(
            similarity_path,
            device,
        )

        print(
            "類似度特徴: "
            f"{linear_name}, "
            f"dim={feature_dimension}"
        )

    if args.dry_run:
        print(
            "dry-run成功: 動画、モデル、"
            "特徴量列、Scaler、表示ルール、"
            "異常確定設定を確認しました"
        )

        return

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for video in videos:
        process_video(
            video=video,
            output_root=output_root,
            detector_path=detector_path,
            tracker=tracker,
            models=loaded_models,
            similarity_extractor=(
                similarity_extractor
            ),
            config=data,
            device=device,
            device_text=device_text,
        )


if __name__ == "__main__":
    main()