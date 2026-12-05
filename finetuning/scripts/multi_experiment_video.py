#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""複数の融合分類 checkpoint を複数動画に対して連続比較する動画生成プログラム。

主な機能
- 複数動画を設定JSONの videos で指定し、1本ずつ連続処理
- --video を複数回指定可能。指定時はJSONの videos / video より優先
- 物体検出は推論フレームごとに1回だけ実行し、全実験で共有
- 類似度特徴も1回だけ計算して全実験で共有
- 動画ごとに個別出力ディレクトリを作成
- 全動画をまとめた batch_summary.json / batch_timings.csv を出力
- 実験ごとの動画、全条件比較動画、予測CSV、速度CSV、概要JSONを出力
- checkpoint 内蔵 scaler、partial checkpoint に対応

設定例は --write-example-config で出力できます。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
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
    "cluster_disconnection": (0, 0, 255),
    "hotspot": (255, 0, 0),
}


@dataclass
class VideoConfig:
    name: str
    path: Path
    enabled: bool = True
    output_name: str | None = None
    max_frames: int | None = None
    tags: dict[str, Any] = field(default_factory=dict)

    @property
    def directory_name(self) -> str:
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
    left_index: int | None = None
    right_index: int | None = None
    left_similarity: float = 0.0
    right_similarity: float = 0.0


@dataclass
class Prediction:
    label: str
    confidence: float


@dataclass
class ExperimentConfig:
    name: str
    fusion_model: Path
    scaler: Path | None = None
    last_n: int = 3
    display_name: str | None = None
    pretrained_yolo: str | None = None
    imgsz: int | None = None
    enabled: bool = True
    tags: dict[str, Any] = field(default_factory=dict)
    colors: dict[str, tuple[int, int, int]] = field(default_factory=dict)

    @property
    def title(self) -> str:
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
    checkpoint_format: str
    colors: dict[str, tuple[int, int, int]]


@dataclass
class RuntimeOptions:
    det_conf: float
    det_iou: float
    infer_every: int
    batch: int
    row_tolerance: float
    neighbor_mode: str
    no_neighbor_value: float
    show_label: bool
    show_confidence: bool
    show_det_confidence: bool
    line_width: int
    codec: str
    comparison_codec: str
    comparison_columns: int
    comparison_cell_width: int
    comparison_cell_height: int
    title_height: int
    max_frames: int
    save_individual: bool
    save_comparison: bool
    save_csv: bool
    draw_neighbor_links: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="複数の融合分類モデルを複数動画で一括比較する"
    )
    parser.add_argument("--config", type=Path, help="実験設定JSON")
    parser.add_argument(
        "--video", type=Path, action="append",
        help="入力動画。複数回指定可能。指定時はJSONのvideos/videoより優先",
    )
    parser.add_argument("--det-model", type=Path, help="物体検知モデル。JSONより優先")
    parser.add_argument("--similarity-model", type=Path, help="類似度モデル。JSONより優先")
    parser.add_argument("--output-dir", type=Path, help="出力ルート。JSONより優先")
    parser.add_argument("--device", default=None, help='例: "0"、"0,1"、"cpu"')
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="全動画に適用する最大フレーム数。動画別設定より優先",
    )
    parser.add_argument("--write-example-config", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="設定とcheckpointだけ検証")
    parser.add_argument(
        "--continue-on-error", action="store_true",
        help="1本の動画で失敗しても残りの動画を続行",
    )
    return parser.parse_args()


def example_config() -> dict[str, Any]:
    return {
        "videos": [
            {
                "name": "video_01",
                "path": "input/test01.mp4",
                "tags": {"location": "A"},
            },
            {
                "name": "video_02",
                "path": "input/test02.mp4",
                "output_name": "test02_result",
                "max_frames": 0,
                "tags": {"location": "B"},
            },
        ],
        "det_model": "models/panel_detector.pt",
        "similarity_model": "models/similarity.pt",
        "output_dir": "outputs/duplication_comparison",
        "device": "0",
        "similarity_image_size": 224,
        "runtime": {
            "det_conf": 0.25,
            "det_iou": 0.45,
            "infer_every": 3,
            "batch": 64,
            "row_tolerance": 0.65,
            "neighbor_mode": "row",
            "no_neighbor_value": 0.0,
            "show_label": True,
            "show_confidence": True,
            "show_det_confidence": False,
            "line_width": 2,
            "codec": "mp4v",
            "comparison_codec": "mp4v",
            "comparison_columns": 3,
            "comparison_cell_width": 640,
            "comparison_cell_height": 360,
            "title_height": 44,
            "max_frames": 0,
            "save_individual": True,
            "save_comparison": True,
            "save_csv": True,
            "draw_neighbor_links": False,
        },
        "experiments": [
            {
                "name": "x1",
                "display_name": "Duplication x1",
                "fusion_model": "models/x1/best.pt",
                "last_n": 3,
                "tags": {"duplication": 1},
            },
            {
                "name": "x8",
                "display_name": "Duplication x8",
                "fusion_model": "models/x8/best.pt",
                "last_n": 3,
                "tags": {"duplication": 8},
            },
        ],
    }


def resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def safe_name(value: str) -> str:
    result = re.sub(r"[^0-9A-Za-z._-]+", "_", value.strip())
    result = result.strip("._")
    return result or "video"


def unique_name(base: str, used: set[str]) -> str:
    candidate = safe_name(base)
    if candidate not in used:
        used.add(candidate)
        return candidate
    index = 2
    while f"{candidate}_{index}" in used:
        index += 1
    result = f"{candidate}_{index}"
    used.add(result)
    return result


def read_config(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    if args.config is None:
        raise ValueError("--configを指定してください。雛形は--write-example-configで作成できます")
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"設定JSONが見つかりません: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8")), config_path.parent


def parse_videos(data: dict[str, Any], base_dir: Path, args: argparse.Namespace) -> list[VideoConfig]:
    videos: list[VideoConfig] = []
    used_names: set[str] = set()

    if args.video:
        for path_arg in args.video:
            path = resolve_path(path_arg, Path.cwd())
            name = unique_name(path.stem, used_names)
            videos.append(VideoConfig(name=name, path=path))
        return videos

    raw_videos = data.get("videos")
    if raw_videos is None:
        if "video" not in data:
            raise KeyError("JSONにvideosまたはvideoを指定してください")
        raw_videos = [{"name": Path(str(data["video"])).stem, "path": data["video"]}]

    if not isinstance(raw_videos, list):
        raise TypeError("videosは配列で指定してください")

    for index, item in enumerate(raw_videos, 1):
        if isinstance(item, (str, Path)):
            item = {"path": item}
        if not isinstance(item, dict):
            raise TypeError(f"videos[{index - 1}]は文字列または辞書で指定してください")
        if not item.get("enabled", True):
            continue
        if "path" not in item:
            raise KeyError(f"videos[{index - 1}]にpathがありません")
        path = resolve_path(item["path"], base_dir)
        raw_name = str(item.get("name") or path.stem)
        name = unique_name(raw_name, used_names)
        output_name = item.get("output_name")
        if output_name is not None:
            output_name = safe_name(str(output_name))
        max_frames = item.get("max_frames")
        videos.append(VideoConfig(
            name=name,
            path=path,
            enabled=True,
            output_name=output_name,
            max_frames=int(max_frames) if max_frames is not None else None,
            tags=dict(item.get("tags", {})),
        ))

    if not videos:
        raise ValueError("有効なvideosがありません")

    directory_names: set[str] = set()
    for video in videos:
        video.output_name = unique_name(video.directory_name, directory_names)
    return videos


def parse_experiments(data: dict[str, Any], base_dir: Path) -> list[ExperimentConfig]:
    result: list[ExperimentConfig] = []
    used_names: set[str] = set()
    for item in data.get("experiments", []):
        if not item.get("enabled", True):
            continue
        name = str(item["name"]).strip()
        if not name or name in used_names:
            raise ValueError(f"実験名が空または重複しています: {name!r}")
        used_names.add(name)
        colors = {key: tuple(int(v) for v in value) for key, value in item.get("colors", {}).items()}
        if any(len(value) != 3 for value in colors.values()):
            raise ValueError(f"colorsはBGRの3要素で指定してください: {name}")
        result.append(ExperimentConfig(
            name=name,
            display_name=item.get("display_name"),
            fusion_model=resolve_path(item["fusion_model"], base_dir),
            scaler=resolve_path(item["scaler"], base_dir) if item.get("scaler") else None,
            last_n=int(item.get("last_n", 3)),
            pretrained_yolo=item.get("pretrained_yolo"),
            imgsz=int(item["imgsz"]) if item.get("imgsz") is not None else None,
            enabled=True,
            tags=dict(item.get("tags", {})),
            colors=colors,
        ))
    if not result:
        raise ValueError("有効なexperimentsがありません")
    return result


def runtime_options(data: dict[str, Any], args: argparse.Namespace) -> RuntimeOptions:
    raw = data.get("runtime", {})
    options = RuntimeOptions(
        det_conf=float(raw.get("det_conf", 0.25)),
        det_iou=float(raw.get("det_iou", 0.45)),
        infer_every=int(raw.get("infer_every", 3)),
        batch=int(raw.get("batch", 64)),
        row_tolerance=float(raw.get("row_tolerance", 0.65)),
        neighbor_mode=str(raw.get("neighbor_mode", "row")),
        no_neighbor_value=float(raw.get("no_neighbor_value", 0.0)),
        show_label=bool(raw.get("show_label", True)),
        show_confidence=bool(raw.get("show_confidence", True)),
        show_det_confidence=bool(raw.get("show_det_confidence", False)),
        line_width=int(raw.get("line_width", 2)),
        codec=str(raw.get("codec", "mp4v")),
        comparison_codec=str(raw.get("comparison_codec", raw.get("codec", "mp4v"))),
        comparison_columns=int(raw.get("comparison_columns", 3)),
        comparison_cell_width=int(raw.get("comparison_cell_width", 640)),
        comparison_cell_height=int(raw.get("comparison_cell_height", 360)),
        title_height=int(raw.get("title_height", 44)),
        max_frames=int(raw.get("max_frames", 0) if args.max_frames is None else args.max_frames),
        save_individual=bool(raw.get("save_individual", True)),
        save_comparison=bool(raw.get("save_comparison", True)),
        save_csv=bool(raw.get("save_csv", True)),
        draw_neighbor_links=bool(raw.get("draw_neighbor_links", False)),
    )
    if options.infer_every < 1 or options.batch < 1:
        raise ValueError("infer_everyとbatchは1以上にしてください")
    if options.neighbor_mode not in {"row", "global"}:
        raise ValueError("neighbor_modeはrowまたはglobalです")
    if options.comparison_columns < 1:
        raise ValueError("comparison_columnsは1以上です")
    if len(options.codec) != 4 or len(options.comparison_codec) != 4:
        raise ValueError("codecはmp4vのような4文字で指定してください")
    return options


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def torch_device(device_text: str) -> torch.device:
    if device_text.lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{device_text.split(',')[0].strip()}")


def find_last_linear(module: nn.Module):
    found = [(name, child) for name, child in module.named_modules() if isinstance(child, nn.Linear)]
    if not found:
        raise RuntimeError("YOLO分類モデル内にnn.Linearが見つかりません")
    return found[-1]


class ImageFeatureExtractor(nn.Module):
    def __init__(self, image_model: nn.Module, target_linear: nn.Linear):
        super().__init__()
        self.image_model = image_model
        self.captured = None
        self.handle = target_linear.register_forward_pre_hook(self._hook)

    def _hook(self, _module, inputs):
        self.captured = inputs[0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.captured = None
        _ = self.image_model(images)
        if self.captured is None:
            raise RuntimeError("YOLO分類ヘッド直前の画像特徴を取得できませんでした")
        return torch.flatten(self.captured, 1) if self.captured.ndim > 2 else self.captured


class YOLOFeatureExtractor(nn.Module):
    def __init__(self, pretrained_model_name: str, mode: str, unfreeze_last_n_blocks: int):
        super().__init__()
        self.mode = mode
        self.image_model = YOLO(str(pretrained_model_name)).model
        _, self.target_linear = find_last_linear(self.image_model)
        self.feature_dim = self.target_linear.in_features
        self.captured_feature = None
        self.hook_handle = self.target_linear.register_forward_pre_hook(self._capture_feature)
        for parameter in self.image_model.parameters():
            parameter.requires_grad = False
        self.image_model.eval()

    def _capture_feature(self, _module, inputs):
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
            raise RuntimeError("分類Linear直前の画像特徴を取得できませんでした")
        return self.captured_feature


class TrainedFusionHead(nn.Module):
    def __init__(self, image_dim: int, metadata_dim: int = 3, num_classes: int = 3):
        super().__init__()
        self.meta = nn.Sequential(
            nn.Linear(metadata_dim, 32), nn.LayerNorm(32), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(32, 32), nn.ReLU(),
        )
        self.cls = nn.Sequential(
            nn.Linear(image_dim + 32, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(64, num_classes),
        )

    def forward(self, image_features, metadata):
        return self.cls(torch.cat([image_features, self.meta(metadata)], dim=1))


class TrainedFullModel(nn.Module):
    def __init__(self, extractor: YOLOFeatureExtractor, head: TrainedFusionHead):
        super().__init__()
        self.e = extractor
        self.h = head

    def extract_image_features(self, images):
        return self.e(images)

    def classify_features(self, image_features, metadata):
        return self.h(image_features, metadata)

    def forward(self, images, metadata):
        return self.h(self.e(images), metadata)


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"checkpointがdictではありません: {path}")
    return checkpoint


def infer_last_n(config: ExperimentConfig) -> int:
    if config.last_n >= 1:
        return config.last_n
    match = re.search(r"last(\d+)", f"{config.name} {config.fusion_model}", flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"last_nを推定できません: {config.name}")
    return int(match.group(1))


def validate_embedded_scaler(checkpoint: dict[str, Any], config: ExperimentConfig):
    info = checkpoint.get("scaler")
    if not isinstance(info, dict):
        raise KeyError(f"checkpoint内にscaler辞書がありません: {config.fusion_model}")
    required = {"feature_columns", "mean", "scale"}
    missing = required - set(info)
    if missing:
        raise KeyError(f"checkpoint['scaler']の不足キー: {sorted(missing)}")
    columns = list(info["feature_columns"])
    mean = np.asarray(info["mean"], dtype=np.float32)
    scale = np.asarray(info["scale"], dtype=np.float32)
    if mean.shape != (len(columns),) or scale.shape != (len(columns),):
        raise ValueError(f"埋め込みScalerの配列長が不正です: {config.fusion_model}")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError(f"埋め込みScalerにNaN/infがあります: {config.fusion_model}")
    return columns, mean, np.where(scale == 0, 1.0, scale)


def load_experiment(config: ExperimentConfig, device: torch.device) -> LoadedExperiment:
    if not config.fusion_model.is_file():
        raise FileNotFoundError(f"融合モデルが見つかりません: {config.fusion_model}")
    checkpoint = load_checkpoint(config.fusion_model)
    columns, scaler_mean, scaler_scale = validate_embedded_scaler(checkpoint, config)
    labels = list(checkpoint.get("labels", ["normal", "cluster_disconnection", "hotspot"]))
    image_size = int(config.imgsz or checkpoint.get("image_size", 224))
    pretrained_name = config.pretrained_yolo or checkpoint.get("pretrained_model", "yolo11n-cls.pt")
    last_n = infer_last_n(config)
    extractor = YOLOFeatureExtractor(pretrained_name, "partial", last_n).to(device)
    head = TrainedFusionHead(extractor.feature_dim, len(columns), len(labels)).to(device)
    model = TrainedFullModel(extractor, head).to(device)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise KeyError(f"model_state_dictがありません: {config.fusion_model}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    meaningful_missing = [key for key in missing if "target_linear" not in key]
    meaningful_unexpected = [key for key in unexpected if "target_linear" not in key]
    if meaningful_missing or meaningful_unexpected:
        raise RuntimeError(
            f"学習済みモデルの復元に失敗しました: {config.name}\n"
            f"missing={meaningful_missing}\nunexpected={meaningful_unexpected}"
        )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    colors = dict(DEFAULT_COLORS)
    colors.update(config.colors)
    return LoadedExperiment(
        config, model, labels, columns, image_size, scaler_mean, scaler_scale,
        f"embedded_scaler_partial_last{last_n}", colors,
    )


def load_similarity_extractor(model_path: Path, device: torch.device):
    if not model_path.is_file():
        raise FileNotFoundError(f"類似度モデルが見つかりません: {model_path}")
    core = YOLO(str(model_path)).model.to(device).eval()
    linear_name, final_linear = find_last_linear(core)
    extractor = ImageFeatureExtractor(core, final_linear).to(device).eval()
    for parameter in core.parameters():
        parameter.requires_grad = False
    return extractor, int(final_linear.in_features), linear_name


def image_to_normalized_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    array = np.ascontiguousarray(image_rgb.transpose(2, 0, 1))
    tensor = torch.from_numpy(array).float().div_(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def resize_rgb_with_cv2(image_rgb: np.ndarray, image_size: int) -> np.ndarray:
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("空画像はリサイズできません")
    height, width = image_rgb.shape[:2]
    interpolation = cv2.INTER_AREA if width > image_size or height > image_size else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(image_rgb, (image_size, image_size), interpolation=interpolation))


def make_image_batch(panels: list[Panel], start: int, end: int, image_size: int, device):
    tensors = [
        image_to_normalized_tensor(resize_rgb_with_cv2(panel.crop_rgb, image_size))
        for panel in panels[start:end]
    ]
    return torch.stack(tensors).to(device, non_blocking=True)


def detect_panels(det_model, frame, options: RuntimeOptions, device_text: str):
    height, width = frame.shape[:2]
    results = det_model.predict(
        source=frame, conf=options.det_conf, iou=options.det_iou,
        device=device_text, verbose=False,
    )
    panels: list[Panel] = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].detach().cpu().numpy().astype(int)
            x1 = int(np.clip(x1, 0, width - 1))
            y1 = int(np.clip(y1, 0, height - 1))
            x2 = int(np.clip(x2, x1 + 1, width))
            y2 = int(np.clip(y2, y1 + 1, height))
            crop_bgr = frame[y1:y2, x1:x2]
            if crop_bgr.size == 0 or crop_bgr.shape[0] < 10 or crop_bgr.shape[1] < 10:
                continue
            conf = float(box.conf[0].detach().cpu()) if box.conf is not None else 0.0
            panels.append(Panel(
                x1, y1, x2, y2, (x1 + x2) / 2.0, (y1 + y2) / 2.0,
                x2 - x1, y2 - y1, conf, cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB),
            ))
    return panels


def assign_rows(panels: list[Panel], tolerance_multiplier: float):
    if not panels:
        return []
    tolerance = max(5.0, float(np.median([p.height for p in panels])) * tolerance_multiplier)
    rows: list[list[int]] = []
    row_means: list[float] = []
    for index in sorted(range(len(panels)), key=lambda i: panels[i].cy):
        candidates = [
            (abs(panels[index].cy - mean), row_id)
            for row_id, mean in enumerate(row_means)
            if abs(panels[index].cy - mean) <= tolerance
        ]
        if not candidates:
            rows.append([index])
            row_means.append(panels[index].cy)
        else:
            _, row_id = min(candidates)
            rows[row_id].append(index)
            row_means[row_id] = float(np.mean([panels[i].cy for i in rows[row_id]]))
    for row in rows:
        row.sort(key=lambda i: panels[i].cx)
    return rows


def assign_neighbors(panels: list[Panel], mode: str, row_tolerance: float) -> None:
    groups = [sorted(range(len(panels)), key=lambda i: panels[i].cx)] if mode == "global" else assign_rows(panels, row_tolerance)
    for group in groups:
        for position, index in enumerate(group):
            panels[index].left_index = group[position - 1] if position > 0 else None
            panels[index].right_index = group[position + 1] if position + 1 < len(group) else None


def extract_similarity_features(extractor, panels, batch_size, device, image_size):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(panels), batch_size):
            end = min(start + batch_size, len(panels))
            outputs.append(extractor(make_image_batch(panels, start, end, image_size, device)))
    return torch.cat(outputs, dim=0)


def compute_similarities(panels: list[Panel], features: torch.Tensor, no_neighbor_value: float):
    if not panels:
        return
    normalized = F.normalize(features.float(), p=2, dim=1)
    matrix = (normalized @ normalized.T).clamp(-1, 1).cpu().numpy()
    for index, panel in enumerate(panels):
        panel.left_similarity = float(matrix[index, panel.left_index]) if panel.left_index is not None else no_neighbor_value
        panel.right_similarity = float(matrix[index, panel.right_index]) if panel.right_index is not None else no_neighbor_value


def feature_value(column: str, panel: Panel, frame_width: int, frame_height: int) -> float:
    key = column.strip().lower()
    available = []
    if panel.left_index is not None:
        available.append(panel.left_similarity)
    if panel.right_index is not None:
        available.append(panel.right_similarity)
    maximum = max(available) if available else max(panel.left_similarity, panel.right_similarity)
    average = float(np.mean(available)) if available else maximum
    mapping = {
        "center_x": panel.cx, "center_y": panel.cy, "x": panel.cx, "y": panel.cy,
        "normalized_center_x": panel.cx / max(frame_width, 1),
        "normalized_center_y": panel.cy / max(frame_height, 1),
        "center_x_normalized": panel.cx / max(frame_width, 1),
        "center_y_normalized": panel.cy / max(frame_height, 1),
        "center_x_norm": panel.cx / max(frame_width, 1),
        "center_y_norm": panel.cy / max(frame_height, 1),
        "left_similarity": panel.left_similarity, "right_similarity": panel.right_similarity,
        "similarity_left": panel.left_similarity, "similarity_right": panel.right_similarity,
        "max_similarity": maximum, "max_neighbor_similarity": maximum,
        "mean_similarity": average,
        "panel_width": panel.width, "panel_height": panel.height,
        "panel_width_normalized": panel.width / max(frame_width, 1),
        "panel_height_normalized": panel.height / max(frame_height, 1),
    }
    if key not in mapping:
        raise KeyError(f"推論時に生成できない特徴量列です: {column!r}")
    return float(mapping[key])


def build_metadata(panels, columns, width, height, mean, scale):
    raw = np.asarray(
        [[feature_value(column, panel, width, height) for column in columns] for panel in panels],
        dtype=np.float32,
    )
    return raw, ((raw - mean) / scale).astype(np.float32)


def predict_experiment(experiment, panels, width, height, batch_size, device):
    if not panels:
        return [], np.empty((0, len(experiment.feature_columns)), dtype=np.float32)
    raw, standardized = build_metadata(
        panels, experiment.feature_columns, width, height,
        experiment.scaler_mean, experiment.scaler_scale,
    )
    predictions: list[Prediction] = []
    metadata_tensor = torch.from_numpy(standardized).to(device)
    with torch.inference_mode():
        for start in range(0, len(panels), batch_size):
            end = min(start + batch_size, len(panels))
            image_tensor = make_image_batch(panels, start, end, experiment.image_size, device)
            image_features = experiment.model.extract_image_features(image_tensor)
            logits = experiment.model.classify_features(image_features, metadata_tensor[start:end])
            confidence, class_id = torch.softmax(logits, dim=1).max(dim=1)
            predictions.extend(
                Prediction(experiment.labels[int(index)], float(score))
                for index, score in zip(class_id.cpu(), confidence.cpu())
            )
    return predictions, raw


def draw_predictions(frame, panels, predictions, colors, options):
    output = frame.copy()
    if options.draw_neighbor_links:
        for panel in panels:
            if panel.right_index is not None:
                other = panels[panel.right_index]
                cv2.line(output, (int(panel.cx), int(panel.cy)), (int(other.cx), int(other.cy)), (160, 160, 160), 1, cv2.LINE_AA)
    for panel, prediction in zip(panels, predictions):
        color = colors.get(prediction.label, (255, 255, 255))
        cv2.rectangle(output, (panel.x1, panel.y1), (panel.x2, panel.y2), color, options.line_width)
        parts = []
        if options.show_label:
            parts.append(prediction.label)
        if options.show_confidence:
            parts.append(f"{prediction.confidence:.2f}")
        if options.show_det_confidence:
            parts.append(f"det:{panel.det_conf:.2f}")
        if parts:
            text = " ".join(parts)
            font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            tx, ty = panel.x1, max(th + 4, panel.y1 - 4)
            # cv2.rectangle(output, (tx, ty - th - 4), (tx + tw + 4, ty + baseline), (0, 0, 0), -1)
            # cv2.putText(output, text, (tx + 2, ty - 2), font, font_scale, color, thickness, cv2.LINE_AA)
    return output


def add_title(frame, title, title_height):
    canvas = cv2.copyMakeBorder(frame, title_height, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    scale = max(0.45, min(0.8, frame.shape[1] / 900.0))
    cv2.putText(canvas, title, (12, int(title_height * 0.70)), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 2, cv2.LINE_AA)
    return canvas


def fit_to_cell(frame, cell_width, cell_height):
    height, width = frame.shape[:2]
    scale = min(cell_width / width, cell_height / height)
    rw, rh = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (rw, rh), interpolation=interpolation)
    canvas = np.zeros((cell_height, cell_width, 3), dtype=np.uint8)
    x, y = (cell_width - rw) // 2, (cell_height - rh) // 2
    canvas[y:y + rh, x:x + rw] = resized
    return canvas


def make_comparison_frame(frames, titles, options):
    columns = options.comparison_columns
    rows = math.ceil(len(frames) / columns)
    total_height = options.comparison_cell_height + options.title_height
    blank = np.zeros((total_height, options.comparison_cell_width, 3), dtype=np.uint8)
    cells = [
        add_title(fit_to_cell(frame, options.comparison_cell_width, options.comparison_cell_height), title, options.title_height)
        for frame, title in zip(frames, titles)
    ]
    cells.extend(blank.copy() for _ in range(rows * columns - len(cells)))
    return np.vstack([np.hstack(cells[r * columns:(r + 1) * columns]) for r in range(rows)])


def open_writer(path: Path, codec: str, fps: float, size: tuple[int, int]):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"動画Writerを開けません: {path} codec={codec} size={size}")
    return writer


def prediction_csv_row(video_config, experiment, frame_index, fps, panel_index, panel, prediction, raw):
    row = {
        "video_name": video_config.name,
        "video_path": str(video_config.path),
        "experiment": experiment.config.name,
        "display_name": experiment.config.title,
        "frame_index": frame_index,
        "timestamp_sec": frame_index / fps,
        "panel_index": panel_index,
        "x1": panel.x1, "y1": panel.y1, "x2": panel.x2, "y2": panel.y2,
        "center_x": panel.cx, "center_y": panel.cy,
        "left_index": panel.left_index, "right_index": panel.right_index,
        "left_similarity": panel.left_similarity,
        "right_similarity": panel.right_similarity,
        "det_confidence": panel.det_conf,
        "predicted_label": prediction.label,
        "predicted_confidence": prediction.confidence,
    }
    for column, value in zip(experiment.feature_columns, raw):
        row[f"model_feature_{column}"] = float(value)
    for key, value in video_config.tags.items():
        row[f"video_tag_{key}"] = value
    for key, value in experiment.config.tags.items():
        row[f"tag_{key}"] = value
    return row


def write_dict_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def validate_common_inputs(det_model: Path, similarity_model: Path) -> None:
    for path, label in ((det_model, "物体検知モデル"), (similarity_model, "類似度モデル")):
        if not path.is_file():
            raise FileNotFoundError(f"{label}が見つかりません: {path}")


def validate_video(video: VideoConfig) -> None:
    if not video.path.is_file():
        raise FileNotFoundError(f"入力動画が見つかりません: {video.path}")


def serializable_experiment(experiment: LoadedExperiment) -> dict[str, Any]:
    return {
        "name": experiment.config.name,
        "display_name": experiment.config.title,
        "fusion_model": str(experiment.config.fusion_model),
        "scaler_source": "checkpoint[scaler]",
        "last_n": experiment.config.last_n,
        "tags": experiment.config.tags,
        "checkpoint_format": experiment.checkpoint_format,
        "labels": experiment.labels,
        "feature_columns": experiment.feature_columns,
        "image_size": experiment.image_size,
    }


def process_video(
    video_config: VideoConfig,
    video_index: int,
    video_total: int,
    output_root: Path,
    det_model,
    loaded: list[LoadedExperiment],
    similarity_extractor,
    similarity_image_size: int,
    options: RuntimeOptions,
    device: torch.device,
    device_text: str,
    det_model_path: Path,
    similarity_model_path: Path,
    cli_max_frames: int | None,
) -> dict[str, Any]:
    validate_video(video_config)
    video_output_dir = output_root / video_config.directory_name
    video_output_dir.mkdir(parents=True, exist_ok=True)

    effective_max_frames = (
        cli_max_frames if cli_max_frames is not None
        else video_config.max_frames if video_config.max_frames is not None
        else options.max_frames
    )

    print(f"\n{'=' * 72}")
    print(f"動画 [{video_index}/{video_total}]: {video_config.name}")
    print(f"入力: {video_config.path}")
    print(f"出力: {video_output_dir}")
    print(f"max_frames: {effective_max_frames}")

    cap = cv2.VideoCapture(str(video_config.path))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video_config.path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"動画情報が不正です: fps={fps}, size={width}x{height}")

    individual_writers: dict[str, cv2.VideoWriter] = {}
    comparison_writer = None
    detection_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    frame_count = 0
    previous_panels: list[Panel] = []
    previous_predictions = {exp.config.name: [] for exp in loaded}

    try:
        if options.save_individual:
            for experiment in loaded:
                individual_writers[experiment.config.name] = open_writer(
                    video_output_dir / "individual" / f"{experiment.config.name}.mp4",
                    options.codec, fps, (width, height),
                )
        if options.save_comparison:
            rows = math.ceil(len(loaded) / options.comparison_columns)
            comparison_size = (
                options.comparison_cell_width * options.comparison_columns,
                (options.comparison_cell_height + options.title_height) * rows,
            )
            comparison_writer = open_writer(
                video_output_dir / "comparison.mp4",
                options.comparison_codec, fps, comparison_size,
            )

        sync_cuda()
        total_start = time.perf_counter()
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            if effective_max_frames > 0 and frame_count >= effective_max_frames:
                break

            if frame_count % options.infer_every == 0:
                sync_cuda()
                inference_start = time.perf_counter()
                panels = detect_panels(det_model, frame, options, device_text)
                assign_neighbors(panels, options.neighbor_mode, options.row_tolerance)
                if panels:
                    similarity_features = extract_similarity_features(
                        similarity_extractor, panels, options.batch, device, similarity_image_size
                    )
                    compute_similarities(panels, similarity_features, options.no_neighbor_value)

                experiment_times: dict[str, float] = {}
                for experiment in loaded:
                    sync_cuda()
                    experiment_start = time.perf_counter()
                    predictions, raw = predict_experiment(
                        experiment, panels, width, height, options.batch, device
                    )
                    sync_cuda()
                    experiment_times[experiment.config.name] = time.perf_counter() - experiment_start
                    previous_predictions[experiment.config.name] = predictions
                    if options.save_csv:
                        for panel_index, (panel, prediction, values) in enumerate(zip(panels, predictions, raw)):
                            detection_rows.append(prediction_csv_row(
                                video_config, experiment, frame_count, fps,
                                panel_index, panel, prediction, values,
                            ))
                previous_panels = panels
                sync_cuda()
                timing_rows.append({
                    "video_name": video_config.name,
                    "video_path": str(video_config.path),
                    "frame_index": frame_count,
                    "timestamp_sec": frame_count / fps,
                    "panel_count": len(panels),
                    "total_inference_sec": time.perf_counter() - inference_start,
                    **{f"experiment_sec_{key}": value for key, value in experiment_times.items()},
                })

            rendered_frames = []
            for experiment in loaded:
                rendered = draw_predictions(
                    frame, previous_panels, previous_predictions[experiment.config.name],
                    experiment.colors, options,
                )
                rendered_frames.append(rendered)
                writer = individual_writers.get(experiment.config.name)
                if writer is not None:
                    writer.write(rendered)

            if comparison_writer is not None:
                comparison_writer.write(make_comparison_frame(
                    rendered_frames, [exp.config.title for exp in loaded], options
                ))

            frame_count += 1
            if frame_count % 100 == 0:
                elapsed = time.perf_counter() - total_start
                print(
                    f"[{video_index}/{video_total}] {frame_count:,}/{total_frames:,} frames | "
                    f"speed={frame_count / elapsed if elapsed > 0 else 0.0:.2f} fps | "
                    f"panels={len(previous_panels)}"
                )
    finally:
        sync_cuda()
        total_time = time.perf_counter() - total_start if "total_start" in locals() else 0.0
        cap.release()
        for writer in individual_writers.values():
            writer.release()
        if comparison_writer is not None:
            comparison_writer.release()

    if options.save_csv:
        write_dict_rows(video_output_dir / "predictions.csv", detection_rows)
        write_dict_rows(video_output_dir / "timings.csv", timing_rows)

    summary = {
        "status": "success",
        "video_name": video_config.name,
        "video": str(video_config.path),
        "video_tags": video_config.tags,
        "output_dir": str(video_output_dir),
        "det_model": str(det_model_path),
        "similarity_model": str(similarity_model_path),
        "device": str(device),
        "frame_count": frame_count,
        "source_total_frames": total_frames,
        "source_fps": fps,
        "source_size": [width, height],
        "effective_max_frames": effective_max_frames,
        "total_processing_sec": total_time,
        "average_processing_fps": frame_count / total_time if total_time > 0 else 0.0,
        "runtime": asdict(options),
        "experiments": [serializable_experiment(exp) for exp in loaded],
    }
    (video_output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"完了: {video_config.name} | {frame_count} frames | {total_time:.2f} sec")
    return summary


def main() -> None:
    args = parse_args()
    if args.write_example_config is not None:
        target = args.write_example_config.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(example_config(), ensure_ascii=False, indent=2), encoding="utf-8")
        print("設定雛形を作成しました:", target)
        if args.config is None:
            return

    data, base_dir = read_config(args)
    videos = parse_videos(data, base_dir, args)
    det_model_path = resolve_path(args.det_model or data["det_model"], base_dir)
    similarity_model_path = resolve_path(args.similarity_model or data["similarity_model"], base_dir)
    output_root = resolve_path(args.output_dir or data.get("output_dir", "outputs"), base_dir)
    device_text = str(args.device or data.get("device", "0"))
    device = torch_device(device_text)
    options = runtime_options(data, args)
    configs = parse_experiments(data, base_dir)
    validate_common_inputs(det_model_path, similarity_model_path)

    output_root.mkdir(parents=True, exist_ok=True)
    print(f"使用デバイス: {device}")
    print(f"動画数: {len(videos)}")
    print(f"実験数: {len(configs)}")

    loaded: list[LoadedExperiment] = []
    for index, config in enumerate(configs, 1):
        print(f"[{index}/{len(configs)}] checkpoint読み込み: {config.title}")
        loaded.append(load_experiment(config, device))
        print(
            f"  format={loaded[-1].checkpoint_format}, imgsz={loaded[-1].image_size}, "
            f"features={loaded[-1].feature_columns}"
        )

    similarity_extractor, similarity_dim, similarity_linear = load_similarity_extractor(
        similarity_model_path, device
    )
    similarity_image_size = int(data.get("similarity_image_size", loaded[0].image_size))
    print(f"類似度Linear: {similarity_linear}, dim={similarity_dim}, imgsz={similarity_image_size}")

    for video in videos:
        validate_video(video)
    if args.dry_run:
        print("dry-run成功: 全動画、設定、checkpoint、Scalerの整合性を確認しました")
        return

    # 重いモデルは一度だけ読み込み、全動画で再利用する。
    det_model = YOLO(str(det_model_path))
    batch_start = time.perf_counter()
    summaries: list[dict[str, Any]] = []
    batch_timing_rows: list[dict[str, Any]] = []

    for index, video_config in enumerate(videos, 1):
        video_start = time.perf_counter()
        try:
            summary = process_video(
                video_config=video_config,
                video_index=index,
                video_total=len(videos),
                output_root=output_root,
                det_model=det_model,
                loaded=loaded,
                similarity_extractor=similarity_extractor,
                similarity_image_size=similarity_image_size,
                options=options,
                device=device,
                device_text=device_text,
                det_model_path=det_model_path,
                similarity_model_path=similarity_model_path,
                cli_max_frames=args.max_frames,
            )
            summaries.append(summary)
            batch_timing_rows.append({
                "video_name": video_config.name,
                "video_path": str(video_config.path),
                "status": "success",
                "frame_count": summary["frame_count"],
                "processing_sec": summary["total_processing_sec"],
                "average_processing_fps": summary["average_processing_fps"],
                "error": "",
            })
        except Exception as exc:
            elapsed = time.perf_counter() - video_start
            failure = {
                "status": "failed",
                "video_name": video_config.name,
                "video": str(video_config.path),
                "output_dir": str(output_root / video_config.directory_name),
                "processing_sec_before_failure": elapsed,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            summaries.append(failure)
            batch_timing_rows.append({
                "video_name": video_config.name,
                "video_path": str(video_config.path),
                "status": "failed",
                "frame_count": 0,
                "processing_sec": elapsed,
                "average_processing_fps": 0.0,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"失敗: {video_config.name}: {type(exc).__name__}: {exc}")
            if not args.continue_on_error:
                batch_summary = {
                    "status": "failed",
                    "output_root": str(output_root),
                    "total_videos": len(videos),
                    "completed_videos": sum(s.get("status") == "success" for s in summaries),
                    "failed_videos": sum(s.get("status") == "failed" for s in summaries),
                    "batch_processing_sec": time.perf_counter() - batch_start,
                    "videos": summaries,
                }
                (output_root / "batch_summary.json").write_text(
                    json.dumps(batch_summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                write_dict_rows(output_root / "batch_timings.csv", batch_timing_rows)
                raise

    batch_elapsed = time.perf_counter() - batch_start
    succeeded = sum(s.get("status") == "success" for s in summaries)
    failed = sum(s.get("status") == "failed" for s in summaries)
    batch_summary = {
        "status": "success" if failed == 0 else "completed_with_errors",
        "output_root": str(output_root),
        "device": str(device),
        "total_videos": len(videos),
        "completed_videos": succeeded,
        "failed_videos": failed,
        "total_frames": sum(int(s.get("frame_count", 0)) for s in summaries),
        "batch_processing_sec": batch_elapsed,
        "videos": summaries,
    }
    (output_root / "batch_summary.json").write_text(
        json.dumps(batch_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_dict_rows(output_root / "batch_timings.csv", batch_timing_rows)

    print(f"\n{'=' * 72}")
    print("全動画の処理が完了しました")
    print("出力ルート:", output_root)
    print(f"成功: {succeeded}/{len(videos)}")
    print(f"失敗: {failed}/{len(videos)}")
    print(f"総処理時間: {batch_elapsed:.2f} sec")


if __name__ == "__main__":
    main()
