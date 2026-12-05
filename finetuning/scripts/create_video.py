#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""検出した太陽光パネルを画像・座標・左右近傍類似度で分類して動画へ描画する。

対応する融合checkpoint:
1. 旧2段階形式: stage1_model_state_dictを含む
2. CNN完全固定形式: cnn_train_mode == "frozen"
3. CNN部分解凍形式: cnn_train_mode == "partial"
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="検出パネルを画像・座標・左右近傍類似度で分類して結果動画を作成"
    )
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--det-model", required=True, type=Path)
    parser.add_argument("--fusion-model", required=True, type=Path)
    parser.add_argument("--similarity-model", required=True, type=Path)
    parser.add_argument("--scaler", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--pretrained-yolo", default=None,
        help="省略時は融合checkpoint内のpretrained_modelを使用",
    )
    parser.add_argument("--device", default="0", help='例: "0" または "cpu"')
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--det-iou", type=float, default=0.45)
    parser.add_argument("--infer-every", type=int, default=3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--row-tolerance", type=float, default=0.65)
    parser.add_argument("--neighbor-mode", choices=["row", "global"], default="row")
    parser.add_argument("--no-neighbor-value", type=float, default=0.0)
    parser.add_argument("--show-label", action="store_true")
    parser.add_argument("--show-confidence", action="store_true")
    parser.add_argument("--line-width", type=int, default=2)
    parser.add_argument("--measure-interval", type=int, default=100)
    parser.add_argument("--graph-output", type=Path, default=None)
    parser.add_argument("--detections-csv", type=Path, default=None)
    parser.add_argument("--codec", default="mp4v")
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def torch_device(device_text: str) -> torch.device:
    if device_text.lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    token = device_text.split(",")[0].strip()
    return torch.device(f"cuda:{token}")


def find_last_linear(module: nn.Module):
    found = [(name, child) for name, child in module.named_modules()
             if isinstance(child, nn.Linear)]
    if not found:
        raise RuntimeError("YOLO分類モデル内にnn.Linearが見つかりません")
    return found[-1]


def replace_module(root: nn.Module, dotted_name: str, new_module: nn.Module):
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


def get_yolo_blocks(image_model: nn.Module):
    blocks = getattr(image_model, "model", None)
    if blocks is None or not isinstance(blocks, (nn.Sequential, nn.ModuleList)):
        raise RuntimeError("YOLOのmodelブロックを取得できません")
    return list(blocks)


class ImageFeatureExtractor(nn.Module):
    """任意のYOLO分類モデルの最終Linear直前の特徴を取得する。"""
    def __init__(self, image_model: nn.Module, target_linear: nn.Linear):
        super().__init__()
        self.image_model = image_model
        self.target_linear = target_linear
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
    """新Notebookと同じモジュール名・構造を持つYOLO特徴抽出器。"""
    def __init__(self, pretrained_model_name, mode, unfreeze_last_n_blocks):
        super().__init__()
        self.mode = mode
        self.image_model = YOLO(str(pretrained_model_name)).model
        self.linear_name, self.target_linear = find_last_linear(self.image_model)
        self.feature_dim = self.target_linear.in_features
        self.captured_feature = None
        self.hook_handle = self.target_linear.register_forward_pre_hook(
            self._capture_feature
        )

        for parameter in self.image_model.parameters():
            parameter.requires_grad = False

        self.trainable_blocks = []
        if mode == "partial":
            blocks = get_yolo_blocks(self.image_model)
            count = min(int(unfreeze_last_n_blocks), len(blocks))
            self.trainable_blocks = blocks[-count:]
            for block in self.trainable_blocks:
                for parameter in block.parameters():
                    parameter.requires_grad = True
            for parameter in self.target_linear.parameters():
                parameter.requires_grad = False

        self.image_model.eval()

    def _capture_feature(self, _module, inputs):
        feature = inputs[0]
        self.captured_feature = (
            torch.flatten(feature, start_dim=1) if feature.ndim > 2 else feature
        )

    def train(self, mode=True):
        super().train(mode)
        self.image_model.eval()
        return self

    def forward(self, images):
        self.captured_feature = None
        _ = self.image_model(images)
        if self.captured_feature is None:
            raise RuntimeError("分類Linear直前の画像特徴を取得できませんでした")
        return self.captured_feature


class FusionHead(nn.Module):
    """新Notebookの完全固定・部分解凍形式で使用する融合ヘッド。"""
    def __init__(self, image_dim: int, metadata_dim: int, num_classes: int):
        super().__init__()
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(image_dim + 32, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def classify_features(self, image_features, metadata):
        metadata_features = self.metadata_encoder(metadata)
        return self.classifier(torch.cat([image_features, metadata_features], dim=1))

    def forward(self, image_features, metadata):
        return self.classify_features(image_features, metadata)


class NewFusionInferenceModel(nn.Module):
    """新形式の特徴抽出器とFusionHeadをまとめる推論モデル。"""
    def __init__(self, extractor: YOLOFeatureExtractor, fusion_head: FusionHead):
        super().__init__()
        self.extractor = extractor
        self.fusion_head = fusion_head

    def extract_image_features(self, images):
        return self.extractor(images)

    def classify_features(self, image_features, metadata):
        return self.fusion_head.classify_features(image_features, metadata)

    def forward(self, images, metadata):
        return self.classify_features(self.extract_image_features(images), metadata)


class LegacyFusionClassifier(nn.Module):
    """旧2段階Notebookと同じ構造。"""
    def __init__(self, extractor, image_dim: int, metadata_dim: int, num_classes: int):
        super().__init__()
        self.extractor = extractor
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
        metadata_features = self.metadata_encoder(metadata)
        return self.classifier(torch.cat([image_features, metadata_features], dim=1))

    def forward(self, images, metadata):
        return self.classify_features(self.extract_image_features(images), metadata)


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
    predicted_label: str = ""
    predicted_confidence: float = 0.0


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def detect_checkpoint_format(checkpoint: dict) -> str:
    mode = checkpoint.get("cnn_train_mode")
    if mode in {"frozen", "partial"}:
        return mode
    if "stage1_model_state_dict" in checkpoint:
        return "legacy_two_stage"
    raise KeyError(
        "未対応の融合checkpoint形式です。cnn_train_modeまたは"
        "stage1_model_state_dictがありません。\n"
        f"保存キー: {sorted(checkpoint.keys())}"
    )


def load_new_model(checkpoint, args, device, labels, feature_columns, image_size,
                   pretrained_name, checkpoint_format):
    image_dim = int(checkpoint["image_feature_dim"])
    unfreeze_count = int(checkpoint.get("unfreeze_last_n_blocks", 1))
    extractor = YOLOFeatureExtractor(
        pretrained_name, checkpoint_format, unfreeze_count
    ).to(device)

    if extractor.feature_dim != image_dim:
        raise RuntimeError(
            "checkpointとYOLOの画像特徴次元が一致しません。"
            f"checkpoint={image_dim}, YOLO={extractor.feature_dim}"
        )

    head = FusionHead(image_dim, len(feature_columns), len(labels)).to(device)

    if checkpoint_format == "frozen":
        # frozenのstate_dictはFusionHead単体。
        head.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model = NewFusionInferenceModel(extractor, head)
    else:
        # partialのstate_dictはEndToEndFusionModel相当で、
        # キーは extractor.* と fusion_head.* から始まる。
        model = NewFusionInferenceModel(extractor, head)
        state = checkpoint["model_state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        # Notebook側の登録方法によりtarget_linearの別名キーが重複し得る。
        meaningful_missing = [k for k in missing if "target_linear" not in k]
        meaningful_unexpected = [k for k in unexpected if "target_linear" not in k]
        if meaningful_missing or meaningful_unexpected:
            raise RuntimeError(
                "partial checkpointの復元に失敗しました。\n"
                f"missing={meaningful_missing}\n"
                f"unexpected={meaningful_unexpected}"
            )

    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def load_legacy_model(checkpoint, device, labels, feature_columns, pretrained_name):
    yolo_core = YOLO(str(pretrained_name)).model
    linear_name, old_linear = find_last_linear(yolo_core)
    image_dim = int(checkpoint.get("image_feature_dim", old_linear.in_features))

    replacement = nn.Linear(old_linear.in_features, len(labels))
    replace_module(yolo_core, linear_name, replacement)
    _, stage1_linear = find_last_linear(yolo_core)
    yolo_core.load_state_dict(checkpoint["stage1_model_state_dict"], strict=True)
    yolo_core.to(device).eval()
    for parameter in yolo_core.parameters():
        parameter.requires_grad = False

    extractor = ImageFeatureExtractor(yolo_core, stage1_linear)
    model = LegacyFusionClassifier(
        extractor, image_dim, len(feature_columns), len(labels)
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model


def load_models(args, device):
    checkpoint = load_checkpoint(args.fusion_model)
    checkpoint_format = detect_checkpoint_format(checkpoint)

    labels = list(checkpoint["labels"])
    feature_columns = list(checkpoint["feature_columns"])
    image_size = int(args.imgsz or checkpoint.get("image_size", 224))
    pretrained_name = args.pretrained_yolo or checkpoint.get("pretrained_model")
    if not pretrained_name:
        raise ValueError(
            "事前学習YOLO名がcheckpointにありません。"
            "--pretrained-yolo yolo11n-cls.pt のように指定してください"
        )

    print("融合checkpoint形式:", checkpoint_format)
    print("融合CNN基準モデル:", pretrained_name)

    if checkpoint_format == "legacy_two_stage":
        fusion_model = load_legacy_model(
            checkpoint, device, labels, feature_columns, pretrained_name
        )
    else:
        fusion_model = load_new_model(
            checkpoint, args, device, labels, feature_columns, image_size,
            pretrained_name, checkpoint_format,
        )

    det_model = YOLO(str(args.det_model))
    return det_model, fusion_model, labels, feature_columns, image_size


def load_similarity_extractor(model_path: Path, device: torch.device):
    similarity_yolo = YOLO(str(model_path))
    similarity_core = similarity_yolo.model.to(device).eval()
    linear_name, final_linear = find_last_linear(similarity_core)
    extractor = ImageFeatureExtractor(similarity_core, final_linear).to(device).eval()
    for parameter in similarity_core.parameters():
        parameter.requires_grad = False
    print("類似度モデルの分類Linear:", linear_name)
    print("類似度特徴次元:", final_linear.in_features)
    return similarity_yolo, extractor


def load_scaler(path: Path, expected_columns: list[str]):
    info = json.loads(path.read_text(encoding="utf-8"))
    columns = list(info["feature_columns"])
    if columns != expected_columns:
        raise ValueError(
            "融合モデルとScalerの特徴量列が一致しません。\n"
            f"model={expected_columns}\nscaler={columns}"
        )
    mean = np.asarray(info["mean"], dtype=np.float32)
    scale = np.asarray(info["scale"], dtype=np.float32)
    if len(mean) != len(columns) or len(scale) != len(columns):
        raise ValueError("Scalerのmean/scaleの長さが不正です")
    return mean, np.where(scale == 0, 1.0, scale)


def image_to_normalized_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    array = np.ascontiguousarray(image_rgb.transpose(2, 0, 1))
    tensor = torch.from_numpy(array).float().div(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


def resize_rgb_with_cv2(image_rgb: np.ndarray, image_size: int) -> np.ndarray:
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("空の画像はリサイズできません")
    height, width = image_rgb.shape[:2]
    interpolation = (
        cv2.INTER_AREA if width > image_size or height > image_size
        else cv2.INTER_LINEAR
    )
    return np.ascontiguousarray(cv2.resize(
        image_rgb, (image_size, image_size), interpolation=interpolation
    ))


def detect_panels(det_model, frame, args, frame_width, frame_height):
    results = det_model.predict(
        source=frame, conf=args.det_conf, iou=args.det_iou,
        device=args.device, verbose=False,
    )
    panels = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].detach().cpu().numpy().astype(int)
            x1 = int(np.clip(x1, 0, frame_width - 1))
            y1 = int(np.clip(y1, 0, frame_height - 1))
            x2 = int(np.clip(x2, x1 + 1, frame_width))
            y2 = int(np.clip(y2, y1 + 1, frame_height))
            crop_bgr = frame[y1:y2, x1:x2]
            if crop_bgr.size == 0 or crop_bgr.shape[0] < 10 or crop_bgr.shape[1] < 10:
                continue
            conf = float(box.conf[0].detach().cpu()) if box.conf is not None else 0.0
            panels.append(Panel(
                x1, y1, x2, y2, (x1 + x2) / 2.0, (y1 + y2) / 2.0,
                x2 - x1, y2 - y1, conf,
                cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB),
            ))
    return panels


def extract_features(fusion_model, similarity_extractor, panels, batch_size,
                     device, image_size):
    if not panels:
        empty = torch.empty((0, 0), device=device)
        return empty, empty
    fusion_outputs, similarity_outputs = [], []
    with torch.inference_mode():
        for start in range(0, len(panels), batch_size):
            batch = []
            for panel in panels[start:start + batch_size]:
                resized = resize_rgb_with_cv2(panel.crop_rgb, image_size)
                batch.append(image_to_normalized_tensor(resized))
            tensor = torch.stack(batch).to(device, non_blocking=True)
            fusion_outputs.append(fusion_model.extract_image_features(tensor))
            similarity_outputs.append(similarity_extractor(tensor))
    return torch.cat(fusion_outputs), torch.cat(similarity_outputs)


def assign_rows(panels: list[Panel], tolerance_multiplier: float):
    if not panels:
        return []
    tolerance = max(5.0, float(np.median([p.height for p in panels])) * tolerance_multiplier)
    rows, row_means = [], []
    for index in sorted(range(len(panels)), key=lambda i: panels[i].cy):
        candidates = [(abs(panels[index].cy - mean), rid)
                      for rid, mean in enumerate(row_means)
                      if abs(panels[index].cy - mean) <= tolerance]
        if not candidates:
            rows.append([index])
            row_means.append(panels[index].cy)
        else:
            _, rid = min(candidates)
            rows[rid].append(index)
            row_means[rid] = float(np.mean([panels[i].cy for i in rows[rid]]))
    for row in rows:
        row.sort(key=lambda i: panels[i].cx)
    return rows


def assign_neighbors(panels, mode, row_tolerance):
    groups = ([sorted(range(len(panels)), key=lambda i: panels[i].cx)]
              if mode == "global" else assign_rows(panels, row_tolerance))
    for group in groups:
        for pos, index in enumerate(group):
            panels[index].left_index = group[pos - 1] if pos > 0 else None
            panels[index].right_index = group[pos + 1] if pos + 1 < len(group) else None


def compute_similarities(panels, image_features, no_neighbor_value):
    if not panels:
        return
    normalized = F.normalize(image_features.float(), p=2, dim=1)
    similarity = (normalized @ normalized.T).clamp(-1, 1).cpu().numpy()
    for i, panel in enumerate(panels):
        panel.left_similarity = (
            float(similarity[i, panel.left_index])
            if panel.left_index is not None else no_neighbor_value
        )
        panel.right_similarity = (
            float(similarity[i, panel.right_index])
            if panel.right_index is not None else no_neighbor_value
        )


def feature_value(column, panel, frame_width, frame_height):
    key = column.strip().lower()
    available = []
    if panel.left_index is not None:
        available.append(panel.left_similarity)
    if panel.right_index is not None:
        available.append(panel.right_similarity)
    max_similarity = max(available) if available else max(
        panel.left_similarity, panel.right_similarity
    )
    mean_similarity = float(np.mean(available)) if available else max_similarity
    mapping = {
        "center_x": panel.cx, "center_y": panel.cy,
        "x": panel.cx, "y": panel.cy,
        "normalized_center_x": panel.cx / max(frame_width, 1),
        "normalized_center_y": panel.cy / max(frame_height, 1),
        "center_x_normalized": panel.cx / max(frame_width, 1),
        "center_y_normalized": panel.cy / max(frame_height, 1),
        "center_x_norm": panel.cx / max(frame_width, 1),
        "center_y_norm": panel.cy / max(frame_height, 1),
        "left_similarity": panel.left_similarity,
        "right_similarity": panel.right_similarity,
        "similarity_left": panel.left_similarity,
        "similarity_right": panel.right_similarity,
        "max_similarity": max_similarity,
        "max_neighbor_similarity": max_similarity,
        "mean_similarity": mean_similarity,
        "panel_width": panel.width, "panel_height": panel.height,
        "panel_width_normalized": panel.width / max(frame_width, 1),
        "panel_height_normalized": panel.height / max(frame_height, 1),
    }
    if key not in mapping:
        raise KeyError(f"推論時に生成できない特徴量列です: {column!r}")
    return float(mapping[key])


def build_metadata(panels, columns, width, height, mean, scale):
    raw = np.asarray([
        [feature_value(c, p, width, height) for c in columns] for p in panels
    ], dtype=np.float32)
    return raw, ((raw - mean) / scale).astype(np.float32)


def classify_panels(model, image_features, metadata, labels, batch_size, device):
    if len(metadata) == 0:
        return []
    metadata_tensor = torch.from_numpy(metadata).to(device)
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(metadata), batch_size):
            end = min(start + batch_size, len(metadata))
            logits = model.classify_features(
                image_features[start:end], metadata_tensor[start:end]
            )
            confidence, class_id = torch.softmax(logits, 1).max(1)
            predictions.extend((labels[int(i)], float(c))
                               for i, c in zip(class_id.cpu(), confidence.cpu()))
    return predictions


def draw_panels(frame, panels, colors, args):
    for panel in panels:
        color = colors.get(panel.predicted_label, (255, 255, 255))
        cv2.rectangle(frame, (panel.x1, panel.y1), (panel.x2, panel.y2),
                      color, args.line_width)
        parts = []
        if args.show_label:
            parts.append(panel.predicted_label)
        if args.show_confidence:
            parts.append(f"{panel.predicted_confidence:.2f}")
        if parts:
            text = " ".join(parts)
            font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
            tx, ty = panel.x1, max(th + 4, panel.y1 - 4)
            cv2.rectangle(frame, (tx, ty - th - 4), (tx + tw + 4, ty + baseline),
                          (0, 0, 0), -1)
            cv2.putText(frame, text, (tx + 2, ty - 2), font, scale, color,
                        thickness, cv2.LINE_AA)


def csv_row(frame_index, timestamp_sec, panel_index, panel, raw, columns):
    row = {
        "frame_index": frame_index, "timestamp_sec": timestamp_sec,
        "panel_index": panel_index, "x1": panel.x1, "y1": panel.y1,
        "x2": panel.x2, "y2": panel.y2, "center_x": panel.cx,
        "center_y": panel.cy, "left_index": panel.left_index,
        "right_index": panel.right_index,
        "left_similarity": panel.left_similarity,
        "right_similarity": panel.right_similarity,
        "det_confidence": panel.det_conf,
        "predicted_label": panel.predicted_label,
        "predicted_confidence": panel.predicted_confidence,
    }
    for column, value in zip(columns, raw):
        row[f"model_feature_{column}"] = float(value)
    return row


def main():
    args = parse_args()
    for path, name in (
        (args.video, "動画"), (args.det_model, "物体検知モデル"),
        (args.fusion_model, "融合分類モデル"),
        (args.similarity_model, "類似度用YOLO画像分類モデル"),
        (args.scaler, "Scaler"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{name}が見つかりません: {path}")
    if args.infer_every < 1 or args.batch < 1 or args.measure_interval < 1:
        raise ValueError("--infer-every、--batch、--measure-intervalは1以上です")

    device = torch_device(args.device)
    print("使用デバイス:", device)
    print("モデルを読み込んでいます...")
    det_model, fusion_model, labels, columns, image_size = load_models(args, device)
    similarity_yolo, similarity_extractor = load_similarity_extractor(
        args.similarity_model, device
    )
    scaler_mean, scaler_scale = load_scaler(args.scaler, columns)
    print("分類ラベル:", labels)
    print("入力特徴量:", columns)
    print("分類画像サイズ:", image_size)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        raise RuntimeError("動画FPSを取得できません")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*args.codec), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"出力動画を作成できません: {args.output}")

    graph_path = args.graph_output or args.output.with_name(
        args.output.stem + "_processing_time.png"
    )
    csv_path = args.detections_csv or args.output.with_name(
        args.output.stem + "_detections.csv"
    )
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    frame_count, previous_panels = 0, []
    time_records, frame_records, detection_rows = [], [], []
    sync_cuda()
    total_start = block_start = time.perf_counter()
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
            if frame_count % args.infer_every == 0:
                panels = detect_panels(det_model, frame, args, width, height)
                if panels:
                    image_features, similarity_features = extract_features(
                        fusion_model, similarity_extractor, panels, args.batch,
                        device, image_size,
                    )
                    assign_neighbors(panels, args.neighbor_mode, args.row_tolerance)
                    compute_similarities(panels, similarity_features,
                                         args.no_neighbor_value)
                    raw, standardized = build_metadata(
                        panels, columns, width, height, scaler_mean, scaler_scale
                    )
                    predictions = classify_panels(
                        fusion_model, image_features, standardized,
                        labels, args.batch, device,
                    )
                    for panel, (label, confidence) in zip(panels, predictions):
                        panel.predicted_label = label
                        panel.predicted_confidence = confidence
                    for panel_index, (panel, values) in enumerate(zip(panels, raw)):
                        detection_rows.append(csv_row(
                            frame_count, frame_count / fps, panel_index,
                            panel, values, columns,
                        ))
                previous_panels = panels

            draw_panels(frame, previous_panels, DEFAULT_COLORS, args)
            writer.write(frame)
            frame_count += 1
            if frame_count % args.measure_interval == 0:
                sync_cuda()
                now = time.perf_counter()
                elapsed = now - block_start
                time_records.append(elapsed)
                frame_records.append(frame_count)
                print(f"{frame_count:,}/{total_frames:,} frames | "
                      f"{elapsed:.2f} sec | {args.measure_interval / elapsed:.2f} fps | "
                      f"panels={len(previous_panels)}")
                block_start = now
    finally:
        sync_cuda()
        total_time = time.perf_counter() - total_start
        cap.release()
        writer.release()

    if detection_rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
            csv_writer = csv.DictWriter(file, fieldnames=list(detection_rows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(detection_rows)
        print("検出結果CSV:", csv_path)

    if time_records:
        plt.figure(figsize=(10, 6))
        plt.plot(frame_records, time_records, marker="o")
        plt.xlabel("Processed frame")
        plt.ylabel(f"Processing time per {args.measure_interval} frames [sec]")
        plt.title(f"Processing time per {args.measure_interval} frames")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(graph_path, dpi=150)
        plt.close()
        print("処理時間グラフ:", graph_path)

    print("処理完了")
    print("結果動画:", args.output)
    print("処理フレーム数:", frame_count)
    print(f"総処理時間: {total_time:.2f} sec")
    print(f"平均処理FPS: {frame_count / total_time if total_time > 0 else 0:.3f}")


if __name__ == "__main__":
    main()
