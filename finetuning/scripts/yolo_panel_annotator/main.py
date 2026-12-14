#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""太陽光パネル 物体検知アノテーション & 画像分類データセット作成・確認修正統合アプリ

タブ1: アノテーション & 切り抜き (物体検知)
タブ2: データセット作成 (画像分類モデル自動ラベリング / 確認・クリック修正 / 類似度計算)

タブ2（確認・修正ビューア）操作キー:
    Tab       モード切り替え（要確認モード ⇔ 元画像一覧・クリック修正モード）
    1         normal
    2         hot
    3         cluster_disconnection
    4         crack
    5〜9      追加クラス（登録されている場合）
    A / D     前後の元画像へ移動
    ← / →     前後の要確認パネルへ移動
    B         パネル枠の表示・非表示切替
    U         直前の分類変更を元に戻す (Undo)
    Ctrl+S    CSV保存（アトミック保存）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import threading
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NEIGHBOR_SLOTS = ("left2", "left1", "right1", "right2")

# 基本4クラス（すべて英語表記に統一）
DEFAULT_CLASSES = ["normal", "hot", "cluster_disconnection", "crack"]

# モデル出力や既存CSVの別名を4クラスへ自動正規化するデフォルトマッピング
DEFAULT_CLASS_MAPPING = {
    "normal": "normal",
    "正常": "normal",
    "hot": "hot",
    "hotspot": "hot",
    "ホットスポット": "hot",
    "cluster_disconnection": "cluster_disconnection",
    "cluster": "cluster_disconnection",
    "クラスター断線": "cluster_disconnection",
    "crack": "crack",
    "クラック": "crack",
}

LABEL_COLORS = {
    "normal": (0, 220, 0),
    "hot": (255, 40, 40),
    "cluster_disconnection": (255, 210, 0),
    "crack": (0, 200, 255),
}
EXTRA_PALETTE = [
    (255, 105, 180),
    (180, 120, 255),
    (255, 140, 0),
    (64, 224, 208),
    (173, 255, 47),
]

MODE_REVIEW = "review"
MODE_OVERVIEW = "overview"
FILTER_ALL = "all"

CROP_CSV_COLUMNS = [
    "dataset_origin",
    "panel_id",
    "source_image",
    "panel_image",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
    "width",
    "height",
    "x_norm",
    "y_norm",
    "width_norm",
    "height_norm",
    "image_width",
    "image_height",
]

SIMILARITY_REQUIRED_COLUMNS = {
    "panel_id",
    "source_image",
    "panel_image",
    "center_x",
    "center_y",
    "height",
}


# =====================================================================
# 共通ユーティリティ
# =====================================================================

def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y"})


def safe_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def safe_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def atomic_save_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    df.to_csv(temporary, index=False, encoding="utf-8-sig", na_rep="")
    os.replace(temporary, path)


def load_font(size: int):
    for path in [
        Path("C:/Windows/Fonts/meiryo.ttc"),
        Path("C:/Windows/Fonts/YuGothM.ttc"),
        Path("C:/Windows/Fonts/msgothic.ttc"),
    ]:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def normalize_label_name(label: str | None, mapping: dict[str, str] | None = None) -> str:
    text = safe_text(label)
    if not text:
        return ""
    merged_map = dict(DEFAULT_CLASS_MAPPING)
    if mapping:
        for k, v in mapping.items():
            if str(k).strip() and str(v).strip():
                merged_map[str(k).strip().lower()] = str(v).strip()
    return merged_map.get(text.lower(), text)


def get_label_color(label: str | None, all_labels: list[str] | None = None) -> tuple[int, int, int]:
    norm = normalize_label_name(label)
    if not norm:
        return (220, 220, 220)
    if norm in LABEL_COLORS:
        return LABEL_COLORS[norm]
    if all_labels and norm in all_labels:
        extra_list = [c for c in all_labels if c not in LABEL_COLORS]
        idx = extra_list.index(norm)
        return EXTRA_PALETTE[idx % len(EXTRA_PALETTE)]
    return (0, 200, 255)


def get_label_display_name(label: str | None) -> str:
    norm = normalize_label_name(label)
    return norm if norm else "unlabeled"


# =====================================================================
# バウンディングボックス & YOLOデータセット出力ユーティリティ（物体検知用）
# =====================================================================

@dataclass
class Box:
    cls: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float | None = None

    def norm(self, width, height):
        x1, x2 = sorted((max(0.0, self.x1), min(float(width), self.x2)))
        y1, y2 = sorted((max(0.0, self.y1), min(float(height), self.y2)))
        return (
            self.cls,
            (x1 + x2) / (2 * width),
            (y1 + y2) / (2 * height),
            (x2 - x1) / width,
            (y2 - y1) / height,
        )

    def area(self):
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def box_overlap_metrics(a: Box, b: Box):
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)

    intersection = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = a.area()
    area_b = b.area()
    union = area_a + area_b - intersection

    iou = intersection / union if union > 0 else 0.0
    smaller_area = min(area_a, area_b)
    smaller_coverage = intersection / smaller_area if smaller_area > 0 else 0.0
    return iou, smaller_coverage


def remove_duplicate_boxes(
    boxes,
    iou_threshold=0.70,
    containment_threshold=0.90,
    class_aware=True,
):
    def priority(box):
        return float("inf") if box.conf is None else float(box.conf)

    candidates = sorted(boxes, key=priority, reverse=True)
    kept = []

    for candidate in candidates:
        duplicate = False
        for accepted in kept:
            if class_aware and candidate.cls != accepted.cls:
                continue

            iou, smaller_coverage = box_overlap_metrics(candidate, accepted)
            if iou >= iou_threshold or smaller_coverage >= containment_threshold:
                duplicate = True
                break

        if not duplicate:
            kept.append(candidate)

    kept.sort(key=lambda box: (box.y1, box.x1))
    return kept


def allocate_counts(n, split):
    names = ("train", "val", "test")
    vals = [max(0.0, float(split.get(k, 0))) for k in names]
    total = sum(vals)
    if total <= 0:
        raise ValueError("export.split の合計は0より大きくしてください")

    vals = [v / total for v in vals]
    raw = [n * v for v in vals]
    counts = [int(x) for x in raw]
    remainder = n - sum(counts)
    order = sorted(range(3), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[:remainder]:
        counts[i] += 1
    return dict(zip(names, counts))


def export_dataset(source, images, ann_path, classes, cfg):
    source = Path(source).resolve()
    out = Path(cfg.get("output_dir", "../yolo_dataset"))
    out = (source / out).resolve() if not out.is_absolute() else out.resolve()

    if out == source:
        raise ValueError("出力先を元画像フォルダと同じ場所にはできません")

    ann_root = (source / ".annotations").resolve()
    if out == ann_root or out.is_relative_to(ann_root):
        raise ValueError(
            "出力先を .annotations 内にはできません。既存アノテーション保護のため停止しました"
        )

    for name in ("images", "labels"):
        target = out / name
        if target.exists():
            shutil.rmtree(target)

    out.mkdir(parents=True, exist_ok=True)
    items = [Path(p).resolve() for p in images]
    random.Random(int(cfg.get("seed", 42))).shuffle(items)
    counts = allocate_counts(
        len(items), cfg.get("split", {"train": 0.8, "val": 0.2, "test": 0.0})
    )

    groups = {}
    pos = 0
    for split in ("train", "val", "test"):
        groups[split] = items[pos : pos + counts[split]]
        pos += counts[split]

    manifest_items = []
    for split, paths in groups.items():
        if not paths:
            continue

        image_dir = out / "images" / split
        label_dir = out / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)

        for image_path in paths:
            relative = image_path.relative_to(source)
            stem = "__".join(relative.with_suffix("").parts)
            image_name = stem + image_path.suffix.lower()
            label_name = stem + ".txt"

            shutil.copy2(image_path, image_dir / image_name)
            annotation_path = ann_path(image_path)
            label_text = (
                annotation_path.read_text(encoding="utf-8")
                if annotation_path.exists()
                else ""
            )
            (label_dir / label_name).write_text(label_text, encoding="utf-8")

            manifest_items.append(
                {
                    "source": relative.as_posix(),
                    "split": split,
                    "image": f"images/{split}/{image_name}",
                    "label": f"labels/{split}/{label_name}",
                }
            )

    lines = [f"path: {out.as_posix()}"]
    for split in ("train", "val", "test"):
        if groups[split]:
            lines.append(f"{split}: images/{split}")
    lines += ["names:"] + [
        f"  {i}: {json.dumps(name, ensure_ascii=False)}"
        for i, name in enumerate(classes)
    ]
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "source": str(source),
        "count": len(items),
        "classes": classes,
        "seed": int(cfg.get("seed", 42)),
        "split_counts": {key: len(value) for key, value in groups.items()},
        "items": manifest_items,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out, groups


# =====================================================================
# 画像I/O・類似度計算・特徴抽出エンジン
# =====================================================================

def imread_unicode(image_path: Path):
    import cv2
    import numpy as np

    try:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(image_path: Path, image, jpeg_quality: int = 95) -> bool:
    import cv2

    try:
        extension = image_path.suffix.lower()
        parameters = (
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            if extension in (".jpg", ".jpeg")
            else []
        )
        success, encoded = cv2.imencode(extension, image, parameters)
        if not success:
            return False
        encoded.tofile(str(image_path))
        return True
    except Exception:
        return False


def load_resized_panel_image(
    image_path: Path,
    target_size: tuple[int, int] = (224, 224),
    color_space: str = "bgr",
):
    import cv2

    image = imread_unicode(image_path)
    if image is None:
        return None

    resized = cv2.resize(
        image,
        target_size,
        interpolation=cv2.INTER_LINEAR,
    )

    mode = str(color_space).strip().lower()
    if mode == "rgb":
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    if mode == "gray":
        return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return resized


def resolve_torch_device(device_option: str | None):
    import torch

    opt = str(device_option).strip() if device_option is not None else ""
    if opt and opt.lower() != "auto":
        device = torch.device(opt)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDAが利用できません。device に 'cpu' を指定してください")
    return device


class BaseFeatureExtractor(ABC):
    method_name: str = ""

    def __init__(self, sim_cfg: dict, cfg_dir: Path):
        self.sim_cfg = sim_cfg
        self.cfg_dir = cfg_dir
        self.image_size = int(sim_cfg.get("image_size", 224))
        self.target_size = (self.image_size, self.image_size)
        self.batch_size = int(sim_cfg.get("batch_size", 128))
        self.workers = int(sim_cfg.get("workers", 0))
        self.device_option = sim_cfg.get("device")

    @abstractmethod
    def extract(
        self,
        records: list[dict],
        progress_cb: Callable[[str], None] | None = None,
    ) -> tuple[dict[str, "np.ndarray"], list[str]]:
        pass


FEATURE_EXTRACTOR_REGISTRY: dict[str, type[BaseFeatureExtractor]] = {}


def register_feature_extractor(name: str):
    def decorator(cls: type[BaseFeatureExtractor]):
        cls.method_name = name
        FEATURE_EXTRACTOR_REGISTRY[name] = cls
        return cls

    return decorator


@register_feature_extractor("pixel")
class PixelFeatureExtractor(BaseFeatureExtractor):
    def extract(
        self,
        records: list[dict],
        progress_cb: Callable[[str], None] | None = None,
    ):
        import numpy as np
        import torch

        pixel_cfg = self.sim_cfg.get("pixel", {})
        color_space = str(pixel_cfg.get("color_space", "bgr")).lower()
        device = resolve_torch_device(self.device_option)

        features: dict[str, np.ndarray] = {}
        failed_panel_ids: list[str] = []
        total = len(records)

        for start_index in range(0, total, self.batch_size):
            batch_records = records[start_index : start_index + self.batch_size]
            batch_panel_ids: list[str] = []
            batch_arrays: list[np.ndarray] = []

            for record in batch_records:
                panel_id = str(record["panel_id"])
                image_path = Path(record["panel_path_resolved"])
                image = load_resized_panel_image(
                    image_path,
                    target_size=self.target_size,
                    color_space=color_space,
                )
                if image is None:
                    failed_panel_ids.append(panel_id)
                    continue

                flat = (image.astype(np.float32) / 255.0).reshape(-1)
                batch_panel_ids.append(panel_id)
                batch_arrays.append(flat)

            if batch_arrays:
                stacked = np.stack(batch_arrays, axis=0)
                tensor = torch.from_numpy(stacked).to(
                    device, non_blocking=(device.type == "cuda")
                )
                tensor = torch.nn.functional.normalize(
                    tensor, p=2, dim=1, eps=1e-12
                )
                normalized_np = tensor.detach().cpu().numpy()

                for panel_id, vec in zip(batch_panel_ids, normalized_np):
                    features[panel_id] = vec.astype(np.float32, copy=True)

            if progress_cb:
                done = min(start_index + self.batch_size, total)
                progress_cb(f"類似度計算 [pixel] 特徴抽出 {done}/{total}")

        return features, failed_panel_ids


@register_feature_extractor("yolo")
class YoloClassifyFeatureExtractor(BaseFeatureExtractor):
    def _resolve_model_path(self) -> Path:
        yolo_cfg = self.sim_cfg.get("yolo", {})
        raw_path = yolo_cfg.get("model_path") or self.sim_cfg.get("classify_model")
        if not raw_path:
            raise ValueError("YOLO分類モデル（.pt）のパスを指定してください")
        model_path = Path(raw_path)
        if not model_path.is_absolute():
            model_path = (self.cfg_dir / model_path).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(
                f"YOLO分類モデルが見つかりません。\n指定値: {raw_path}\n探索先: {model_path}"
            )
        return model_path

    def _embed_batch_with_hook_fallback(self, model, batch_images: list):
        import torch

        opt = str(self.device_option).strip() if self.device_option is not None else ""
        embed_options = {
            "source": batch_images,
            "imgsz": self.image_size,
            "verbose": False,
        }
        if opt and opt.lower() != "auto":
            embed_options["device"] = opt

        try:
            return list(model.embed(**embed_options))
        except Exception:
            head = model.model.model[-1]
            if not hasattr(head, "linear"):
                raise

            captured = []

            def hook(_module, inputs, _output):
                captured.append(inputs[0].detach().cpu())

            handle = head.linear.register_forward_hook(hook)
            try:
                predict_options = {
                    "source": batch_images,
                    "imgsz": self.image_size,
                    "verbose": False,
                }
                if opt and opt.lower() != "auto":
                    predict_options["device"] = opt
                model.predict(**predict_options)
            finally:
                handle.remove()

            if not captured:
                raise RuntimeError("分類器直前層のフックから特徴を取得できませんでした")

            merged = torch.cat(captured, dim=0)
            return [merged[i] for i in range(merged.shape[0])]

    def extract(
        self,
        records: list[dict],
        progress_cb: Callable[[str], None] | None = None,
    ):
        import numpy as np
        import torch
        from ultralytics import YOLO

        model_path = self._resolve_model_path()
        model = YOLO(str(model_path))

        if getattr(model, "task", None) != "classify":
            raise ValueError(
                f"指定されたYOLOモデルは画像分類モデルではありません (task={getattr(model, 'task', None)})"
            )

        features: dict[str, np.ndarray] = {}
        failed_panel_ids: list[str] = []
        total = len(records)

        for start_index in range(0, total, self.batch_size):
            batch_records = records[start_index : start_index + self.batch_size]
            batch_images = []
            valid_records = []

            for record in batch_records:
                panel_id = str(record["panel_id"])
                image_path = Path(record["panel_path_resolved"])
                image = load_resized_panel_image(
                    image_path,
                    target_size=self.target_size,
                    color_space="bgr",
                )
                if image is None:
                    failed_panel_ids.append(panel_id)
                    continue

                batch_images.append(image)
                valid_records.append(record)

            if batch_images:
                embeddings = self._embed_batch_with_hook_fallback(model, batch_images)
                if len(embeddings) != len(valid_records):
                    raise RuntimeError(
                        f"YOLO特徴数と入力画像数が一致しません ({len(embeddings)} != {len(valid_records)})"
                    )

                for record, embedding in zip(valid_records, embeddings):
                    panel_id = str(record["panel_id"])
                    if isinstance(embedding, torch.Tensor):
                        feature = embedding.detach().float().cpu().numpy()
                    else:
                        feature = np.asarray(embedding, dtype=np.float32)

                    feature = feature.reshape(-1)
                    norm = float(np.linalg.norm(feature))
                    if norm <= 1e-12:
                        failed_panel_ids.append(panel_id)
                        continue

                    features[panel_id] = (feature / norm).astype(np.float32)

            if progress_cb:
                done = min(start_index + self.batch_size, total)
                progress_cb(f"類似度計算 [yolo] 特徴抽出 {done}/{total}")

        return features, failed_panel_ids


@register_feature_extractor("resnet18")
class ResNet18FeatureExtractor(BaseFeatureExtractor):
    def extract(
        self,
        records: list[dict],
        progress_cb: Callable[[str], None] | None = None,
    ):
        import numpy as np
        import torch
        from torchvision import transforms
        from torchvision.models import ResNet18_Weights, resnet18

        resnet_cfg = self.sim_cfg.get("resnet18", {})
        pretrained = bool(resnet_cfg.get("pretrained", True))
        device = resolve_torch_device(self.device_option)

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        model = model.to(device)
        model.eval()

        to_tensor_norm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        features: dict[str, np.ndarray] = {}
        failed_panel_ids: list[str] = []
        total = len(records)

        with torch.inference_mode():
            for start_index in range(0, total, self.batch_size):
                batch_records = records[start_index : start_index + self.batch_size]
                batch_tensors = []
                batch_ids = []

                for record in batch_records:
                    panel_id = str(record["panel_id"])
                    image_path = Path(record["panel_path_resolved"])
                    image_rgb = load_resized_panel_image(
                        image_path,
                        target_size=self.target_size,
                        color_space="rgb",
                    )
                    if image_rgb is None:
                        failed_panel_ids.append(panel_id)
                        continue

                    pil_img = Image.fromarray(image_rgb)
                    batch_tensors.append(to_tensor_norm(pil_img))
                    batch_ids.append(panel_id)

                if batch_tensors:
                    batch_input = torch.stack(batch_tensors, dim=0).to(
                        device, non_blocking=(device.type == "cuda")
                    )
                    batch_feat = model(batch_input)
                    batch_feat = torch.nn.functional.normalize(
                        batch_feat, p=2, dim=1, eps=1e-12
                    )
                    batch_feat_np = batch_feat.cpu().numpy()

                    for panel_id, vec in zip(batch_ids, batch_feat_np):
                        features[panel_id] = vec.astype(np.float32)

                if progress_cb:
                    done = min(start_index + self.batch_size, total)
                    progress_cb(f"類似度計算 [resnet18] 特徴抽出 {done}/{total}")

        return features, failed_panel_ids


def create_feature_extractor(sim_cfg: dict, cfg_dir: Path) -> BaseFeatureExtractor:
    method = str(sim_cfg.get("method", "yolo")).strip().lower()
    if method not in FEATURE_EXTRACTOR_REGISTRY:
        available = ", ".join(sorted(FEATURE_EXTRACTOR_REGISTRY.keys()))
        raise ValueError(
            f"未対応の類似度計算方式です: {method!r}（選択可能: {available}）"
        )
    return FEATURE_EXTRACTOR_REGISTRY[method](sim_cfg, cfg_dir)


def sanitize_folder_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip())
    return cleaned.strip(". ") or "default"


def build_condition_folder_name(sim_cfg: dict) -> str:
    custom_name = str(sim_cfg.get("condition_name") or "").strip()
    if custom_name:
        return sanitize_folder_name(custom_name)

    method = str(sim_cfg.get("method", "yolo")).strip().lower()
    image_size = int(sim_cfg.get("image_size", 224))
    tol = float(sim_cfg.get("row_y_tolerance_ratio", 0.75))

    if method == "yolo":
        raw_model = (
            sim_cfg.get("yolo", {}).get("model_path")
            or sim_cfg.get("classify_model")
            or "model"
        )
        model_stem = sanitize_folder_name(Path(str(raw_model)).stem)
        return f"yolo__{model_stem}__sz{image_size}__tol{tol:g}"
    if method == "pixel":
        cs = str(sim_cfg.get("pixel", {}).get("color_space", "bgr")).lower()
        return f"pixel__{cs}__sz{image_size}__tol{tol:g}"
    if method == "resnet18":
        pt = (
            "pretrained"
            if sim_cfg.get("resnet18", {}).get("pretrained", True)
            else "scratch"
        )
        return f"resnet18__{pt}__sz{image_size}__tol{tol:g}"
    return f"{sanitize_folder_name(method)}__sz{image_size}__tol{tol:g}"


def build_similarity_condition_dir(base_out_dir: Path, sim_cfg: dict) -> Path:
    return (base_out_dir / build_condition_folder_name(sim_cfg)).resolve()


def resolve_panel_image_path(
    value: str,
    csv_path: Path,
    dataset_root: Path | None,
) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path

    candidates = []
    if dataset_root is not None:
        candidates.append(dataset_root / path)
        candidates.append(dataset_root.parent / path)
    candidates.extend(
        [
            csv_path.parent / path,
            csv_path.parent.parent / path,
            Path.cwd() / path,
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0]


def resolve_source_image_path(
    value: str,
    csv_path: Path,
    dataset_root: Path | None,
) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path

    candidates = []
    if dataset_root is not None:
        candidates.append(dataset_root / path)
        candidates.append(dataset_root.parent / path)
    candidates.extend(
        [
            csv_path.parent / path,
            csv_path.parent / "resource_image" / path,
            csv_path.parent.parent / path,
            csv_path.parent.parent.parent / path,
            Path.cwd() / path,
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0]


def assign_rows_in_source(source_group, tolerance_ratio: float):
    import numpy as np

    group = source_group.copy()
    heights = group["height"].to_numpy(dtype=np.float64)
    valid_heights = heights[np.isfinite(heights) & (heights > 0)]
    representative_height = (
        float(np.median(valid_heights)) if valid_heights.size > 0 else 1.0
    )
    y_tolerance = max(1.0, representative_height * tolerance_ratio)

    cy_vals = group["center_y"].to_numpy(dtype=np.float64)
    sorted_pos = np.argsort(cy_vals, kind="mergesort")

    row_members: list[list[int]] = []
    row_medians: list[float] = []

    for pos in sorted_pos:
        cy = float(cy_vals[pos])
        if not row_members:
            row_members.append([int(pos)])
            row_medians.append(cy)
            continue

        medians_arr = np.asarray(row_medians, dtype=np.float64)
        distances = np.abs(medians_arr - cy)
        nearest = int(np.argmin(distances))
        if float(distances[nearest]) <= y_tolerance:
            members = row_members[nearest]
            members.append(int(pos))
            row_medians[nearest] = float(np.median(cy_vals[members]))
        else:
            row_members.append([int(pos)])
            row_medians.append(cy)

    order = sorted(range(len(row_members)), key=lambda i: row_medians[i])
    n = len(group)
    row_ids = np.full(n, -1, dtype=np.int64)
    row_center_y = np.full(n, np.nan, dtype=np.float64)

    for new_row_id, old_idx in enumerate(order):
        members = row_members[old_idx]
        row_ids[members] = new_row_id
        row_center_y[members] = row_medians[old_idx]

    group["row_id"] = row_ids
    group["row_center_y"] = row_center_y
    group["row_y_tolerance"] = y_tolerance
    return group


def assign_all_rows(frame, tolerance_ratio: float):
    groups = [
        assign_rows_in_source(group, tolerance_ratio)
        for _, group in frame.groupby("source_image", sort=False)
    ]
    if not groups:
        return frame.copy()
    return pd.concat(groups).sort_index()


def add_horizontal_neighbors(frame):
    import numpy as np

    result = frame.copy()
    n = len(result)
    panel_ids = result["panel_id"].to_numpy()
    panel_imgs = result["panel_image"].to_numpy()

    slot_ids = {slot: np.full(n, None, dtype=object) for slot in NEIGHBOR_SLOTS}
    slot_imgs = {slot: np.full(n, None, dtype=object) for slot in NEIGHBOR_SLOTS}
    pos_map = pd.Series(np.arange(n), index=result.index)

    for _, row_group in result.groupby(["source_image", "row_id"], sort=False):
        ordered_idx = row_group.sort_values("center_x").index.to_numpy()
        ordered_pos = pos_map.loc[ordered_idx].to_numpy()
        m = len(ordered_pos)
        if m > 2:
            slot_ids["left2"][ordered_pos[2:]] = panel_ids[ordered_pos[:-2]]
            slot_imgs["left2"][ordered_pos[2:]] = panel_imgs[ordered_pos[:-2]]
            slot_ids["right2"][ordered_pos[:-2]] = panel_ids[ordered_pos[2:]]
            slot_imgs["right2"][ordered_pos[:-2]] = panel_imgs[ordered_pos[2:]]
        if m > 1:
            slot_ids["left1"][ordered_pos[1:]] = panel_ids[ordered_pos[:-1]]
            slot_imgs["left1"][ordered_pos[1:]] = panel_imgs[ordered_pos[:-1]]
            slot_ids["right1"][ordered_pos[:-1]] = panel_ids[ordered_pos[1:]]
            slot_imgs["right1"][ordered_pos[:-1]] = panel_imgs[ordered_pos[1:]]

    for slot in NEIGHBOR_SLOTS:
        result[f"{slot}_panel_id"] = slot_ids[slot]
        result[f"{slot}_panel_image"] = slot_imgs[slot]

    return result


def add_similarities(frame, features: dict):
    import numpy as np

    result = frame.copy()
    n = len(result)

    if not features:
        for slot in NEIGHBOR_SLOTS:
            result[f"{slot}_similarity"] = np.nan
    else:
        unique_pids = list(features.keys())
        feat_mat = np.stack([features[pid] for pid in unique_pids], axis=0).astype(
            np.float32
        )
        pid_to_row = {pid: i for i, pid in enumerate(unique_pids)}
        cur_rows = np.array(
            [pid_to_row.get(str(p), -1) for p in result["panel_id"]], dtype=np.int64
        )
        cur_valid = cur_rows >= 0

        for slot in NEIGHBOR_SLOTS:
            nb_vals = result[f"{slot}_panel_id"].to_numpy()
            nb_rows = np.array(
                [pid_to_row.get(str(p), -1) if pd.notna(p) else -1 for p in nb_vals],
                dtype=np.int64,
            )
            both_valid = cur_valid & (nb_rows >= 0)
            sims = np.full(n, np.nan, dtype=np.float64)
            if np.any(both_valid):
                dots = np.einsum(
                    "ij,ij->i",
                    feat_mat[cur_rows[both_valid]],
                    feat_mat[nb_rows[both_valid]],
                )
                sims[both_valid] = np.clip(dots, -1.0, 1.0)
            result[f"{slot}_similarity"] = sims

    similarity_columns = [f"{slot}_similarity" for slot in NEIGHBOR_SLOTS]
    result[similarity_columns] = result[similarity_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    result["valid_neighbor_count"] = result[similarity_columns].notna().sum(axis=1)
    result["max_neighbor_similarity"] = result[similarity_columns].max(
        axis=1, skipna=True
    )
    result["mean_neighbor_similarity"] = result[similarity_columns].mean(
        axis=1, skipna=True
    )
    result["min_neighbor_similarity"] = result[similarity_columns].min(
        axis=1, skipna=True
    )

    result["max_similarity_slot"] = None
    valid_mask = result["valid_neighbor_count"] > 0
    result.loc[valid_mask, "max_similarity_slot"] = (
        result.loc[valid_mask, similarity_columns]
        .idxmax(axis=1)
        .str.replace("_similarity", "", regex=False)
    )

    def get_max_panel_id(row):
        slot = row["max_similarity_slot"]
        if not isinstance(slot, str):
            return None
        return row.get(f"{slot}_panel_id")

    result["max_similarity_panel_id"] = result.apply(get_max_panel_id, axis=1)
    return result


def visualize_panel_rows_gui(
    frame,
    csv_path: Path,
    output_dir: Path,
    dataset_root: Path | None,
    jpeg_quality: int = 95,
    progress_cb: Callable[[str], None] | None = None,
):
    import cv2
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    source_groups = frame.groupby("source_image", sort=False)
    total = int(frame["source_image"].nunique())

    for source_index, (source_image, source_group) in enumerate(source_groups, start=1):
        source_path = resolve_source_image_path(source_image, csv_path, dataset_root)
        image = imread_unicode(source_path)
        if image is None:
            continue

        row_ids = sorted(
            source_group["row_id"].dropna().astype(int).unique().tolist()
        )
        row_count = len(row_ids)
        row_color_map = {}
        for idx, row_id in enumerate(row_ids):
            hue = int(179 * idx / max(row_count, 1))
            bgr = cv2.cvtColor(
                np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR
            )[0, 0]
            row_color_map[row_id] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

        img_h, img_w = image.shape[:2]
        for row_id, row_group in source_group.groupby("row_id", sort=True):
            color = row_color_map[int(row_id)]
            ordered_group = row_group.sort_values("center_x")
            prev_pt = None
            for _, panel_row in ordered_group.iterrows():
                cx = int(round(float(panel_row["center_x"])))
                cy = int(round(float(panel_row["center_y"])))
                pw = panel_row.get("width")
                ph = panel_row.get("height")
                if pw is not None and ph is not None and not pd.isna(pw) and not pd.isna(ph):
                    hw = max(1, int(round(float(pw) / 2)))
                    hh = max(1, int(round(float(ph) / 2)))
                    cv2.rectangle(
                        image,
                        (max(0, cx - hw), max(0, cy - hh)),
                        (min(img_w - 1, cx + hw), min(img_h - 1, cy + hh)),
                        color,
                        2,
                        cv2.LINE_AA,
                    )
                cv2.circle(image, (cx, cy), 3, color, -1, cv2.LINE_AA)
                cur_pt = (cx, cy)
                if prev_pt is not None:
                    cv2.line(image, prev_pt, cur_pt, color, 1, cv2.LINE_AA)
                prev_pt = cur_pt

        save_path = output_dir / f"{source_path.stem}_{source_index:04d}_rows.jpg"
        imwrite_unicode(save_path, image, jpeg_quality=jpeg_quality)
        if progress_cb:
            progress_cb(f"行グループ可視化 {source_index}/{total}")


def visualize_horizontal_neighbors_gui(
    frame,
    csv_path: Path,
    output_dir: Path,
    dataset_root: Path | None,
    jpeg_quality: int = 95,
    progress_cb: Callable[[str], None] | None = None,
):
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    panel_rows = {str(row["panel_id"]): row for _, row in frame.iterrows()}
    color_map = {
        "T": (0, 0, 255),
        "L1": (255, 128, 0),
        "L2": (255, 255, 0),
        "R1": (0, 255, 0),
        "R2": (0, 255, 255),
    }

    source_groups = frame.groupby("source_image", sort=False)
    total = int(frame["source_image"].nunique())

    for source_index, (source_image, source_group) in enumerate(source_groups, start=1):
        source_path = resolve_source_image_path(source_image, csv_path, dataset_root)
        original_image = imread_unicode(source_path)
        if original_image is None:
            continue

        source_output_dir = output_dir / f"{source_path.stem}_{source_index:04d}"
        source_output_dir.mkdir(parents=True, exist_ok=True)
        img_h, img_w = original_image.shape[:2]

        for _, target_row in source_group.iterrows():
            vis = original_image.copy()
            target_id = str(target_row["panel_id"])
            targets = [
                ("T", target_id),
                ("L2", target_row["left2_panel_id"]),
                ("L1", target_row["left1_panel_id"]),
                ("R1", target_row["right1_panel_id"]),
                ("R2", target_row["right2_panel_id"]),
            ]

            for label, pid in targets:
                if pd.isna(pid):
                    continue
                prow = panel_rows.get(str(pid))
                if prow is None:
                    continue
                cx = int(round(float(prow["center_x"])))
                cy = int(round(float(prow["center_y"])))
                pw = prow.get("width")
                ph = prow.get("height")
                color = color_map[label]
                if pw is not None and ph is not None and not pd.isna(pw) and not pd.isna(ph):
                    hw = int(round(float(pw) / 2))
                    hh = int(round(float(ph) / 2))
                    cv2.rectangle(
                        vis,
                        (max(0, cx - hw), max(0, cy - hh)),
                        (min(img_w - 1, cx + hw), min(img_h - 1, cy + hh)),
                        color,
                        2,
                    )
                cv2.circle(vis, (cx, cy), 4, color, -1, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    label,
                    (max(0, cx - 10), max(15, cy - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            save_path = source_output_dir / f"{target_id}_neighbors.jpg"
            imwrite_unicode(save_path, vis, jpeg_quality=jpeg_quality)

        if progress_cb:
            progress_cb(f"左右近傍可視化 {source_index}/{total}")


# =====================================================================
# CSV自動分類ラベリング＆類似度計算パイプライン
# =====================================================================

def parse_class_mapping_text(text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in re.split(r"[,;\n]+", str(text or "")):
        item = item.strip()
        if not item or ":" not in item:
            continue
        src, dst = item.split(":", 1)
        src_k = src.strip().lower()
        dst_v = dst.strip()
        if src_k and dst_v:
            mapping[src_k] = dst_v
    return mapping


def format_class_mapping_text(mapping: dict) -> str:
    if not isinstance(mapping, dict):
        return ""
    return ", ".join(
        f"{k}:{v}" for k, v in mapping.items() if str(k).strip() and str(v).strip()
    )


def parse_review_classes_text(text: str) -> list[str]:
    result: list[str] = []
    for item in re.split(r"[,;\s\n]+", str(text or "")):
        val = item.strip()
        if val and val not in result:
            result.append(val)
    return result


def ensure_label_columns(df: pd.DataFrame, default_imgsz: int = 224) -> pd.DataFrame:
    import numpy as np

    n = len(df)
    object_cols = [
        "model_class_name",
        "predicted_label",
        "review_reason",
        "inference_resize_mode",
        "manual_label",
        "final_label",
        "label_source",
        "reviewed_at",
    ]
    for col in object_cols:
        if col not in df.columns:
            df[col] = pd.Series([""] * n, index=df.index, dtype="object")
        else:
            vals = df[col].where(df[col].notna(), "").astype(str).tolist()
            vals = ["" if v.lower() == "nan" else v for v in vals]
            df.drop(columns=[col], inplace=True)
            df[col] = pd.Series(vals, index=df.index, dtype="object")

    if "model_class_id" not in df.columns:
        df["model_class_id"] = pd.Series([np.nan] * n, index=df.index, dtype="float64")
    if "predicted_confidence" not in df.columns:
        df["predicted_confidence"] = pd.Series(
            [np.nan] * n, index=df.index, dtype="float64"
        )
    if "needs_review" not in df.columns:
        df["needs_review"] = pd.Series([False] * n, index=df.index, dtype="bool")
    if "inference_image_size" not in df.columns:
        df["inference_image_size"] = pd.Series(
            [int(default_imgsz)] * n, index=df.index, dtype="int64"
        )
    return df


def save_dataset_csv_outputs(
    result_df: pd.DataFrame,
    input_csv: Path,
    condition_dir: Path,
    csv_name: str,
    overwrite_input_csv: bool,
    backup_input_csv: bool,
    also_save_to_condition_dir: bool,
) -> list[Path]:
    saved_paths: list[Path] = []
    condition_dir.mkdir(parents=True, exist_ok=True)
    condition_csv = condition_dir / csv_name

    if overwrite_input_csv:
        if backup_input_csv and input_csv.is_file():
            backup_path = input_csv.with_suffix(input_csv.suffix + ".bak")
            shutil.copy2(input_csv, backup_path)
        atomic_save_csv(result_df, input_csv)
        saved_paths.append(input_csv)

    if (not overwrite_input_csv) or also_save_to_condition_dir:
        atomic_save_csv(result_df, condition_csv)
        if condition_csv not in saved_paths:
            saved_paths.append(condition_csv)

    return saved_paths


def apply_classification_to_dataframe(
    frame: pd.DataFrame,
    csv_path: Path,
    cls_cfg: dict,
    cfg_dir: Path,
    dataset_root: Path | None,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict]:
    import numpy as np
    from ultralytics import YOLO

    if "panel_image" not in frame.columns:
        raise ValueError("CSVに 'panel_image' 列がありません。")

    raw_model_path = str(cls_cfg.get("model_path") or "").strip()
    if not raw_model_path:
        raise ValueError("画像分類モデル（.pt）のパスを指定してください。")

    model_path = Path(raw_model_path)
    if not model_path.is_absolute():
        model_path = (cfg_dir / model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"画像分類モデルが見つかりません。\n指定値: {raw_model_path}\n探索先: {model_path}"
        )

    model = YOLO(str(model_path))
    if getattr(model, "task", None) != "classify":
        raise ValueError(
            f"指定されたYOLOモデルは画像分類モデルではありません (task={getattr(model, 'task', None)})"
        )

    imgsz = int(cls_cfg.get("image_size", 224))
    target_size = (imgsz, imgsz)
    batch_size = max(1, int(cls_cfg.get("batch_size", 64)))
    min_conf = float(cls_cfg.get("min_confidence", 0.80))
    preserve_manual = bool(cls_cfg.get("preserve_manual", True))
    device_opt = cls_cfg.get("device")

    mapping = dict(DEFAULT_CLASS_MAPPING)
    for k, v in cls_cfg.get("class_mapping", {}).items():
        if str(k).strip() and str(v).strip():
            mapping[str(k).strip().lower()] = str(v).strip()

    always_review_set = {
        normalize_label_name(c, mapping).lower()
        for c in cls_cfg.get("review_classes", [])
        if str(c).strip()
    }

    raw_names = getattr(model, "names", {})
    if isinstance(raw_names, dict):
        sorted_class_indices = sorted(int(k) for k in raw_names.keys())
        index_to_raw = {int(k): str(raw_names[k]).strip() for k in sorted_class_indices}
    else:
        sorted_class_indices = list(range(len(raw_names)))
        index_to_raw = {i: str(name).strip() for i, name in enumerate(raw_names)}

    index_to_mapped = {
        idx: normalize_label_name(raw_n, mapping) for idx, raw_n in index_to_raw.items()
    }
    ordered_mapped_classes = []
    for idx in sorted_class_indices:
        lbl = index_to_mapped[idx]
        if lbl not in ordered_mapped_classes:
            ordered_mapped_classes.append(lbl)

    df = ensure_label_columns(frame.copy(), default_imgsz=imgsz)
    n = len(df)

    # 古い別の確率列（prob_hotspot 等）があれば整理し、統一された4クラスの prob_ 列を作成
    old_prob_cols = [c for c in df.columns if c.startswith("prob_")]
    if old_prob_cols:
        df.drop(columns=old_prob_cols, inplace=True)

    prob_col_names = [f"prob_{lbl}" for lbl in ordered_mapped_classes]
    for pcol in prob_col_names:
        df[pcol] = pd.Series([np.nan] * n, index=df.index, dtype="float64")

    resolved_paths = [
        resolve_panel_image_path(val, csv_path, dataset_root)
        for val in df["panel_image"].tolist()
    ]

    model_class_ids = np.full(n, np.nan, dtype=np.float64)
    model_class_names = [""] * n
    predicted_labels = [""] * n
    predicted_confs = np.full(n, np.nan, dtype=np.float64)
    prob_matrix = np.full((n, len(ordered_mapped_classes)), np.nan, dtype=np.float64)
    mapped_to_col_pos = {lbl: pos for pos, lbl in enumerate(ordered_mapped_classes)}

    failed_count = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_imgs = []
        batch_indices = []

        for row_idx in range(start, end):
            img_path = resolved_paths[row_idx]
            resized = load_resized_panel_image(
                img_path, target_size=target_size, color_space="bgr"
            )
            if resized is None:
                failed_count += 1
                continue
            batch_imgs.append(resized)
            batch_indices.append(row_idx)

        if batch_imgs:
            predict_kwargs = {
                "source": batch_imgs,
                "imgsz": imgsz,
                "verbose": False,
            }
            if device_opt and str(device_opt).strip().lower() != "auto":
                predict_kwargs["device"] = str(device_opt).strip()

            results = model.predict(**predict_kwargs)
            for row_idx, res in zip(batch_indices, results):
                if res.probs is None:
                    failed_count += 1
                    continue

                top1_idx = int(res.probs.top1)
                top1_conf = float(res.probs.top1conf)
                raw_top1_name = index_to_raw.get(top1_idx, str(res.names[top1_idx]).strip())
                mapped_top1 = index_to_mapped.get(
                    top1_idx, normalize_label_name(raw_top1_name, mapping)
                )

                model_class_ids[row_idx] = top1_idx
                model_class_names[row_idx] = raw_top1_name
                predicted_labels[row_idx] = mapped_top1
                predicted_confs[row_idx] = round(top1_conf, 9)

                probs_vec = res.probs.data.detach().cpu().numpy().reshape(-1)
                for cls_idx in sorted_class_indices:
                    if cls_idx < len(probs_vec):
                        mapped_lbl = index_to_mapped[cls_idx]
                        col_pos = mapped_to_col_pos[mapped_lbl]
                        val = float(probs_vec[cls_idx])
                        if np.isnan(prob_matrix[row_idx, col_pos]):
                            prob_matrix[row_idx, col_pos] = round(val, 9)
                        else:
                            prob_matrix[row_idx, col_pos] = round(
                                prob_matrix[row_idx, col_pos] + val, 9
                            )

        if progress_cb:
            progress_cb(f"画像分類モデルによる自動ラベリング推論 {end}/{n}")

    df["model_class_id"] = pd.Series(model_class_ids, index=df.index).round().astype("Int64")
    df["model_class_name"] = pd.Series(model_class_names, index=df.index, dtype="object")
    df["predicted_label"] = pd.Series(predicted_labels, index=df.index, dtype="object")
    df["predicted_confidence"] = predicted_confs

    for col_pos, pcol in enumerate(prob_col_names):
        df[pcol] = prob_matrix[:, col_pos]

    df["inference_resize_mode"] = "stretch"
    df["inference_image_size"] = int(imgsz)

    needs_review_arr = np.zeros(n, dtype=bool)
    review_reason_arr = [""] * n
    new_manual_arr = [""] * n
    new_final_arr = [""] * n
    new_source_arr = [""] * n
    new_reviewed_at_arr = [""] * n

    confirmed_count = 0
    needs_review_count = 0
    preserved_manual_count = 0

    for i in range(n):
        pred_lbl = predicted_labels[i]
        pred_conf = predicted_confs[i]

        has_pred = bool(pred_lbl) and np.isfinite(pred_conf)
        is_low_conf = has_pred and (float(pred_conf) < min_conf)
        is_target_cls = has_pred and (pred_lbl.lower() in always_review_set)

        if not has_pred:
            needs_review_arr[i] = True
            review_reason_arr[i] = "inference_failed"
            needs_review_count += 1
        elif is_target_cls and is_low_conf:
            needs_review_arr[i] = True
            review_reason_arr[i] = f"{pred_lbl}_and_low_confidence"
            needs_review_count += 1
        elif is_target_cls:
            needs_review_arr[i] = True
            review_reason_arr[i] = f"{pred_lbl}_prediction"
            needs_review_count += 1
        elif is_low_conf:
            needs_review_arr[i] = True
            review_reason_arr[i] = "low_confidence"
            needs_review_count += 1
        else:
            needs_review_arr[i] = False
            review_reason_arr[i] = ""

        existing_manual = normalize_label_name(df.iloc[i]["manual_label"], mapping)
        existing_source = safe_text(df.iloc[i]["label_source"])
        existing_reviewed_at = safe_text(df.iloc[i]["reviewed_at"])

        if preserve_manual and (existing_source == "manual" or existing_manual):
            chosen_manual = existing_manual or normalize_label_name(
                df.iloc[i]["final_label"], mapping
            )
            if chosen_manual:
                new_manual_arr[i] = chosen_manual
                new_final_arr[i] = chosen_manual
                new_source_arr[i] = "manual"
                new_reviewed_at_arr[i] = existing_reviewed_at
                preserved_manual_count += 1
                confirmed_count += 1
                continue

        if has_pred and not needs_review_arr[i]:
            new_manual_arr[i] = ""
            new_final_arr[i] = pred_lbl
            new_source_arr[i] = "model_high_confidence"
            new_reviewed_at_arr[i] = ""
            confirmed_count += 1
        else:
            new_manual_arr[i] = ""
            new_final_arr[i] = ""
            new_source_arr[i] = ""
            new_reviewed_at_arr[i] = ""

    df["needs_review"] = needs_review_arr
    df["review_reason"] = pd.Series(review_reason_arr, index=df.index, dtype="object")
    df["manual_label"] = pd.Series(new_manual_arr, index=df.index, dtype="object")
    df["final_label"] = pd.Series(new_final_arr, index=df.index, dtype="object")
    df["label_source"] = pd.Series(new_source_arr, index=df.index, dtype="object")
    df["reviewed_at"] = pd.Series(new_reviewed_at_arr, index=df.index, dtype="object")

    summary = {
        "total": n,
        "confirmed": confirmed_count,
        "needs_review": needs_review_count,
        "preserved_manual": preserved_manual_count,
        "failed_images": failed_count,
        "classes": ordered_mapped_classes,
    }
    return df, summary


def run_dataset_pipeline(
    input_csv: Path,
    condition_dir: Path,
    run_classify: bool,
    run_similarity: bool,
    cls_cfg: dict,
    sim_cfg: dict,
    cfg_dir: Path,
    dataset_root: Path | None,
    overwrite_input_csv: bool = True,
    backup_input_csv: bool = True,
    also_save_to_condition_dir: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    if not input_csv.is_file():
        raise FileNotFoundError(f"入力CSVが見つかりません: {input_csv}")

    frame = pd.read_csv(input_csv, low_memory=False)
    if frame.empty:
        raise ValueError("CSVにパネル情報がありません")

    cls_summary = None
    sim_summary = None

    if run_similarity:
        missing_cols = SIMILARITY_REQUIRED_COLUMNS - set(frame.columns)
        if missing_cols:
            raise ValueError(f"類似度計算に必要な列がCSVにありません: {sorted(missing_cols)}")

        for column in ("center_x", "center_y", "height"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.loc[~frame[["center_x", "center_y"]].isna().any(axis=1)].copy()

        frame["panel_path_resolved"] = frame["panel_image"].map(
            lambda val: str(resolve_panel_image_path(val, input_csv, dataset_root))
        )

        tol_ratio = float(sim_cfg.get("row_y_tolerance_ratio", 0.75))
        if tol_ratio <= 0:
            raise ValueError("row_y_tolerance_ratio は0より大きくしてください")

        if progress_cb:
            progress_cb("パネル行と左右近傍を判定中...")
        frame = assign_all_rows(frame, tol_ratio)
        frame = add_horizontal_neighbors(frame)

        condition_dir.mkdir(parents=True, exist_ok=True)
        vis_cfg = sim_cfg.get("visualize", {})
        jpeg_quality = int(vis_cfg.get("jpeg_quality", 95))

        if bool(vis_cfg.get("rows", False)):
            visualize_panel_rows_gui(
                frame=frame,
                csv_path=input_csv,
                output_dir=condition_dir / "visualize_rows",
                dataset_root=dataset_root,
                jpeg_quality=jpeg_quality,
                progress_cb=progress_cb,
            )

        if bool(vis_cfg.get("neighbors", False)):
            visualize_horizontal_neighbors_gui(
                frame=frame,
                csv_path=input_csv,
                output_dir=condition_dir / "visualize_neighbors",
                dataset_root=dataset_root,
                jpeg_quality=jpeg_quality,
                progress_cb=progress_cb,
            )

        if bool(vis_cfg.get("only", False)):
            frame = frame.drop(columns=["panel_path_resolved"], errors="ignore")
            sim_summary = {
                "method": str(sim_cfg.get("method", "yolo")),
                "total": int(len(frame)),
                "valid": 0,
                "failed_images": 0,
                "feature_dim": 0,
                "visualize_only": True,
            }
        else:
            extractor = create_feature_extractor(sim_cfg, cfg_dir)
            records = (
                frame[["panel_id", "panel_path_resolved"]]
                .drop_duplicates("panel_id")
                .to_dict("records")
            )
            features, failed_ids = extractor.extract(records, progress_cb=progress_cb)

            if progress_cb:
                progress_cb("左右近傍とのコサイン類似度を計算中...")

            frame = add_similarities(frame, features)
            feature_dim = len(next(iter(features.values()))) if features else 0
            frame["similarity_method"] = extractor.method_name
            frame["feature_dimension"] = feature_dim
            frame = frame.drop(columns=["panel_path_resolved"], errors="ignore")

            sim_summary = {
                "method": extractor.method_name,
                "total": int(len(frame)),
                "valid": int(frame["max_neighbor_similarity"].notna().sum()),
                "failed_images": int(len(failed_ids)),
                "feature_dim": feature_dim,
                "visualize_only": False,
            }

    if run_classify:
        frame, cls_summary = apply_classification_to_dataframe(
            frame=frame,
            csv_path=input_csv,
            cls_cfg=cls_cfg,
            cfg_dir=cfg_dir,
            dataset_root=dataset_root,
            progress_cb=progress_cb,
        )

    csv_name = str(sim_cfg.get("csv_name", "panels_dataset.csv"))
    saved_paths = save_dataset_csv_outputs(
        result_df=frame,
        input_csv=input_csv,
        condition_dir=condition_dir,
        csv_name=csv_name,
        overwrite_input_csv=overwrite_input_csv,
        backup_input_csv=backup_input_csv,
        also_save_to_condition_dir=also_save_to_condition_dir,
    )

    meta = {
        "input_csv": str(input_csv),
        "saved_csv_paths": [str(p) for p in saved_paths],
        "overwrite_input_csv": overwrite_input_csv,
        "run_classify": run_classify,
        "run_similarity": run_similarity,
        "classify_summary": cls_summary,
        "similarity_summary": sim_summary,
        "classify_settings": cls_cfg if run_classify else None,
        "similarity_settings": sim_cfg if run_similarity else None,
    }
    (condition_dir / "dataset_condition.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "condition_dir": condition_dir,
        "saved_paths": saved_paths,
        "cls_summary": cls_summary,
        "sim_summary": sim_summary,
    }


# =====================================================================
# アプリ内設定ダイアログ（タブ1：物体検知・切り抜き設定）
# =====================================================================

class DetectCropSettingsDialog(tk.Toplevel):
    def __init__(
        self,
        parent,
        cfg: dict,
        cfg_dir: Path,
        source_folder: Path | None,
        on_save: Callable[[], None],
    ):
        super().__init__(parent)
        self.title("検出・切り抜き設定")
        self.geometry("640x560")
        self.transient(parent)
        self.grab_set()

        self.cfg = cfg
        self.cfg_dir = cfg_dir
        self.source_folder = source_folder
        self.on_save = on_save

        model_cfg = self.cfg.setdefault("model", {})
        crop_cfg = self.cfg.setdefault("crop_export", {})

        self.model_path_var = tk.StringVar(value=str(model_cfg.get("path", "")))
        self.conf_var = tk.StringVar(value=str(model_cfg.get("confidence", 0.25)))
        self.iou_var = tk.StringVar(value=str(model_cfg.get("iou", 0.7)))
        self.imgsz_var = tk.StringVar(value=str(model_cfg.get("imgsz", 640)))
        self.merge_var = tk.StringVar(value=str(model_cfg.get("merge_mode", "replace")))
        self.rem_dup_var = tk.BooleanVar(
            value=bool(model_cfg.get("remove_duplicates", True))
        )

        default_out = str(crop_cfg.get("output_dir") or "..")
        if self.source_folder and self.source_folder.name == "resource_image" and default_out == "panel_crops":
            default_out = ".."

        self.crop_out_var = tk.StringVar(value=default_out)
        self.crop_csv_var = tk.StringVar(
            value=str(crop_cfg.get("csv_name", "panels.csv"))
        )
        self.crop_origin_var = tk.StringVar(
            value=str(crop_cfg.get("dataset_origin", "vertical_detect"))
        )
        self.crop_source_var = tk.StringVar(
            value=str(crop_cfg.get("source_mode", "auto"))
        )
        self.min_w_var = tk.StringVar(value=str(crop_cfg.get("min_panel_width", 0)))
        self.min_h_var = tk.StringVar(value=str(crop_cfg.get("min_panel_height", 0)))
        self.min_ar_var = tk.StringVar(value=str(crop_cfg.get("min_aspect_ratio", 1.25)))
        self.max_ar_var = tk.StringVar(value=str(crop_cfg.get("max_aspect_ratio", 2.2)))
        self.crop_preview_var = tk.StringVar(value="")

        self._build_ui()
        self._update_crop_preview()

    def _build_ui(self):
        container = ttk.Frame(self, padding=12)
        container.pack(fill="both", expand=True)

        lf_model = ttk.LabelFrame(container, text="YOLO検出モデル設定 (model)", padding=10)
        lf_model.pack(fill="x", pady=(0, 10))
        lf_model.columnconfigure(1, weight=1)

        ttk.Label(lf_model, text="モデルパス (.pt):").grid(
            row=0, column=0, sticky="w", pady=3
        )
        ttk.Entry(lf_model, textvariable=self.model_path_var).grid(
            row=0, column=1, sticky="ew", padx=5, pady=3
        )
        ttk.Button(lf_model, text="参照...", command=self._browse_model).grid(
            row=0, column=2, pady=3
        )

        row1 = ttk.Frame(lf_model)
        row1.grid(row=1, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Label(row1, text="Confidence:").pack(side="left")
        ttk.Entry(row1, textvariable=self.conf_var, width=8).pack(
            side="left", padx=(4, 12)
        )
        ttk.Label(row1, text="IoU:").pack(side="left")
        ttk.Entry(row1, textvariable=self.iou_var, width=8).pack(
            side="left", padx=(4, 12)
        )
        ttk.Label(row1, text="imgsz:").pack(side="left")
        ttk.Entry(row1, textvariable=self.imgsz_var, width=8).pack(
            side="left", padx=(4, 12)
        )

        row2 = ttk.Frame(lf_model)
        row2.grid(row=2, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Label(row2, text="マージ方式:").pack(side="left")
        ttk.Combobox(
            row2,
            textvariable=self.merge_var,
            values=["replace", "append"],
            state="readonly",
            width=10,
        ).pack(side="left", padx=(4, 15))
        ttk.Checkbutton(
            row2, text="重複枠を自動除去する", variable=self.rem_dup_var
        ).pack(side="left")

        lf_crop = ttk.LabelFrame(
            container, text="切り抜きCSV出力設定 (crop_export)", padding=10
        )
        lf_crop.pack(fill="x", pady=(0, 10))
        lf_crop.columnconfigure(1, weight=1)

        ttk.Label(lf_crop, text="出力ベースフォルダ:").grid(row=0, column=0, sticky="w", pady=3)
        e_out = ttk.Entry(lf_crop, textvariable=self.crop_out_var)
        e_out.grid(row=0, column=1, sticky="ew", padx=5, pady=3)
        e_out.bind("<KeyRelease>", lambda _e: self._update_crop_preview())

        ttk.Label(lf_crop, text="CSVファイル名:").grid(row=1, column=0, sticky="w", pady=3)
        e_csv = ttk.Entry(lf_crop, textvariable=self.crop_csv_var)
        e_csv.grid(row=1, column=1, sticky="ew", padx=5, pady=3)
        e_csv.bind("<KeyRelease>", lambda _e: self._update_crop_preview())

        ttk.Label(lf_crop, text="dataset_origin:").grid(
            row=2, column=0, sticky="w", pady=3
        )
        ttk.Entry(lf_crop, textvariable=self.crop_origin_var).grid(
            row=2, column=1, sticky="ew", padx=5, pady=3
        )

        ttk.Label(lf_crop, text="取得ソース (source_mode):").grid(
            row=3, column=0, sticky="w", pady=3
        )
        ttk.Combobox(
            lf_crop,
            textvariable=self.crop_source_var,
            values=["auto", "annotations", "model"],
            state="readonly",
            width=14,
        ).grid(row=3, column=1, sticky="w", padx=5, pady=3)

        row_filter1 = ttk.Frame(lf_crop)
        row_filter1.grid(row=4, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Label(row_filter1, text="最小幅 (px):").pack(side="left")
        ttk.Entry(row_filter1, textvariable=self.min_w_var, width=8).pack(
            side="left", padx=(4, 12)
        )
        ttk.Label(row_filter1, text="最小高さ (px):").pack(side="left")
        ttk.Entry(row_filter1, textvariable=self.min_h_var, width=8).pack(
            side="left", padx=(4, 12)
        )

        row_filter2 = ttk.Frame(lf_crop)
        row_filter2.grid(row=5, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Label(row_filter2, text="縦横比 下限 (H/W):").pack(side="left")
        ttk.Entry(row_filter2, textvariable=self.min_ar_var, width=8).pack(
            side="left", padx=(4, 12)
        )
        ttk.Label(row_filter2, text="縦横比 上限 (H/W):").pack(side="left")
        ttk.Entry(row_filter2, textvariable=self.max_ar_var, width=8).pack(
            side="left", padx=(4, 12)
        )

        ttk.Label(
            lf_crop,
            textvariable=self.crop_preview_var,
            foreground="#0b5394",
            wraplength=580,
            justify="left",
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(6, 0))

        btn_bar = ttk.Frame(container)
        btn_bar.pack(fill="x", pady=(8, 0))
        ttk.Button(btn_bar, text="キャンセル", command=self.destroy).pack(
            side="right", padx=4
        )
        ttk.Button(btn_bar, text="保存して反映", command=self._save).pack(
            side="right", padx=4
        )

    def _update_crop_preview(self):
        base = self.source_folder if self.source_folder is not None else Path.cwd()
        raw_out = self.crop_out_var.get().strip() or ".."
        out_path = Path(raw_out)
        resolved_out = (base / out_path).resolve() if not out_path.is_absolute() else out_path.resolve()
        csv_name = self.crop_csv_var.get().strip() or "panels.csv"
        self.crop_preview_var.set(
            f"切り抜き画像保存先: {resolved_out / 'images'}\n"
            f"切り抜きCSV保存先: {resolved_out / csv_name}"
        )

    def _browse_model(self):
        selected = filedialog.askopenfilename(
            parent=self,
            title="YOLO検出モデル (.pt) を選択",
            filetypes=[("PyTorch Model", "*.pt"), ("All files", "*.*")],
        )
        if selected:
            self.model_path_var.set(selected)

    def _save(self):
        try:
            model_cfg = self.cfg.setdefault("model", {})
            model_cfg["path"] = self.model_path_var.get().strip()
            model_cfg["confidence"] = float(self.conf_var.get())
            model_cfg["iou"] = float(self.iou_var.get())
            model_cfg["imgsz"] = int(self.imgsz_var.get())
            model_cfg["merge_mode"] = self.merge_var.get().strip()
            model_cfg["remove_duplicates"] = bool(self.rem_dup_var.get())

            crop_cfg = self.cfg.setdefault("crop_export", {})
            crop_cfg["output_dir"] = self.crop_out_var.get().strip() or ".."
            crop_cfg["csv_name"] = self.crop_csv_var.get().strip() or "panels.csv"
            crop_cfg["dataset_origin"] = self.crop_origin_var.get().strip()
            crop_cfg["source_mode"] = self.crop_source_var.get().strip()
            crop_cfg["min_panel_width"] = float(self.min_w_var.get())
            crop_cfg["min_panel_height"] = float(self.min_h_var.get())
            crop_cfg["min_aspect_ratio"] = float(self.min_ar_var.get())
            crop_cfg["max_aspect_ratio"] = float(self.max_ar_var.get())
        except ValueError as e:
            messagebox.showerror(
                "入力エラー", f"数値の形式が正しくありません:\n{e}", parent=self
            )
            return

        self.on_save()
        self.destroy()


# =====================================================================
# データセット作成＆パネル分類確認・修正タブ
# =====================================================================

class DatasetBuilderTab(ttk.Frame):
    def __init__(
        self,
        parent,
        cfg: dict,
        cfg_path: Path,
        save_cfg_cb: Callable[[], None],
        status_var: tk.StringVar,
        get_annotator_folder_cb: Callable[[], Path | None],
    ):
        super().__init__(parent, padding=6)
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.save_cfg_cb = save_cfg_cb
        self.status_var = status_var
        self.get_annotator_folder_cb = get_annotator_folder_cb

        self.df: pd.DataFrame | None = None
        self.current_csv_path: Path | None = None
        self.log_path: Path | None = None

        self.mode: str = MODE_OVERVIEW
        self.label_filter: str = FILTER_ALL
        self.filter_display_to_value: dict[str, str] = {}
        self.known_labels: list[str] = list(DEFAULT_CLASSES)

        self.review_queue: list[int] = []
        self.source_images: list[str] = []
        self.review_pos: int = 0
        self.source_pos: int = 0
        self.selected_index: int | None = None
        self.unsaved: int = 0
        self.history: list[dict] = []

        self._cached_source_key: str | None = None
        self._cached_source_base: Image.Image | None = None
        self.source_original: Image.Image | None = None
        self.source_photo: ImageTk.PhotoImage | None = None
        self.panel_photo: ImageTk.PhotoImage | None = None
        self.source_scale: float = 1.0
        self.source_offset_x: float = 0.0
        self.source_offset_y: float = 0.0
        self.source_display_width: int = 0
        self.source_display_height: int = 0

        cls_cfg = self.cfg.setdefault("classify_labeling", {})
        sim = self.cfg.setdefault("similarity_export", {})

        self.csv_path_var = tk.StringVar(value=str(sim.get("input_csv") or ""))
        self.dataset_root_var = tk.StringVar(value=str(sim.get("dataset_root") or ""))
        self.output_mode_var = tk.StringVar(
            value="overwrite" if sim.get("overwrite_input_csv", True) else "condition_dir"
        )
        self.backup_csv_var = tk.BooleanVar(value=bool(sim.get("backup_input_csv", True)))
        self.also_save_cond_var = tk.BooleanVar(
            value=bool(sim.get("also_save_to_condition_dir", True))
        )
        self.base_out_dir_var = tk.StringVar(
            value=str(sim.get("output_dir") or "panel_similarity")
        )
        self.condition_name_var = tk.StringVar(
            value=str(sim.get("condition_name") or "")
        )
        self.out_csv_name_var = tk.StringVar(
            value=str(sim.get("csv_name") or "panels_dataset.csv")
        )

        self.show_boxes_var = tk.BooleanVar(
            value=bool(cls_cfg.get("show_panel_boxes", True))
        )
        self.keep_selected_box_var = tk.BooleanVar(
            value=bool(cls_cfg.get("keep_selected_box_when_hidden", True))
        )
        self.show_label_text_var = tk.BooleanVar(
            value=bool(cls_cfg.get("show_label_text", False))
        )
        self.show_confidence_var = tk.BooleanVar(
            value=bool(cls_cfg.get("show_confidence", False))
        )
        self.review_all_var = tk.BooleanVar(
            value=bool(cls_cfg.get("review_all", False))
        )
        self.autosave_every_var = tk.StringVar(
            value=str(cls_cfg.get("autosave_every", 20))
        )

        default_cls_model = str(cls_cfg.get("model_path") or "").strip()
        if not default_cls_model:
            default_cls_model = str(sim.get("yolo", {}).get("model_path") or "").strip()
        self.cls_model_var = tk.StringVar(value=default_cls_model)
        self.cls_imgsz_var = tk.StringVar(value=str(cls_cfg.get("image_size", 224)))
        self.cls_min_conf_var = tk.StringVar(
            value=str(cls_cfg.get("min_confidence", 0.80))
        )
        self.cls_batch_var = tk.StringVar(value=str(cls_cfg.get("batch_size", 64)))
        self.cls_preserve_manual_var = tk.BooleanVar(
            value=bool(cls_cfg.get("preserve_manual", True))
        )
        self.cls_mapping_var = tk.StringVar(
            value=format_class_mapping_text(cls_cfg.get("class_mapping", {}))
        )
        self.cls_review_classes_var = tk.StringVar(
            value=", ".join(
                str(c).strip()
                for c in cls_cfg.get("review_classes", [])
                if str(c).strip()
            )
        )

        self.method_var = tk.StringVar(value=str(sim.get("method") or "yolo"))
        self.yolo_model_var = tk.StringVar(
            value=str(sim.get("yolo", {}).get("model_path") or default_cls_model)
        )
        self.pixel_cs_var = tk.StringVar(
            value=str(sim.get("pixel", {}).get("color_space") or "bgr")
        )
        self.resnet_pt_var = tk.BooleanVar(
            value=bool(sim.get("resnet18", {}).get("pretrained", True))
        )
        self.image_size_var = tk.StringVar(value=str(sim.get("image_size", 224)))
        self.tol_ratio_var = tk.StringVar(
            value=str(sim.get("row_y_tolerance_ratio", 0.75))
        )
        self.batch_size_var = tk.StringVar(value=str(sim.get("batch_size", 128)))
        self.device_var = tk.StringVar(value=str(sim.get("device") or "auto"))

        vis = sim.get("visualize", {})
        self.vis_rows_var = tk.BooleanVar(value=bool(vis.get("rows", False)))
        self.vis_neighbors_var = tk.BooleanVar(value=bool(vis.get("neighbors", False)))
        self.vis_only_var = tk.BooleanVar(value=bool(vis.get("only", False)))

        self.resolved_out_preview_var = tk.StringVar(value="")

        self._build_ui()
        self._rebuild_filter_options()
        self._on_method_changed()
        self._update_output_preview()

        if self.csv_path_var.get().strip():
            p = Path(self.csv_path_var.get().strip())
            if p.is_file():
                self.after(150, lambda path=p: self.load_csv_file(path, silent=True))

    # -----------------------------------------------------------------
    # UI構築
    # -----------------------------------------------------------------
    def _build_ui(self):
        # 1. 上部バー：対象CSVファイルと画像基準フォルダ
        csv_bar = ttk.Frame(self)
        csv_bar.pack(fill="x", pady=(0, 4))
        csv_bar.columnconfigure(1, weight=3)
        csv_bar.columnconfigure(4, weight=2)

        ttk.Label(csv_bar, text="対象CSV:").grid(row=0, column=0, sticky="w", padx=(0, 4))
        ttk.Entry(csv_bar, textvariable=self.csv_path_var).grid(
            row=0, column=1, sticky="ew", padx=4
        )
        btn_csv_box = ttk.Frame(csv_bar)
        btn_csv_box.grid(row=0, column=2, padx=(0, 10))
        ttk.Button(btn_csv_box, text="CSVを開く...", command=self.browse_csv).pack(
            side="left", padx=2
        )
        ttk.Button(btn_csv_box, text="再読込", command=self.reload_current_csv).pack(
            side="left", padx=2
        )

        ttk.Label(csv_bar, text="画像基準フォルダ:").grid(
            row=0, column=3, sticky="w", padx=(4, 4)
        )
        ttk.Entry(csv_bar, textvariable=self.dataset_root_var).grid(
            row=0, column=4, sticky="ew", padx=4
        )
        btn_root_box = ttk.Frame(csv_bar)
        btn_root_box.grid(row=0, column=5)
        ttk.Button(btn_root_box, text="選択...", command=self.browse_dataset_root).pack(
            side="left", padx=2
        )
        ttk.Button(
            btn_root_box, text="自動", command=self._reset_dataset_root
        ).pack(side="left", padx=2)

        # メイン左右分割（左：確認・クリック修正ビューア / 右：自動ラベリング・類似度・出力設定）
        self.main_paned = ttk.Panedwindow(self, orient="horizontal")
        self.main_paned.pack(fill="both", expand=True)

        self.left_area = ttk.Frame(self.main_paned)
        self.right_area = ttk.Frame(self.main_paned, width=410)
        self.main_paned.add(self.left_area, weight=3)
        self.main_paned.add(self.right_area, weight=1)

        # 左側サブタブ
        self.left_notebook = ttk.Notebook(self.left_area)
        self.left_notebook.pack(fill="both", expand=True, padx=(0, 6))

        annot_view_tab = ttk.Frame(self.left_notebook, padding=4)
        table_view_tab = ttk.Frame(self.left_notebook, padding=4)
        self.left_notebook.add(
            annot_view_tab, text="  パネル確認・クリック修正  "
        )
        self.left_notebook.add(table_view_tab, text="  CSVテーブル一覧  ")

        self._build_annotator_viewer_ui(annot_view_tab)
        self._build_table_subtab(table_view_tab)
        self._build_right_pipeline_panel(self.right_area)

        self.main_paned.bind("<Configure>", self._on_main_paned_configure)
        self.after(120, lambda: self.ensure_right_panel_visible(force=True))

    def _on_main_paned_configure(self, _event=None):
        self.ensure_right_panel_visible(force=False)

    def ensure_right_panel_visible(self, force: bool = False):
        try:
            total_w = self.main_paned.winfo_width()
            if total_w <= 200:
                return
            current_sash = self.main_paned.sashpos(0)
            right_w = total_w - current_sash
            if force or right_w < 260:
                target_right_w = min(420, max(340, int(total_w * 0.30)))
                self.main_paned.sashpos(0, max(450, total_w - target_right_w))
        except Exception:
            pass

    def _build_annotator_viewer_ui(self, parent):
        # ヘッダー情報バー
        top = ttk.Frame(parent, padding=(4, 2))
        top.pack(fill="x")
        self.mode_label = ttk.Label(
            top, text="元画像一覧・クリック修正モード", font=("Yu Gothic UI", 11, "bold")
        )
        self.mode_label.pack(side="left")
        self.info_label = ttk.Label(
            top, text="CSVを読み込むと分類結果が表示されます。", font=("Yu Gothic UI", 9)
        )
        self.info_label.pack(side="left", padx=12)
        self.progress_label = ttk.Label(
            top, text="0 / 0", font=("Yu Gothic UI", 10, "bold")
        )
        self.progress_label.pack(side="right")

        # ツールバー1段目
        toolbar1 = ttk.Frame(parent, padding=(4, 2))
        toolbar1.pack(fill="x")

        ttk.Button(
            toolbar1, text="モード切替 [Tab]", command=self.toggle_mode
        ).pack(side="left")
        ttk.Button(
            toolbar1, text="前画像 [A]", command=self.previous_source
        ).pack(side="left", padx=(6, 2))
        ttk.Button(
            toolbar1, text="次画像 [D]", command=self.next_source
        ).pack(side="left", padx=2)

        self.label_btn_container = ttk.Frame(toolbar1)
        self.label_btn_container.pack(side="left", padx=(10, 4))
        self._rebuild_label_buttons()

        ttk.Button(
            toolbar1, text="保存 [Ctrl+S]", command=self.save
        ).pack(side="right", padx=(4, 0))
        ttk.Button(
            toolbar1, text="戻す [U]", command=self.undo
        ).pack(side="right", padx=2)

        # ツールバー2段目
        toolbar2 = ttk.Frame(parent, padding=(4, 2))
        toolbar2.pack(fill="x")

        ttk.Label(toolbar2, text="表示枠:").pack(side="left", padx=(0, 4))
        self.filter_var = tk.StringVar(value="すべて")
        self.filter_combo = ttk.Combobox(
            toolbar2,
            textvariable=self.filter_var,
            state="readonly",
            width=22,
        )
        self.filter_combo.pack(side="left", padx=(0, 10))
        self.filter_combo.bind("<<ComboboxSelected>>", self.on_filter_changed)

        ttk.Checkbutton(
            toolbar2,
            text="パネル枠 [B]",
            variable=self.show_boxes_var,
            command=self.refresh,
        ).pack(side="left", padx=(0, 6))

        ttk.Checkbutton(
            toolbar2,
            text="ラベル名",
            variable=self.show_label_text_var,
            command=self.refresh,
        ).pack(side="left", padx=(0, 6))

        ttk.Checkbutton(
            toolbar2,
            text="信頼度",
            variable=self.show_confidence_var,
            command=self.refresh,
        ).pack(side="left", padx=(0, 6))

        ttk.Checkbutton(
            toolbar2,
            text="未確認全件を要確認対象にする",
            variable=self.review_all_var,
            command=self._on_review_all_toggled,
        ).pack(side="left", padx=(0, 6))

        # 左右キャンバス（左：選択パネル拡大 / 右：元画像・分類結果）
        body = ttk.Panedwindow(parent, orient="horizontal")
        body.pack(fill="both", expand=True, padx=2, pady=4)

        left_frame = ttk.Labelframe(body, text="選択パネル")
        right_frame = ttk.Labelframe(body, text="元画像・分類結果（クリックでパネル選択）")
        body.add(left_frame, weight=1)
        body.add(right_frame, weight=3)

        self.panel_canvas = tk.Canvas(left_frame, bg="#202020", highlightthickness=0)
        self.panel_canvas.pack(fill="both", expand=True)

        self.source_canvas = tk.Canvas(
            right_frame, bg="#202020", highlightthickness=0, cursor="crosshair"
        )
        self.source_canvas.pack(fill="both", expand=True)

        # 下部操作ガイド＆詳細ステータス
        bottom = ttk.Frame(parent, padding=(4, 2))
        bottom.pack(fill="x")
        guide_lbl = ttk.Label(
            bottom,
            text=(
                "Tab: モード切替 / クリック: パネル選択 / 1: normal / 2: hot / "
                "3: cluster_disconnection / 4: crack / A,D: 元画像移動 / "
                "←,→: 要確認移動 / B: 枠切替 / U: 戻す / Ctrl+S: 保存"
            ),
            font=("Yu Gothic UI", 9, "bold"),
            wraplength=760,
            justify="center",
        )
        guide_lbl.pack(fill="x")
        bottom.bind(
            "<Configure>",
            lambda e: guide_lbl.configure(wraplength=max(300, e.width - 16)),
        )
        self.viewer_status_label = ttk.Label(bottom, text="")
        self.viewer_status_label.pack(pady=(2, 0))

        self.panel_canvas.bind("<Configure>", lambda _e: self.refresh())
        self.source_canvas.bind("<Configure>", lambda _e: self.refresh())
        self.source_canvas.bind("<Button-1>", self.on_source_click)

    def _rebuild_label_buttons(self):
        for child in self.label_btn_container.winfo_children():
            child.destroy()

        ordered = list(self.known_labels)
        for idx, lbl in enumerate(ordered[:9], start=1):
            ttk.Button(
                self.label_btn_container,
                text=f"{idx}: {lbl}",
                command=lambda val=lbl: self.annotate_selected(val),
            ).pack(side="left", padx=2)

    def _build_table_subtab(self, parent):
        ttk.Label(
            parent,
            text="※ 行をダブルクリックすると、元画像上の該当パネルを選択した状態で確認・修正画面へ移動します（最大2,000行表示）",
            foreground="#555555",
        ).pack(anchor="w", pady=(0, 4))

        tree_frame = ttk.Frame(parent)
        tree_frame.pack(fill="both", expand=True)

        self.tree = ttk.Treeview(tree_frame, show="headings", height=18)
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        self.tree.bind("<Double-1>", self._on_table_double_click)

    def _build_right_pipeline_panel(self, outer_parent):
        """右ペイン：スクロール対応の自動ラベリング＆類似度計算・出力設定パネル。"""
        scroll_canvas = tk.Canvas(outer_parent, highlightthickness=0)
        vsb = ttk.Scrollbar(outer_parent, orient="vertical", command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=vsb.set)

        vsb.pack(side="right", fill="y")
        scroll_canvas.pack(side="left", fill="both", expand=True)

        parent = ttk.Frame(scroll_canvas, padding=(2, 0, 6, 4))
        win_id = scroll_canvas.create_window((0, 0), window=parent, anchor="nw")

        parent.bind(
            "<Configure>",
            lambda _e: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")),
        )
        scroll_canvas.bind(
            "<Configure>",
            lambda e: scroll_canvas.itemconfigure(win_id, width=e.width),
        )

        # 2A. 画像分類モデルによる自動ラベリング
        lf_cls = ttk.LabelFrame(
            parent,
            text="2A. 画像分類モデルによる自動ラベリング",
            padding=8,
        )
        lf_cls.pack(fill="x", pady=(0, 6))
        lf_cls.columnconfigure(1, weight=1)

        ttk.Label(lf_cls, text="分類モデル (.pt):").grid(
            row=0, column=0, sticky="w", pady=2
        )
        ttk.Entry(lf_cls, textvariable=self.cls_model_var).grid(
            row=0, column=1, sticky="ew", padx=4, pady=2
        )
        ttk.Button(
            lf_cls, text="参照...", command=self._browse_cls_model
        ).grid(row=0, column=2, pady=2)

        cls_row1 = ttk.Frame(lf_cls)
        cls_row1.grid(row=1, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(cls_row1, text="リサイズ(stretch):").pack(side="left")
        ttk.Entry(cls_row1, textvariable=self.cls_imgsz_var, width=5).pack(
            side="left", padx=(4, 8)
        )
        ttk.Label(cls_row1, text="確定信頼度:").pack(side="left")
        ttk.Entry(cls_row1, textvariable=self.cls_min_conf_var, width=5).pack(
            side="left", padx=(4, 8)
        )
        ttk.Label(cls_row1, text="バッチ:").pack(side="left")
        ttk.Entry(cls_row1, textvariable=self.cls_batch_var, width=5).pack(
            side="left", padx=(4, 0)
        )

        ttk.Label(lf_cls, text="クラス名変換(任意):").grid(
            row=2, column=0, sticky="w", pady=2
        )
        ttk.Entry(lf_cls, textvariable=self.cls_mapping_var).grid(
            row=2, column=1, columnspan=2, sticky="ew", padx=4, pady=2
        )

        ttk.Label(lf_cls, text="常時要確認クラス:").grid(
            row=3, column=0, sticky="w", pady=2
        )
        ttk.Entry(lf_cls, textvariable=self.cls_review_classes_var).grid(
            row=3, column=1, columnspan=2, sticky="ew", padx=4, pady=2
        )

        ttk.Checkbutton(
            lf_cls,
            text="手動確定済み (manual) ラベルは上書きしない",
            variable=self.cls_preserve_manual_var,
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(2, 4))

        ttk.Button(
            lf_cls,
            text="▶ 画像分類モデルで自動ラベリング実行",
            command=lambda: self.run_pipeline(run_classify=True, run_similarity=False),
        ).grid(row=5, column=0, columnspan=3, sticky="ew", pady=(2, 0))

        # 2B. 類似度計算・特徴量抽出
        lf_sim = ttk.LabelFrame(
            parent,
            text="2B. 類似度計算・特徴量抽出（任意）",
            padding=8,
        )
        lf_sim.pack(fill="x", pady=(0, 6))
        lf_sim.columnconfigure(1, weight=1)

        ttk.Label(lf_sim, text="計算方式:").grid(row=0, column=0, sticky="w", pady=2)
        method_combo = ttk.Combobox(
            lf_sim,
            textvariable=self.method_var,
            values=sorted(FEATURE_EXTRACTOR_REGISTRY.keys()),
            state="readonly",
            width=11,
        )
        method_combo.grid(row=0, column=1, sticky="w", padx=4, pady=2)
        method_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_method_changed())

        ttk.Button(
            lf_sim,
            text="類似度のみ実行",
            command=lambda: self.run_pipeline(run_classify=False, run_similarity=True),
        ).grid(row=0, column=2, pady=2)

        self.method_detail_frame = ttk.Frame(lf_sim)
        self.method_detail_frame.grid(
            row=1, column=0, columnspan=3, sticky="ew", pady=(2, 2)
        )
        self.method_detail_frame.columnconfigure(1, weight=1)

        row_p1 = ttk.Frame(lf_sim)
        row_p1.grid(row=2, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(row_p1, text="リサイズ:").pack(side="left")
        e_sz = ttk.Entry(row_p1, textvariable=self.image_size_var, width=5)
        e_sz.pack(side="left", padx=(4, 8))
        e_sz.bind("<KeyRelease>", lambda _e: self._update_output_preview())

        ttk.Label(row_p1, text="行Y許容比:").pack(side="left")
        e_tol = ttk.Entry(row_p1, textvariable=self.tol_ratio_var, width=5)
        e_tol.pack(side="left", padx=(4, 0))
        e_tol.bind("<KeyRelease>", lambda _e: self._update_output_preview())

        row_p2 = ttk.Frame(lf_sim)
        row_p2.grid(row=3, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(row_p2, text="バッチ:").pack(side="left")
        ttk.Entry(row_p2, textvariable=self.batch_size_var, width=5).pack(
            side="left", padx=(4, 8)
        )
        ttk.Label(row_p2, text="デバイス:").pack(side="left")
        ttk.Combobox(
            row_p2,
            textvariable=self.device_var,
            values=["auto", "cuda", "cpu"],
            width=6,
        ).pack(side="left", padx=4)

        row_vis = ttk.Frame(lf_sim)
        row_vis.grid(row=4, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ttk.Checkbutton(
            row_vis, text="行可視化", variable=self.vis_rows_var
        ).pack(side="left", padx=(0, 4))
        ttk.Checkbutton(
            row_vis, text="近傍可視化", variable=self.vis_neighbors_var
        ).pack(side="left", padx=(0, 4))
        ttk.Checkbutton(
            row_vis, text="可視化のみ", variable=self.vis_only_var
        ).pack(side="left")

        # 3. 保存・出力設定 & 一括実行
        lf_out = ttk.LabelFrame(parent, text="3. 保存・出力設定 & 一括実行", padding=8)
        lf_out.pack(fill="x", pady=(0, 6))
        lf_out.columnconfigure(1, weight=1)

        rb1 = ttk.Radiobutton(
            lf_out,
            text="入力CSVに直接上書き追加",
            variable=self.output_mode_var,
            value="overwrite",
            command=self._update_output_preview,
        )
        rb1.grid(row=0, column=0, columnspan=2, sticky="w", pady=1)

        sub_ow = ttk.Frame(lf_out)
        sub_ow.grid(row=1, column=0, columnspan=2, sticky="w", padx=(16, 0), pady=(0, 2))
        ttk.Checkbutton(
            sub_ow,
            text=".bak作成",
            variable=self.backup_csv_var,
        ).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(
            sub_ow,
            text="条件フォルダにも保存",
            variable=self.also_save_cond_var,
            command=self._update_output_preview,
        ).pack(side="left")

        rb2 = ttk.Radiobutton(
            lf_out,
            text="条件別フォルダへ新規出力",
            variable=self.output_mode_var,
            value="condition_dir",
            command=self._update_output_preview,
        )
        rb2.grid(row=2, column=0, columnspan=2, sticky="w", pady=1)

        ttk.Label(lf_out, text="出力親フォルダ:").grid(row=3, column=0, sticky="w", pady=2)
        e_out = ttk.Entry(lf_out, textvariable=self.base_out_dir_var)
        e_out.grid(row=3, column=1, sticky="ew", padx=4, pady=2)
        e_out.bind("<KeyRelease>", lambda _e: self._update_output_preview())

        ttk.Label(lf_out, text="条件フォルダ名:").grid(row=4, column=0, sticky="w", pady=2)
        e_cond = ttk.Entry(lf_out, textvariable=self.condition_name_var)
        e_cond.grid(row=4, column=1, sticky="ew", padx=4, pady=2)
        e_cond.bind("<KeyRelease>", lambda _e: self._update_output_preview())

        ttk.Label(lf_out, text="出力CSV名:").grid(row=5, column=0, sticky="w", pady=2)
        e_cname = ttk.Entry(lf_out, textvariable=self.out_csv_name_var)
        e_cname.grid(row=5, column=1, sticky="ew", padx=4, pady=2)
        e_cname.bind("<KeyRelease>", lambda _e: self._update_output_preview())

        row_auto = ttk.Frame(lf_out)
        row_auto.grid(row=6, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Label(row_auto, text="手動修正の自動保存間隔(件):").pack(side="left")
        ttk.Entry(row_auto, textvariable=self.autosave_every_var, width=5).pack(
            side="left", padx=4
        )

        ttk.Label(
            lf_out,
            textvariable=self.resolved_out_preview_var,
            foreground="#0b5394",
            wraplength=340,
            justify="left",
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=(4, 4))

        ttk.Button(
            lf_out,
            text="自動ラベリング ＋ 類似度計算 一括実行",
            command=lambda: self.run_pipeline(run_classify=True, run_similarity=True),
        ).grid(row=8, column=0, columnspan=2, sticky="ew", pady=(2, 2))

        ttk.Button(
            lf_out,
            text="設定を保存 (config.json)",
            command=self.save_settings_to_config,
        ).grid(row=9, column=0, columnspan=2, sticky="ew", pady=(2, 0))

    # -----------------------------------------------------------------
    # 確認・修正ビューア関連メソッド
    # -----------------------------------------------------------------
    def _get_effective_dataset_root(self) -> Path | None:
        raw_root = self.dataset_root_var.get().strip()
        if raw_root:
            return Path(raw_root).resolve()
        if self.current_csv_path is not None:
            return self.current_csv_path.parent.resolve()
        return self.get_annotator_folder_cb()

    def _reset_dataset_root(self):
        self.dataset_root_var.set("")
        self._cached_source_key = None
        self._cached_source_base = None
        self.refresh()

    def browse_dataset_root(self):
        selected = filedialog.askdirectory(title="画像基準フォルダを選択")
        if selected:
            self.dataset_root_var.set(str(Path(selected).resolve()))
            self._cached_source_key = None
            self._cached_source_base = None
            self.refresh()

    def browse_csv(self):
        if self.unsaved > 0 and self.df is not None:
            if messagebox.askyesno("未保存の変更", "現在のCSVの変更を保存しますか？"):
                self.save(silent=True)

        selected = filedialog.askopenfilename(
            title="読み込むCSVファイルを選択 (panels.csv / v5.csv 等)",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not selected:
            return
        csv_path = Path(selected).resolve()
        self.csv_path_var.set(str(csv_path))
        self.load_csv_file(csv_path)
        self._update_output_preview()

    def reload_current_csv(self):
        raw = self.csv_path_var.get().strip()
        if not raw:
            messagebox.showwarning("未選択", "先にCSVファイルを選択してください。")
            return
        self.load_csv_file(Path(raw).resolve())

    def set_csv_from_external(self, csv_path: Path):
        self.csv_path_var.set(str(csv_path.resolve()))
        self.load_csv_file(csv_path.resolve(), silent=True)
        self._update_output_preview()

    def _validate_columns(self, df: pd.DataFrame):
        required = {"panel_image", "source_image", "x1", "y1", "x2", "y2"}
        missing = required - set(df.columns)
        if missing:
            raise KeyError(
                f"CSVに必要な列がありません: {sorted(missing)}\nCSV列一覧: {df.columns.tolist()}"
            )

    def _prepare_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        user_map = parse_class_mapping_text(self.cls_mapping_var.get())
        for column in ["manual_label", "final_label", "label_source", "reviewed_at"]:
            if column in df.columns:
                values = df[column].where(df[column].notna(), "").astype(str).tolist()
                values = ["" if v.lower() == "nan" else v for v in values]
                if column in ("manual_label", "final_label"):
                    values = [normalize_label_name(v, user_map) for v in values]
                df.drop(columns=[column], inplace=True)
                df[column] = pd.Series(values, index=df.index, dtype="object")
            else:
                df[column] = pd.Series([""] * len(df), index=df.index, dtype="object")

        if "needs_review" not in df.columns:
            df["needs_review"] = True
        if "predicted_label" not in df.columns:
            df["predicted_label"] = pd.Series([""] * len(df), index=df.index, dtype="object")
        else:
            vals = df["predicted_label"].where(df["predicted_label"].notna(), "").astype(str).tolist()
            vals = [
                "" if v.lower() == "nan" else normalize_label_name(v, user_map)
                for v in vals
            ]
            df["predicted_label"] = pd.Series(vals, index=df.index, dtype="object")

        if "predicted_confidence" not in df.columns:
            df["predicted_confidence"] = pd.NA
        return df

    def _replay_log(self):
        if self.df is None or self.log_path is None or not self.log_path.exists():
            return
        user_map = parse_class_mapping_text(self.cls_mapping_var.get())
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                index = int(record["index"])
                if index not in self.df.index:
                    continue
                for column in ("manual_label", "final_label", "label_source", "reviewed_at"):
                    if column in record:
                        val = record[column]
                        if column in ("manual_label", "final_label"):
                            val = normalize_label_name(val, user_map)
                        self.df.at[index, column] = val
            except Exception:
                continue

    def _write_log(self, index: int):
        if self.df is None or self.log_path is None:
            return
        record = {"index": int(index)}
        if "panel_id" in self.df.columns:
            record["panel_id"] = safe_text(self.df.at[index, "panel_id"])
        for column in ("manual_label", "final_label", "label_source", "reviewed_at"):
            record[column] = safe_text(self.df.at[index, column])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())

    def _sync_known_labels(self):
        base = list(DEFAULT_CLASSES)
        user_map = parse_class_mapping_text(self.cls_mapping_var.get())
        if self.df is not None:
            for col in ("manual_label", "final_label", "predicted_label"):
                if col in self.df.columns:
                    for val in self.df[col].tolist():
                        t = normalize_label_name(val, user_map)
                        if t and t not in base:
                            base.append(t)
        self.known_labels = base
        self._rebuild_label_buttons()
        self._rebuild_filter_options()

    def _rebuild_filter_options(self):
        display_to_val = {"すべて": FILTER_ALL}
        options = ["すべて"]
        for lbl in self.known_labels:
            disp = f"{lbl} のみ"
            display_to_val[disp] = lbl
            options.append(disp)
        self.filter_display_to_value = display_to_val
        self.filter_combo["values"] = options
        if self.filter_var.get() not in options:
            self.filter_var.set("すべて")
            self.label_filter = FILTER_ALL

    def _build_review_queue(self):
        if self.df is None:
            self.review_queue = []
            return
        valid_set = set(self.known_labels)
        reviewed = self.df["manual_label"].map(safe_text).isin(valid_set)
        eligible = ~reviewed
        if not self.review_all_var.get():
            eligible &= as_bool(self.df["needs_review"])
        self.review_queue = self.df.index[eligible].tolist()

    def _build_source_list(self):
        if self.df is None:
            self.source_images = []
            return
        self.source_images = [
            v for v in self.df["_source_key"].drop_duplicates().tolist() if v
        ]

    def load_csv_file(self, csv_path: Path, silent: bool = False, replay_log: bool = True):
        if not csv_path.is_file():
            if not silent:
                messagebox.showerror("読込エラー", f"CSVが見つかりません:\n{csv_path}")
            return

        try:
            df = pd.read_csv(csv_path, low_memory=False)
            self._validate_columns(df)
            df = self._prepare_columns(df)
        except Exception as e:
            if not silent:
                messagebox.showerror("読込エラー", f"CSVの読み込みに失敗しました:\n{e}")
            return

        df["_source_key"] = df["source_image"].map(safe_text)
        self.df = df
        self.current_csv_path = csv_path
        self.log_path = csv_path.with_suffix(csv_path.suffix + ".annotations.jsonl")

        if replay_log:
            self._replay_log()

        backup = csv_path.with_suffix(csv_path.suffix + ".bak")
        if csv_path.exists() and not backup.exists():
            shutil.copy2(csv_path, backup)

        self._sync_known_labels()
        self._build_review_queue()
        self._build_source_list()

        self.review_pos = 0
        self.source_pos = 0
        self.selected_index = None
        self.unsaved = 0
        self.history = []
        self._cached_source_key = None
        self._cached_source_base = None

        self._refresh_table_view()
        self.refresh()
        self.status_var.set(
            f"CSV読込完了: {csv_path.name} ({len(df):,}パネル / 要確認: {len(self.review_queue):,}件)"
        )

    def _on_review_all_toggled(self):
        self._build_review_queue()
        self.review_pos = 0
        self.refresh()

    def get_display_label(self, row) -> tuple[str | None, str | None]:
        valid_set = set(self.known_labels)
        for column, source in (
            ("manual_label", "manual"),
            ("final_label", "final"),
            ("predicted_label", "prediction"),
        ):
            label = normalize_label_name(row.get(column, ""))
            if label in valid_set:
                return label, source
        return None, None

    def label_is_visible(self, row) -> bool:
        if self.mode == MODE_REVIEW or self.label_filter == FILTER_ALL:
            return True
        label, _ = self.get_display_label(row)
        return label == self.label_filter

    def on_filter_changed(self, _event=None):
        self.label_filter = self.filter_display_to_value.get(
            self.filter_var.get(), FILTER_ALL
        )
        self.mode = MODE_OVERVIEW
        if (
            self.df is not None
            and self.selected_index is not None
            and self.selected_index in self.df.index
        ):
            if not self.label_is_visible(self.df.loc[self.selected_index]):
                self.selected_index = None
        self.refresh()

    def get_current_source_value(self) -> str | None:
        if not self.source_images:
            return None
        self.source_pos = max(0, min(self.source_pos, len(self.source_images) - 1))
        return self.source_images[self.source_pos]

    def get_current_review_index(self) -> int | None:
        if not self.review_queue or self.review_pos >= len(self.review_queue):
            return None
        return self.review_queue[self.review_pos]

    def get_source_rows(self, source_value: str) -> pd.DataFrame:
        if self.df is None:
            return pd.DataFrame()
        return self.df[self.df["_source_key"].eq(safe_text(source_value))]

    def source_has_visible_panel(self, source_value: str) -> bool:
        if self.label_filter == FILTER_ALL:
            return True
        return any(
            self.label_is_visible(row)
            for _, row in self.get_source_rows(source_value).iterrows()
        )

    def toggle_mode(self):
        if self.df is None:
            return
        if self.mode == MODE_REVIEW:
            self.mode = MODE_OVERVIEW
            index = self.get_current_review_index()
            if index is not None and index in self.df.index:
                source = safe_text(self.df.at[index, "source_image"])
                if source in self.source_images:
                    self.source_pos = self.source_images.index(source)
                self.selected_index = index
        else:
            self.mode = MODE_REVIEW
            self._build_review_queue()
            self.review_pos = min(self.review_pos, max(0, len(self.review_queue) - 1))
        self.refresh()

    def refresh(self):
        if self.df is None:
            self.panel_canvas.delete("all")
            self.source_canvas.delete("all")
            self.progress_label.config(text="0 / 0")
            return
        if self.mode == MODE_REVIEW:
            self._refresh_review_mode()
        else:
            self._refresh_overview_mode()

    def _refresh_review_mode(self):
        assert self.df is not None
        index = self.get_current_review_index()
        self.mode_label.config(text="要確認モード")
        if index is None:
            self.panel_canvas.delete("all")
            self.source_canvas.delete("all")
            self.info_label.config(text="")
            self.progress_label.config(
                text=f"完了 {len(self.review_queue)}/{len(self.review_queue)}"
            )
            self.viewer_status_label.config(text="要確認データの確認が完了しました。")
            return

        self.selected_index = index
        source = safe_text(self.df.at[index, "source_image"])
        if source in self.source_images:
            self.source_pos = self.source_images.index(source)
        self._display_selected_panel(index)
        self._display_source_image(source, index)

        row = self.df.loc[index]
        conf = safe_float(row.get("predicted_confidence"))
        pred_lbl = normalize_label_name(row.get("predicted_label")) or "-"
        reason = safe_text(row.get("review_reason")) or "-"
        self.info_label.config(
            text=f"予測: {pred_lbl}    信頼度: {'-' if conf is None else f'{conf:.3f}'}    理由: {reason}"
        )
        self.progress_label.config(
            text=f"{self.review_pos + 1} / {len(self.review_queue)}"
        )
        self.viewer_status_label.config(
            text=f"panel_id: {row.get('panel_id', index)}    元画像: {source}"
        )

    def _refresh_overview_mode(self):
        assert self.df is not None
        self.mode_label.config(text="元画像一覧・クリック修正モード")
        source = self.get_current_source_value()
        if source is None:
            self.source_canvas.delete("all")
            self.panel_canvas.delete("all")
            self.info_label.config(text="")
            self.viewer_status_label.config(text="source_imageがありません。")
            return

        rows = self.get_source_rows(source)
        visible = [i for i, row in rows.iterrows() if self.label_is_visible(row)]
        if self.selected_index not in visible:
            self.selected_index = visible[0] if visible else None

        self._display_source_image(source, self.selected_index)
        if self.selected_index is not None:
            self._display_selected_panel(self.selected_index)
            self._update_selected_information()
        else:
            self.panel_canvas.delete("all")
            self.info_label.config(text="表示対象のパネルはありません。")

        self.progress_label.config(
            text=f"元画像 {self.source_pos + 1} / {len(self.source_images)}"
        )
        box_state = "表示" if self.show_boxes_var.get() else "非表示"
        self.viewer_status_label.config(
            text=(
                f"元画像: {source}    全パネル数: {len(rows):,}    "
                f"表示対象: {len(visible):,}    フィルター: {self.filter_var.get()}    枠: {box_state}"
            )
        )

    def _load_source_image_cached(self, source_value: str) -> Image.Image | None:
        csv_path = self.current_csv_path or (Path.cwd() / "panels.csv")
        dataset_root = self._get_effective_dataset_root()
        path = resolve_source_image_path(source_value, csv_path, dataset_root)

        cache_key = str(path)
        if self._cached_source_key == cache_key and self._cached_source_base is not None:
            return self._cached_source_base.copy()

        if not path.is_file():
            self.source_canvas.delete("all")
            self.viewer_status_label.config(text=f"元画像が見つかりません: {path}")
            return None

        try:
            with Image.open(path) as opened:
                base = opened.convert("RGB")
        except Exception as error:
            self.source_canvas.delete("all")
            self.viewer_status_label.config(text=f"元画像読込エラー: {error}")
            return None

        self._cached_source_key = cache_key
        self._cached_source_base = base
        return base.copy()

    def _display_source_image(self, source_value: str, selected_index: int | None = None):
        source = self._load_source_image_cached(source_value)
        if source is None:
            return

        draw = ImageDraw.Draw(source, "RGBA")
        rows = self.get_source_rows(source_value)
        line_width = max(3, round(min(source.size) / 300))
        selected_width = max(line_width + 3, round(min(source.size) / 180))
        font = load_font(max(11, round(min(source.size) / 90)))

        show_boxes = bool(self.show_boxes_var.get())
        keep_selected = bool(self.keep_selected_box_var.get())
        show_text = bool(self.show_label_text_var.get())
        show_conf = bool(self.show_confidence_var.get())

        for index, row in rows.iterrows():
            if not self.label_is_visible(row):
                continue
            coords = [safe_float(row.get(c)) for c in ("x1", "y1", "x2", "y2")]
            if any(v is None for v in coords):
                continue

            x1, y1, x2, y2 = coords
            left, top, right, bottom = (
                min(x1, x2),
                min(y1, y2),
                max(x1, x2),
                max(y1, y2),
            )
            label, source_kind = self.get_display_label(row)
            color = get_label_color(label, self.known_labels)
            selected = index == selected_index

            if selected and (show_boxes or keep_selected):
                margin = selected_width + 2
                draw.rectangle(
                    (left - margin, top - margin, right + margin, bottom + margin),
                    outline=(255, 255, 255, 255),
                    width=selected_width,
                )
            if show_boxes:
                draw.rectangle(
                    (left, top, right, bottom),
                    outline=(*color, 255),
                    width=selected_width if selected else line_width,
                )

            if show_text or show_conf:
                parts = []
                if show_text:
                    parts.append(get_label_display_name(label))
                confidence = safe_float(row.get("predicted_confidence"))
                if show_conf and confidence is not None:
                    parts.append(f"{confidence:.2f}")
                if source_kind == "prediction":
                    parts.append("(pred)")
                text = " ".join(parts)
                if text:
                    bbox = draw.textbbox((left, top), text, font=font)
                    text_y = max(0, top - (bbox[3] - bbox[1]) - 6)
                    bg = draw.textbbox((left, text_y), text, font=font)
                    draw.rectangle(
                        (bg[0] - 2, bg[1] - 2, bg[2] + 2, bg[3] + 2),
                        fill=(0, 0, 0, 190),
                    )
                    draw.text((left, text_y), text, fill=(*color, 255), font=font)

        self.source_original = source
        self._place_source_on_canvas(source)

    def _place_source_on_canvas(self, source: Image.Image):
        cw = max(self.source_canvas.winfo_width(), 100)
        ch = max(self.source_canvas.winfo_height(), 100)
        scale = min((cw - 12) / source.width, (ch - 12) / source.height, 1.0)
        dw = max(1, round(source.width * scale))
        dh = max(1, round(source.height * scale))

        self.source_photo = ImageTk.PhotoImage(
            source.resize((dw, dh), Image.Resampling.LANCZOS)
        )
        self.source_offset_x = (cw - dw) / 2
        self.source_offset_y = (ch - dh) / 2
        self.source_scale = scale
        self.source_display_width = dw
        self.source_display_height = dh

        self.source_canvas.delete("all")
        self.source_canvas.create_image(
            cw / 2, ch / 2, image=self.source_photo, anchor="center"
        )

    def _display_selected_panel(self, index: int):
        if self.df is None or index not in self.df.index:
            return
        csv_path = self.current_csv_path or (Path.cwd() / "panels.csv")
        dataset_root = self._get_effective_dataset_root()
        path = resolve_panel_image_path(
            safe_text(self.df.at[index, "panel_image"]), csv_path, dataset_root
        )

        cw = max(self.panel_canvas.winfo_width(), 100)
        ch = max(self.panel_canvas.winfo_height(), 100)

        if not path.is_file():
            self.panel_canvas.delete("all")
            self.panel_canvas.create_text(
                cw / 2,
                ch / 2,
                text=f"パネル画像がありません\n{path}",
                fill="white",
                justify="center",
            )
            return

        try:
            with Image.open(path) as opened:
                panel = opened.convert("RGB")
        except Exception as error:
            self.panel_canvas.delete("all")
            self.panel_canvas.create_text(
                cw / 2, ch / 2, text=f"読込エラー\n{error}", fill="white"
            )
            return

        panel.thumbnail((max(cw - 12, 100), max(ch - 12, 100)), Image.Resampling.LANCZOS)
        self.panel_photo = ImageTk.PhotoImage(panel)
        self.panel_canvas.delete("all")
        self.panel_canvas.create_image(
            cw / 2, ch / 2, image=self.panel_photo, anchor="center"
        )

    def on_source_click(self, event):
        if self.df is None or self.mode != MODE_OVERVIEW or self.source_scale <= 0:
            return

        image_x = (event.x - self.source_offset_x) / self.source_scale
        image_y = (event.y - self.source_offset_y) / self.source_scale
        if (
            image_x < 0
            or image_y < 0
            or image_x >= self.source_display_width / self.source_scale
            or image_y >= self.source_display_height / self.source_scale
        ):
            return

        source_val = self.get_current_source_value()
        if source_val is None:
            return

        containing = []
        nearest = []
        for index, row in self.get_source_rows(source_val).iterrows():
            if not self.label_is_visible(row):
                continue
            c = [safe_float(row.get(k)) for k in ("x1", "y1", "x2", "y2")]
            if any(v is None for v in c):
                continue
            x1, y1, x2, y2 = c
            left, top, right, bottom = (
                min(x1, x2),
                min(y1, y2),
                max(x1, x2),
                max(y1, y2),
            )
            distance = math.hypot(
                image_x - (left + right) / 2, image_y - (top + bottom) / 2
            )
            nearest.append((distance, index))
            if left <= image_x <= right and top <= image_y <= bottom:
                containing.append(((right - left) * (bottom - top), distance, index))

        selected = None
        if containing:
            containing.sort()
            selected = containing[0][2]
        elif nearest:
            nearest.sort()
            if nearest[0][0] <= max(20 / self.source_scale, 15):
                selected = nearest[0][1]

        if selected is None:
            self.viewer_status_label.config(text="クリック位置に表示対象のパネルがありません。")
            return

        self.selected_index = selected
        self.refresh()

    def _update_selected_information(self):
        if self.df is None or self.selected_index not in self.df.index:
            return
        row = self.df.loc[self.selected_index]
        label, kind = self.get_display_label(row)
        conf = safe_float(row.get("predicted_confidence"))
        names = {
            "manual": "manual",
            "final": "final",
            "prediction": "prediction",
        }
        pred_raw = normalize_label_name(row.get("predicted_label")) or "-"
        self.info_label.config(
            text=(
                f"選択: {get_label_display_name(label)}    "
                f"由来: {names.get(kind, '-')}    "
                f"予測: {pred_raw}    "
                f"信頼度: {'-' if conf is None else f'{conf:.3f}'}"
            )
        )

    def annotate_selected(self, label: str):
        if self.df is None:
            return
        norm_label = normalize_label_name(label)
        if norm_label not in self.known_labels:
            self.known_labels.append(norm_label)
            self._rebuild_label_buttons()
            self._rebuild_filter_options()

        index = (
            self.get_current_review_index()
            if self.mode == MODE_REVIEW
            else self.selected_index
        )
        if index is None or index not in self.df.index:
            self.viewer_status_label.config(text="修正対象パネルが選択されていません。")
            return

        cols = ("manual_label", "final_label", "label_source", "reviewed_at")
        self.history.append(
            {
                "index": index,
                "old": {c: self.df.at[index, c] for c in cols},
                "mode": self.mode,
                "review_pos": self.review_pos,
                "source_pos": self.source_pos,
                "selected_index": self.selected_index,
            }
        )

        self.df.at[index, "manual_label"] = norm_label
        self.df.at[index, "final_label"] = norm_label
        self.df.at[index, "label_source"] = "manual"
        self.df.at[index, "reviewed_at"] = datetime.now().isoformat(timespec="seconds")

        self._write_log(index)
        self.unsaved += 1

        try:
            autosave_n = max(1, int(self.autosave_every_var.get() or 20))
        except ValueError:
            autosave_n = 20
        if self.unsaved >= autosave_n:
            self.save(silent=True)

        if self.mode == MODE_REVIEW:
            self.review_pos += 1
        elif not self.label_is_visible(self.df.loc[index]):
            self.selected_index = None

        panel_id = (
            self.df.at[index, "panel_id"] if "panel_id" in self.df.columns else index
        )
        self.refresh()
        self._refresh_table_view()
        msg = f"panel_id {panel_id} を {norm_label} に変更しました。"
        self.viewer_status_label.config(text=msg)
        self.status_var.set(msg)

    def next_review(self):
        if self.mode == MODE_REVIEW and self.review_pos < len(self.review_queue):
            self.review_pos += 1
            self.refresh()

    def previous_review(self):
        if self.mode == MODE_REVIEW and self.review_pos > 0:
            self.review_pos -= 1
            self.refresh()

    def _move_source(self, step: int):
        if not self.source_images:
            return
        self.mode = MODE_OVERVIEW
        pos = self.source_pos + step
        while 0 <= pos < len(self.source_images):
            if self.source_has_visible_panel(self.source_images[pos]):
                self.source_pos = pos
                self.selected_index = None
                self.refresh()
                return
            pos += step
        self.viewer_status_label.config(
            text="この方向にフィルター対象の元画像はありません。"
        )

    def next_source(self):
        self._move_source(1)

    def previous_source(self):
        self._move_source(-1)

    def toggle_panel_boxes(self):
        self.show_boxes_var.set(not bool(self.show_boxes_var.get()))
        self.refresh()

    def undo(self):
        if self.df is None or not self.history:
            self.viewer_status_label.config(text="元に戻せる操作がありません。")
            return
        op = self.history.pop()
        index = op["index"]
        for c, v in op["old"].items():
            self.df.at[index, c] = v
        self.mode = op["mode"]
        self.review_pos = op["review_pos"]
        self.source_pos = op["source_pos"]
        self.selected_index = op["selected_index"]
        self._write_log(index)
        self.unsaved += 1
        self.refresh()
        self._refresh_table_view()
        self.viewer_status_label.config(text="直前の分類変更を元に戻しました。")

    def save(self, silent: bool = False):
        if self.df is None or self.current_csv_path is None:
            if not silent:
                messagebox.showwarning("未読込", "保存するCSVが読み込まれていません。")
            return
        try:
            save_df = self.df.drop(columns=["_source_key"], errors="ignore")
            atomic_save_csv(save_df, self.current_csv_path)
        except PermissionError as error:
            if not silent:
                messagebox.showerror(
                    "保存エラー",
                    f"CSVを保存できませんでした。Excel等で開いていないか確認してください。\n\n"
                    f"{self.current_csv_path}\n{error}",
                )
            raise
        self.unsaved = 0
        if not silent:
            msg = f"保存しました: {self.current_csv_path}"
            self.viewer_status_label.config(text=msg)
            self.status_var.set(msg)

    # -----------------------------------------------------------------
    # キーボードショートカット処理
    # -----------------------------------------------------------------
    def handle_shortcut_event(self, event) -> bool:
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return False
        if self.left_notebook.index(self.left_notebook.select()) != 0:
            return False
        if self.df is None:
            return False

        keysym = event.keysym
        state = getattr(event, "state", 0)
        ctrl_pressed = bool(state & 0x4)

        if ctrl_pressed and keysym in ("s", "S"):
            self.save(silent=False)
            return True
        if keysym == "Tab":
            self.toggle_mode()
            return True
        if keysym in ("a", "A"):
            self.previous_source()
            return True
        if keysym in ("d", "D"):
            self.next_source()
            return True
        if keysym in ("b", "B"):
            self.toggle_panel_boxes()
            return True
        if keysym in ("u", "U"):
            self.undo()
            return True
        if keysym == "Right":
            self.next_review()
            return True
        if keysym == "Left":
            self.previous_review()
            return True
        if keysym in ("1", "2", "3", "4", "5", "6", "7", "8", "9"):
            idx = int(keysym) - 1
            if 0 <= idx < len(self.known_labels):
                self.annotate_selected(self.known_labels[idx])
                return True
        return False

    # -----------------------------------------------------------------
    # CSVテーブル一覧サブタブ
    # -----------------------------------------------------------------
    def _refresh_table_view(self):
        self.tree.delete(*self.tree.get_children())
        if self.df is None:
            return

        display_df = self.df.drop(columns=["_source_key"], errors="ignore")
        priority_cols = [
            "panel_id",
            "final_label",
            "manual_label",
            "label_source",
            "predicted_label",
            "predicted_confidence",
            "needs_review",
            "review_reason",
            "max_neighbor_similarity",
            "source_image",
            "panel_image",
        ]
        ordered_cols = [c for c in priority_cols if c in display_df.columns] + [
            c for c in display_df.columns if c not in priority_cols
        ]

        self.tree["columns"] = ordered_cols
        for col in ordered_cols:
            self.tree.heading(col, text=col)
            width = 160 if col in ("panel_id", "panel_image", "source_image") else 105
            self.tree.column(col, width=width, stretch=False)

        preview_df = display_df[ordered_cols].head(2000)
        for df_idx, row in preview_df.iterrows():
            values = ["" if pd.isna(v) else str(v) for v in row.tolist()]
            self.tree.insert("", "end", iid=str(df_idx), values=values)

    def _on_table_double_click(self, _event):
        sel = self.tree.selection()
        if not sel or self.df is None:
            return
        df_idx = int(sel[0])
        if df_idx not in self.df.index:
            return

        self.mode = MODE_OVERVIEW
        self.label_filter = FILTER_ALL
        self.filter_var.set("すべて")
        source = safe_text(self.df.at[df_idx, "source_image"])
        if source in self.source_images:
            self.source_pos = self.source_images.index(source)
        self.selected_index = df_idx
        self.left_notebook.select(0)
        self.refresh()

    # -----------------------------------------------------------------
    # 自動ラベリング（画像分類モデル）＆類似度計算設定・実行
    # -----------------------------------------------------------------
    def _on_method_changed(self):
        for child in self.method_detail_frame.winfo_children():
            child.destroy()

        method = self.method_var.get().strip().lower()
        if method == "yolo":
            ttk.Label(
                self.method_detail_frame, text="分類モデル(.pt):"
            ).grid(row=0, column=0, sticky="w", pady=2)
            e_m = ttk.Entry(self.method_detail_frame, textvariable=self.yolo_model_var)
            e_m.grid(row=0, column=1, sticky="ew", padx=4, pady=2)
            e_m.bind("<KeyRelease>", lambda _e: self._update_output_preview())
            ttk.Button(
                self.method_detail_frame,
                text="2Aと同じ",
                command=self._copy_cls_model_to_sim,
            ).grid(row=0, column=2, padx=(0, 2), pady=2)
            ttk.Button(
                self.method_detail_frame,
                text="参照",
                command=self._browse_yolo_classify_model,
            ).grid(row=0, column=3, pady=2)
        elif method == "pixel":
            ttk.Label(
                self.method_detail_frame, text="色空間:"
            ).grid(row=0, column=0, sticky="w", pady=2)
            cb = ttk.Combobox(
                self.method_detail_frame,
                textvariable=self.pixel_cs_var,
                values=["bgr", "rgb", "gray"],
                state="readonly",
                width=10,
            )
            cb.grid(row=0, column=1, sticky="w", padx=4, pady=2)
            cb.bind("<<ComboboxSelected>>", lambda _e: self._update_output_preview())
        elif method == "resnet18":
            chk = ttk.Checkbutton(
                self.method_detail_frame,
                text="ImageNet事前学習済み重みを使用",
                variable=self.resnet_pt_var,
                command=self._update_output_preview,
            )
            chk.grid(row=0, column=0, columnspan=2, sticky="w", pady=2)

        self._update_output_preview()

    def _copy_cls_model_to_sim(self):
        val = self.cls_model_var.get().strip()
        if val:
            self.yolo_model_var.set(val)
            self._update_output_preview()

    def _browse_cls_model(self):
        selected = filedialog.askopenfilename(
            title="作成済みYOLO画像分類モデル (.pt) を選択",
            filetypes=[("PyTorch Model", "*.pt"), ("All files", "*.*")],
        )
        if selected:
            self.cls_model_var.set(selected)
            if not self.yolo_model_var.get().strip():
                self.yolo_model_var.set(selected)
                self._update_output_preview()

    def _browse_yolo_classify_model(self):
        selected = filedialog.askopenfilename(
            title="作成済みYOLO画像分類モデル (.pt) を選択",
            filetypes=[("PyTorch Model", "*.pt"), ("All files", "*.*")],
        )
        if selected:
            self.yolo_model_var.set(selected)
            if not self.cls_model_var.get().strip():
                self.cls_model_var.set(selected)
            self._update_output_preview()

    def _collect_all_cfg(self) -> tuple[dict, dict]:
        sim = self.cfg.setdefault("similarity_export", {})
        cls_cfg = self.cfg.setdefault("classify_labeling", {})

        raw_csv = self.csv_path_var.get().strip()
        raw_root = self.dataset_root_var.get().strip()

        sim["input_csv"] = raw_csv if raw_csv else None
        sim["dataset_root"] = raw_root if raw_root else None
        sim["overwrite_input_csv"] = self.output_mode_var.get() == "overwrite"
        sim["backup_input_csv"] = bool(self.backup_csv_var.get())
        sim["also_save_to_condition_dir"] = bool(self.also_save_cond_var.get())
        sim["output_dir"] = self.base_out_dir_var.get().strip() or "panel_similarity"
        sim["condition_name"] = self.condition_name_var.get().strip()
        sim["csv_name"] = self.out_csv_name_var.get().strip() or "panels_dataset.csv"

        sim["method"] = self.method_var.get().strip().lower() or "yolo"
        sim["image_size"] = int(self.image_size_var.get())
        sim["row_y_tolerance_ratio"] = float(self.tol_ratio_var.get())
        sim["batch_size"] = int(self.batch_size_var.get())
        dev = self.device_var.get().strip()
        sim["device"] = None if (not dev or dev.lower() == "auto") else dev

        sim.setdefault("yolo", {})["model_path"] = self.yolo_model_var.get().strip()
        sim.setdefault("pixel", {})["color_space"] = (
            self.pixel_cs_var.get().strip().lower()
        )
        sim.setdefault("resnet18", {})["pretrained"] = bool(self.resnet_pt_var.get())

        vis = sim.setdefault("visualize", {})
        vis["rows"] = bool(self.vis_rows_var.get())
        vis["neighbors"] = bool(self.vis_neighbors_var.get())
        vis["only"] = bool(self.vis_only_var.get())
        vis.setdefault("jpeg_quality", 95)

        cls_cfg["model_path"] = self.cls_model_var.get().strip()
        cls_cfg["image_size"] = int(self.cls_imgsz_var.get())
        cls_cfg["min_confidence"] = float(self.cls_min_conf_var.get())
        cls_cfg["batch_size"] = int(self.cls_batch_var.get())
        cls_cfg["preserve_manual"] = bool(self.cls_preserve_manual_var.get())
        cls_cfg["class_mapping"] = parse_class_mapping_text(self.cls_mapping_var.get())
        cls_cfg["review_classes"] = parse_review_classes_text(
            self.cls_review_classes_var.get()
        )
        cls_cfg["device"] = sim["device"]
        cls_cfg["show_panel_boxes"] = bool(self.show_boxes_var.get())
        cls_cfg["keep_selected_box_when_hidden"] = bool(
            self.keep_selected_box_var.get()
        )
        cls_cfg["show_label_text"] = bool(self.show_label_text_var.get())
        cls_cfg["show_confidence"] = bool(self.show_confidence_var.get())
        cls_cfg["review_all"] = bool(self.review_all_var.get())
        cls_cfg["autosave_every"] = max(1, int(self.autosave_every_var.get() or 20))

        return cls_cfg, sim

    def _resolve_paths_for_preview(self):
        raw_csv = self.csv_path_var.get().strip()
        input_csv = Path(raw_csv).resolve() if raw_csv else None

        raw_out = self.base_out_dir_var.get().strip() or "panel_similarity"
        out_obj = Path(raw_out)
        if out_obj.is_absolute():
            base_out_dir = out_obj.resolve()
        elif input_csv is not None:
            base_out_dir = (input_csv.parent / out_obj).resolve()
        else:
            folder = self.get_annotator_folder_cb()
            base_out_dir = (
                (folder / out_obj).resolve()
                if folder is not None
                else (self.cfg_path.parent / out_obj).resolve()
            )

        try:
            temp_cfg = {
                "method": self.method_var.get().strip().lower(),
                "image_size": int(self.image_size_var.get() or 224),
                "row_y_tolerance_ratio": float(self.tol_ratio_var.get() or 0.75),
                "condition_name": self.condition_name_var.get().strip(),
                "yolo": {"model_path": self.yolo_model_var.get().strip()},
                "pixel": {"color_space": self.pixel_cs_var.get().strip()},
                "resnet18": {"pretrained": bool(self.resnet_pt_var.get())},
            }
        except ValueError:
            temp_cfg = {"method": self.method_var.get().strip().lower()}

        condition_dir = build_similarity_condition_dir(base_out_dir, temp_cfg)
        return input_csv, condition_dir

    def _update_output_preview(self):
        input_csv, condition_dir = self._resolve_paths_for_preview()
        csv_name = self.out_csv_name_var.get().strip() or "panels_dataset.csv"
        if self.output_mode_var.get() == "overwrite":
            target_str = str(input_csv) if input_csv else "(入力CSVを選択してください)"
            lines = [f"出力先(上書き): {target_str}"]
            if self.also_save_cond_var.get():
                lines.append(f"控え: {condition_dir / csv_name}")
        else:
            lines = [f"出力先: {condition_dir / csv_name}"]
        self.resolved_out_preview_var.set("\n".join(lines))

    def save_settings_to_config(self):
        try:
            self._collect_all_cfg()
        except ValueError as e:
            messagebox.showerror("設定エラー", f"入力値を確認してください:\n{e}")
            return
        self.save_cfg_cb()
        self._update_output_preview()
        self.status_var.set(f"設定を保存しました: {self.cfg_path.name}")

    def run_pipeline(self, run_classify: bool, run_similarity: bool):
        try:
            cls_cfg, sim_cfg = self._collect_all_cfg()
        except ValueError as e:
            messagebox.showerror("設定エラー", f"パラメータの値が不正です:\n{e}")
            return

        self.save_cfg_cb()
        raw_csv = self.csv_path_var.get().strip()
        if not raw_csv:
            self.browse_csv()
            raw_csv = self.csv_path_var.get().strip()
            if not raw_csv:
                return

        input_csv = Path(raw_csv).resolve()
        if not input_csv.is_file():
            messagebox.showerror("エラー", f"入力CSVが見つかりません:\n{input_csv}")
            return

        if self.unsaved > 0 and self.df is not None:
            self.save(silent=True)

        dataset_root = self._get_effective_dataset_root()
        _, condition_dir = self._resolve_paths_for_preview()
        overwrite = self.output_mode_var.get() == "overwrite"
        backup = bool(self.backup_csv_var.get())
        also_cond = bool(self.also_save_cond_var.get())

        tasks = []
        if run_classify:
            tasks.append("画像分類モデルによる自動ラベリング")
        if run_similarity:
            tasks.append(f"類似度計算 ({sim_cfg['method']})")
        task_desc = " ＋ ".join(tasks)

        mode_label = (
            "入力CSVに直接上書き追加"
            if overwrite
            else "条件別フォルダへ新規出力"
        )
        if not messagebox.askyesno(
            "実行確認",
            f"以下の内容でデータセット処理を実行します。\n\n"
            f"対象CSV: {input_csv}\n"
            f"実行処理: {task_desc}\n"
            f"出力モード: {mode_label}\n\n"
            f"続行しますか？",
        ):
            return

        def update_status(text: str):
            self.after(0, lambda msg=text: self.status_var.set(msg))

        def worker():
            try:
                summary = run_dataset_pipeline(
                    input_csv=input_csv,
                    condition_dir=condition_dir,
                    run_classify=run_classify,
                    run_similarity=run_similarity,
                    cls_cfg=cls_cfg,
                    sim_cfg=sim_cfg,
                    cfg_dir=self.cfg_path.parent,
                    dataset_root=dataset_root,
                    overwrite_input_csv=overwrite,
                    backup_input_csv=backup,
                    also_save_to_condition_dir=also_cond,
                    progress_cb=update_status,
                )

                def on_done():
                    cls_res = summary.get("cls_summary")
                    sim_res = summary.get("sim_summary")

                    saved_list = "\n".join(str(p) for p in summary["saved_paths"])
                    if summary["saved_paths"]:
                        out_csv_path = summary["saved_paths"][0]
                        self.csv_path_var.set(str(out_csv_path))
                        self.load_csv_file(
                            out_csv_path, silent=True, replay_log=not run_classify
                        )

                    msg_lines = [f"「{task_desc}」が完了しました。\n"]
                    if cls_res:
                        msg_lines.append(
                            f"【自動ラベリング結果】\n"
                            f"  自動確定 (高信頼度): {cls_res['confirmed'] - cls_res['preserved_manual']:,} 件\n"
                            f"  手動確定保護: {cls_res['preserved_manual']:,} 件\n"
                            f"  要確認 (needs_review): {cls_res['needs_review']:,} 件"
                        )
                    if sim_res:
                        msg_lines.append(
                            f"【類似度計算 ({sim_res['method']})】\n"
                            f"  計算済みパネル: {sim_res['valid']:,} / {sim_res['total']:,}"
                        )
                    msg_lines.append(f"\n保存先:\n{saved_list}")

                    self.status_var.set(f"処理完了: {task_desc}")
                    messagebox.showinfo("処理完了", "\n".join(msg_lines))

                self.after(0, on_done)
            except Exception:
                detail = traceback.format_exc()
                print(detail)
                self.after(
                    0,
                    lambda msg=detail: messagebox.showerror("処理失敗", msg),
                )

        threading.Thread(target=worker, daemon=True).start()


# =====================================================================
# メインアプリケーション（アノテーション + データセット作成・確認修正統合）
# =====================================================================

class App:
    def __init__(self, root: tk.Tk, cfg_path: str | Path):
        self.root = root
        self.cfg_path = Path(cfg_path).resolve()
        self.cfg = self.load_cfg()
        self.classes = list(self.cfg["classes"])
        self.folder = None
        self.images = []
        self.i = 0
        self.image = None
        self.tkimg = None
        self.boxes = []
        self.model = None
        self.selected = None
        self.start = None
        self.zoom = 1.0
        self.scale = 1.0
        self.pan_x = self.pan_y = 0.0
        self.ox = self.oy = 0.0
        self.pan_start = None
        self.status = tk.StringVar(
            value="準備完了（フォルダを開くか、データセット作成・確認修正タブでCSVを読み込んでください）"
        )
        self.label_var = tk.StringVar(value=self.classes[0])

        self.ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        last = self.cfg.get("last_image_dir", "")
        if last and Path(last).is_dir():
            self.root.after(100, lambda p=Path(last): self.open_folder(p))

    def load_cfg(self):
        if self.cfg_path.is_file():
            data = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        else:
            data = {}
        data.setdefault("classes", ["panel"])
        data.setdefault("annotation_dir", ".annotations")
        data.setdefault("auto_save", True)
        data.setdefault("model", {})
        data.setdefault("export", {})
        crop_cfg = data.setdefault("crop_export", {})
        crop_cfg.setdefault("output_dir", "..")

        cls_cfg = data.setdefault("classify_labeling", {})
        cls_cfg.setdefault("model_path", "")
        cls_cfg.setdefault("image_size", 224)
        cls_cfg.setdefault("min_confidence", 0.80)
        cls_cfg.setdefault("batch_size", 64)
        cls_cfg.setdefault("preserve_manual", True)
        cls_cfg.setdefault("class_mapping", {})
        cls_cfg.setdefault("review_classes", [])
        cls_cfg.setdefault("show_panel_boxes", True)
        cls_cfg.setdefault("keep_selected_box_when_hidden", True)
        cls_cfg.setdefault("show_label_text", False)
        cls_cfg.setdefault("show_confidence", False)
        cls_cfg.setdefault("review_all", False)
        cls_cfg.setdefault("autosave_every", 20)

        sim = data.setdefault("similarity_export", {})
        sim.setdefault("input_csv", None)
        sim.setdefault("dataset_root", None)
        sim.setdefault("overwrite_input_csv", True)
        sim.setdefault("backup_input_csv", True)
        sim.setdefault("also_save_to_condition_dir", True)
        sim.setdefault("output_dir", "panel_similarity")
        sim.setdefault("condition_name", "")
        sim.setdefault("csv_name", "panels_dataset.csv")
        sim.setdefault("method", "yolo")
        sim.setdefault("image_size", 224)
        sim.setdefault("row_y_tolerance_ratio", 0.75)
        sim.setdefault("batch_size", 128)
        sim.setdefault("workers", 0)
        sim.setdefault("device", None)
        sim.setdefault("yolo", {})
        sim.setdefault("pixel", {"color_space": "bgr"})
        sim.setdefault("resnet18", {"pretrained": True})
        sim.setdefault(
            "visualize",
            {"rows": False, "neighbors": False, "only": False, "jpeg_quality": 95},
        )
        return data

    def save_cfg(self):
        self.cfg["classes"] = self.classes
        self.cfg_path.write_text(
            json.dumps(self.cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def ui(self):
        self.root.title("PV Panel Annotator & Dataset Builder v3.0")
        self.root.geometry("1600x920")
        self.root.minsize(1150, 720)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=4, pady=(4, 0))

        # タブ1: アノテーション & 切り抜き（物体検知用）
        annotator_tab = ttk.Frame(self.notebook)
        self.notebook.add(annotator_tab, text="  アノテーション & 切り抜き (物体検知)  ")
        self._build_annotator_tab(annotator_tab)

        # タブ2: データセット作成 & 分類確認・修正
        self.dataset_tab = DatasetBuilderTab(
            self.notebook,
            cfg=self.cfg,
            cfg_path=self.cfg_path,
            save_cfg_cb=self.save_cfg,
            status_var=self.status,
            get_annotator_folder_cb=lambda: self.folder,
        )
        self.notebook.add(
            self.dataset_tab,
            text="  データセット作成 (自動ラベリング / 確認・クリック修正)  ",
        )
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        # 共通ステータスバー
        ttk.Label(
            self.root, textvariable=self.status, relief="sunken", anchor="w", padding=(6, 2)
        ).pack(fill="x", side="bottom")

        # グローバルキーバインド
        self.root.bind("<Tab>", self._on_global_tab)
        self.root.bind("<Control-s>", self._on_global_ctrl_s)
        self.root.bind("<Key>", self._on_global_key)

    def _on_tab_changed(self, _event=None):
        if self.notebook.index(self.notebook.select()) == 1:
            self.root.after(50, lambda: self.dataset_tab.ensure_right_panel_visible(force=False))

    def _on_global_tab(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        if self.notebook.index(self.notebook.select()) == 1:
            if self.dataset_tab.handle_shortcut_event(event):
                return "break"

    def _on_global_ctrl_s(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        active_tab = self.notebook.index(self.notebook.select())
        if active_tab == 0:
            self.save()
        elif active_tab == 1:
            self.dataset_tab.save(silent=False)
        return "break"

    def _on_global_key(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        active_tab = self.notebook.index(self.notebook.select())
        if active_tab == 1:
            self.dataset_tab.handle_shortcut_event(event)

    def _build_annotator_tab(self, parent):
        bar = ttk.Frame(parent)
        bar.pack(fill="x", padx=6, pady=6)

        buttons = [
            ("フォルダを開く", lambda: self.open_folder()),
            ("前へ", self.prev),
            ("次へ", self.next),
            ("保存", self.save),
            ("自動:現在", self.auto_current),
            ("自動:全画像", self.auto_all),
            ("表示を合わせる", self.fit),
            ("YOLO出力", self.export),
            ("切り抜きCSV", self.export_crops),
            ("検出・切り抜き設定", self.open_detect_crop_settings),
            ("ラベル追加", self.add_label),
        ]
        for text, command in buttons:
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=2)

        ttk.Label(bar, text="ラベル:").pack(side="left", padx=(10, 2))
        self.combo = ttk.Combobox(
            bar,
            textvariable=self.label_var,
            values=self.classes,
            state="readonly",
            width=12,
        )
        self.combo.pack(side="left")
        ttk.Button(bar, text="選択削除 (Del)", command=self.delete).pack(side="right")

        body = ttk.Panedwindow(parent, orient="horizontal")
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        right = ttk.Frame(body, width=270)
        body.add(left, weight=5)
        body.add(right, weight=1)

        self.canvas = tk.Canvas(
            left, bg="#202124", cursor="crosshair", highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)
        self.list = tk.Listbox(right)
        self.list.pack(fill="both", expand=True, padx=5, pady=5)
        self.list.bind("<<ListboxSelect>>", self.select_list)

        ttk.Label(
            right,
            text=(
                "左ドラッグ: box作成\n"
                "クリック: box選択\n"
                "ホイール: ズーム\n"
                "中ボタンドラッグ: 移動\n"
                "0: 全体表示\n"
                "A/D・←/→: 画像移動"
            ),
            justify="left",
        ).pack(anchor="w", padx=8, pady=8)

        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<Configure>", lambda event: self.redraw())
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Button-4>", lambda event: self.zoom_at(event.x, event.y, 1.2))
        self.canvas.bind(
            "<Button-5>", lambda event: self.zoom_at(event.x, event.y, 1 / 1.2)
        )
        self.canvas.bind("<ButtonPress-2>", self.pan_press)
        self.canvas.bind("<B2-Motion>", self.pan_drag)
        self.canvas.bind(
            "<ButtonRelease-2>", lambda event: setattr(self, "pan_start", None)
        )

        for key, function in [
            ("<Left>", self.prev),
            ("<Key-a>", self.prev),
            ("<Right>", self.next),
            ("<Key-d>", self.next),
            ("<Delete>", self.delete),
            ("<Key-0>", self.fit),
        ]:
            self.root.bind(
                key,
                lambda event, fn=function: self._dispatch_annotator_shortcut(event, fn),
            )

    def _dispatch_annotator_shortcut(self, event, fn):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        if self.notebook.index(self.notebook.select()) != 0:
            return
        fn()

    def open_detect_crop_settings(self):
        def on_saved():
            self.model = None
            self.save_cfg()
            self.status.set(f"検出・切り抜き設定を保存しました: {self.cfg_path.name}")

        DetectCropSettingsDialog(
            self.root, self.cfg, self.cfg_path.parent, self.folder, on_saved
        )

    def resolve_out_dir(self, raw_dir, default_dir):
        out = Path(raw_dir or default_dir)
        return (self.folder / out).resolve() if not out.is_absolute() else out.resolve()

    def resolve_crop_base_dir(self) -> Path:
        crop_cfg = self.cfg.get("crop_export", {})
        raw_dir = str(crop_cfg.get("output_dir") or "").strip()
        if not raw_dir or (self.folder.name == "resource_image" and raw_dir == "panel_crops"):
            raw_dir = ".."
        return self.resolve_out_dir(raw_dir, "..")

    def excluded_roots(self):
        crop_base = self.resolve_crop_base_dir()
        roots = [
            (self.folder / self.cfg.get("annotation_dir", ".annotations")).resolve(),
            self.resolve_out_dir(
                self.cfg.get("export", {}).get("output_dir"), "../yolo_dataset"
            ),
            (crop_base / "images").resolve(),
            self.resolve_out_dir(
                self.cfg.get("similarity_export", {}).get("output_dir"),
                "panel_similarity",
            ),
        ]
        return roots

    def open_folder(self, path=None):
        selected = path or filedialog.askdirectory(title="画像フォルダ")
        if not selected:
            return
        target_path = Path(selected)
        if not target_path.is_dir():
            return

        self.save()
        self.folder = target_path.resolve()
        if self.folder.name == "resource_image":
            crop_cfg = self.cfg.setdefault("crop_export", {})
            if str(crop_cfg.get("output_dir") or "").strip() in ("", "panel_crops"):
                crop_cfg["output_dir"] = ".."

        excluded = self.excluded_roots()
        found_images = []
        for root_dir, dirs, files in os.walk(self.folder):
            root_path = Path(root_dir).resolve()
            dirs[:] = [
                d for d in dirs
                if not any(
                    (root_path / d) == ex or (root_path / d).is_relative_to(ex)
                    for ex in excluded
                )
            ]
            for fname in files:
                p = root_path / fname
                if p.suffix.lower() in IMG_EXT:
                    found_images.append(p)

        self.images = sorted(found_images)

        if not self.images:
            messagebox.showwarning("画像なし", "対応画像がありません")
            return

        self.cfg["last_image_dir"] = str(self.folder)
        self.save_cfg()
        self.i = 0
        self.load()
        existing, empty, missing = self.annotation_inventory()
        self.status.set(
            self.status.get()
            + f"  引継ぎ: ラベルあり={existing}, 空ラベル={empty}, 未作成={missing}"
        )

    def ann_path(self, path):
        return (
            self.folder
            / self.cfg.get("annotation_dir", ".annotations")
            / path.relative_to(self.folder).with_suffix(".txt")
        )

    def annotation_inventory(self):
        existing = empty = missing = 0
        for path in self.images:
            annotation_path = self.ann_path(path)
            if not annotation_path.exists():
                missing += 1
            elif annotation_path.stat().st_size == 0:
                empty += 1
            else:
                existing += 1
        return existing, empty, missing

    def load(self):
        if not self.images:
            return

        path = self.images[self.i]
        self.image = Image.open(path).convert("RGB")
        self.boxes = []
        annotation_path = self.ann_path(path)
        width, height = self.image.size

        if annotation_path.exists():
            for line in annotation_path.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if len(values) >= 5:
                    cls = int(values[0])
                    xc, yc, bw, bh = map(float, values[1:5])
                    self.boxes.append(
                        Box(
                            cls,
                            (xc - bw / 2) * width,
                            (yc - bh / 2) * height,
                            (xc + bw / 2) * width,
                            (yc + bh / 2) * height,
                        )
                    )

        self.selected = None
        self.fit(False)
        self.redraw()
        self.status.set(
            f"{self.i + 1}/{len(self.images)}  {path.name}  "
            f"{width}x{height}  boxes={len(self.boxes)}"
        )

    def save(self):
        if not self.image or not self.images:
            return

        annotation_path = self.ann_path(self.images[self.i])
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        width, height = self.image.size
        rows = []

        for box in self.boxes:
            cls, x, y, bw, bh = box.norm(width, height)
            if bw > 0 and bh > 0:
                rows.append(f"{cls} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")

        annotation_path.write_text(
            ("\n".join(rows) + "\n") if rows else "", encoding="utf-8"
        )

    def fit(self, redraw=True):
        self.zoom = 1.0
        self.pan_x = self.pan_y = 0.0
        if redraw:
            self.redraw()

    def redraw(self):
        self.canvas.delete("all")
        if not self.image:
            return

        canvas_width = max(10, self.canvas.winfo_width())
        canvas_height = max(10, self.canvas.winfo_height())
        image_width, image_height = self.image.size
        base = min(canvas_width / image_width, canvas_height / image_height)
        self.scale = base * self.zoom
        new_width = max(1, int(image_width * self.scale))
        new_height = max(1, int(image_height * self.scale))
        self.ox = (canvas_width - new_width) / 2 + self.pan_x
        self.oy = (canvas_height - new_height) / 2 + self.pan_y

        resized = self.image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        self.tkimg = ImageTk.PhotoImage(resized)
        self.canvas.create_image(self.ox, self.oy, anchor="nw", image=self.tkimg)
        self.list.delete(0, "end")

        for index, box in enumerate(self.boxes):
            color = "#ffcc00" if index == self.selected else "#00e5ff"
            self.canvas.create_rectangle(
                self.ox + box.x1 * self.scale,
                self.oy + box.y1 * self.scale,
                self.ox + box.x2 * self.scale,
                self.oy + box.y2 * self.scale,
                outline=color,
                width=3 if index == self.selected else 2,
            )
            name = self.classes[box.cls] if box.cls < len(self.classes) else str(box.cls)
            self.canvas.create_text(
                self.ox + box.x1 * self.scale + 3,
                self.oy + box.y1 * self.scale + 2,
                anchor="nw",
                text=name,
                fill="black",
                font=("TkDefaultFont", 10, "bold"),
            )
            self.list.insert("end", f"{index + 1}: {name}")

        if self.selected is not None:
            self.list.selection_set(self.selected)

    def to_img(self, x, y):
        return (x - self.ox) / self.scale, (y - self.oy) / self.scale

    def wheel(self, event):
        self.zoom_at(event.x, event.y, 1.2 if event.delta > 0 else 1 / 1.2)
        return "break"

    def zoom_at(self, x, y, factor):
        if not self.image:
            return

        image_x, image_y = self.to_img(x, y)
        self.zoom = max(0.25, min(8.0, self.zoom * factor))
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        image_width, image_height = self.image.size
        scale = min(canvas_width / image_width, canvas_height / image_height) * self.zoom
        self.pan_x = x - (canvas_width - image_width * scale) / 2 - image_x * scale
        self.pan_y = y - (canvas_height - image_height * scale) / 2 - image_y * scale
        self.redraw()

    def pan_press(self, event):
        self.pan_start = (event.x, event.y, self.pan_x, self.pan_y)

    def pan_drag(self, event):
        if self.pan_start:
            x, y, pan_x, pan_y = self.pan_start
            self.pan_x = pan_x + event.x - x
            self.pan_y = pan_y + event.y - y
            self.redraw()

    def hit(self, x, y):
        image_x, image_y = self.to_img(x, y)
        for index in range(len(self.boxes) - 1, -1, -1):
            box = self.boxes[index]
            if box.x1 <= image_x <= box.x2 and box.y1 <= image_y <= box.y2:
                return index
        return None

    def press(self, event):
        index = self.hit(event.x, event.y)
        if index is not None:
            self.selected = index
            self.redraw()
            return

        self.selected = None
        self.start = self.to_img(event.x, event.y)
        self.temp = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#ff4081", width=2
        )

    def drag(self, event):
        if self.start is not None:
            x, y = self.start
            self.canvas.coords(
                self.temp,
                self.ox + x * self.scale,
                self.oy + y * self.scale,
                event.x,
                event.y,
            )

    def release(self, event):
        if self.start is None:
            return

        x1, y1 = self.start
        x2, y2 = self.to_img(event.x, event.y)
        self.start = None
        width, height = self.image.size
        x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
        y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))

        if x2 - x1 >= 3 and y2 - y1 >= 3:
            self.boxes.append(
                Box(self.classes.index(self.label_var.get()), x1, y1, x2, y2)
            )
            self.selected = len(self.boxes) - 1
            self.save()
        self.redraw()

    def select_list(self, _event):
        selection = self.list.curselection()
        self.selected = selection[0] if selection else None
        self.redraw()

    def delete(self):
        if self.selected is not None:
            self.boxes.pop(self.selected)
            self.selected = None
            self.save()
            self.redraw()

    def move(self, direction):
        if self.images:
            self.save()
            self.i = (self.i + direction) % len(self.images)
            self.load()

    def next(self):
        self.move(1)

    def prev(self):
        self.move(-1)

    def add_label(self):
        value = simpledialog.askstring("ラベル追加", "新しいラベル名:")
        if value and value.strip() not in self.classes:
            value = value.strip()
            self.classes.append(value)
            self.combo["values"] = self.classes
            self.label_var.set(value)
            self.save_cfg()

    def get_model(self):
        if self.model is None:
            from ultralytics import YOLO

            configured_path = self.cfg.get("model", {}).get("path", "")
            if not configured_path:
                raise ValueError("config.json の model.path を指定してください")

            model_path = Path(configured_path)
            if not model_path.is_absolute():
                model_path = (self.cfg_path.parent / model_path).resolve()

            if not model_path.is_file():
                raise FileNotFoundError(
                    "YOLOモデルが見つかりません。\n"
                    f"指定値: {configured_path}\n"
                    f"探索先: {model_path}"
                )

            self.model = YOLO(str(model_path))
        return self.model

    def predict_image_boxes(self, image_path):
        model = self.get_model()
        model_cfg = self.cfg["model"]
        mapping = {
            str(key).strip().lower(): str(value).strip()
            for key, value in model_cfg.get("class_mapping", {}).items()
        }
        result = model.predict(
            str(image_path),
            conf=float(model_cfg.get("confidence", 0.25)),
            iou=float(model_cfg.get("iou", 0.7)),
            imgsz=int(model_cfg.get("imgsz", 640)),
            device=model_cfg.get("device"),
            verbose=False,
        )[0]

        predicted_boxes = []
        if result.boxes is not None:
            for xyxy, detected_class, confidence in zip(
                result.boxes.xyxy.cpu().tolist(),
                result.boxes.cls.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
            ):
                class_index = int(detected_class)
                source_name = str(result.names[class_index]).strip()
                target_name = mapping.get(source_name.lower(), source_name)

                if target_name in self.classes:
                    predicted_boxes.append(
                        Box(
                            self.classes.index(target_name),
                            float(xyxy[0]),
                            float(xyxy[1]),
                            float(xyxy[2]),
                            float(xyxy[3]),
                            float(confidence),
                        )
                    )

        if bool(model_cfg.get("remove_duplicates", True)):
            predicted_boxes = remove_duplicate_boxes(
                predicted_boxes,
                iou_threshold=float(model_cfg.get("duplicate_iou", 0.70)),
                containment_threshold=float(
                    model_cfg.get("duplicate_containment", 0.90)
                ),
                class_aware=True,
            )
        return predicted_boxes

    def infer(self, indices):
        self.get_model()
        model_cfg = self.cfg["model"]
        remove_duplicates = bool(model_cfg.get("remove_duplicates", True))
        duplicate_iou = float(model_cfg.get("duplicate_iou", 0.70))
        duplicate_containment = float(
            model_cfg.get("duplicate_containment", 0.90)
        )

        indices = list(indices)
        total = len(indices)

        for number, image_index in enumerate(indices, 1):
            image_path = self.images[image_index]
            predicted_boxes = self.predict_image_boxes(image_path)

            with Image.open(image_path) as image:
                width, height = image.size

            if model_cfg.get("merge_mode", "replace").lower() == "append":
                boxes = self.read_boxes(image_path, width, height) + predicted_boxes
                before_count = len(boxes)
                if remove_duplicates:
                    boxes = remove_duplicate_boxes(
                        boxes,
                        iou_threshold=duplicate_iou,
                        containment_threshold=duplicate_containment,
                        class_aware=True,
                    )
                removed_count = before_count - len(boxes)
            else:
                boxes = predicted_boxes
                removed_count = 0

            self.write_boxes(image_path, boxes, width, height)
            status_text = (
                f"自動アノテーション {number}/{total} "
                f"検出={len(predicted_boxes)} "
                f"重複除去={removed_count} 保存={len(boxes)}"
            )
            self.root.after(0, lambda text=status_text: self.status.set(text))

        self.root.after(0, self.load)

    def read_boxes(self, path, width, height):
        boxes = []
        annotation_path = self.ann_path(path)
        if not annotation_path.exists():
            return boxes

        for line in annotation_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if not values or len(values) < 5:
                continue

            try:
                cls = int(values[0])
                x, y, bw, bh = map(float, values[1:5])
            except ValueError:
                continue

            boxes.append(
                Box(
                    cls,
                    (x - bw / 2) * width,
                    (y - bh / 2) * height,
                    (x + bw / 2) * width,
                    (y + bh / 2) * height,
                    conf=None,
                )
            )
        return boxes

    def write_boxes(self, path, boxes, width, height):
        annotation_path = self.ann_path(path)
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        annotation_path.write_text(
            "".join(
                f"{cls} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n"
                for cls, x, y, bw, bh in (
                    box.norm(width, height) for box in boxes
                )
            ),
            encoding="utf-8",
        )

    def run_bg(self, ids):
        ids = list(ids)

        def run():
            try:
                self.infer(ids)
            except Exception:
                error_detail = traceback.format_exc()
                print(error_detail)
                self.root.after(
                    0,
                    lambda message=error_detail: messagebox.showerror(
                        "自動アノテーション失敗", message
                    ),
                )

        threading.Thread(target=run, daemon=True).start()

    def auto_current(self):
        self.save()
        self.run_bg([self.i])

    def auto_all(self):
        if messagebox.askyesno("確認", "全画像にモデルを適用しますか？"):
            self.save()
            self.run_bg(range(len(self.images)))

    def export(self):
        if not self.images:
            return

        self.save()
        out_cfg = self.cfg.get("export", {})
        out = self.resolve_out_dir(out_cfg.get("output_dir"), "../yolo_dataset")

        if out.exists() and not messagebox.askyesno(
            "再構築",
            "出力先の images/labels だけを削除し、現在の分割設定で再構築します。"
            "元画像と .annotations は削除・変更しません。続行しますか？",
        ):
            return

        try:
            out, groups = export_dataset(
                self.folder, self.images, self.ann_path, self.classes, out_cfg
            )
        except Exception as error:
            messagebox.showerror("出力失敗", str(error))
            return

        counts = {key: len(value) for key, value in groups.items()}
        messagebox.showinfo(
            "完了",
            f'出力完了\n{out}\ntrain={counts["train"]}, '
            f'val={counts["val"]}, test={counts["test"]}',
        )

    def export_crops(self):
        if not self.images:
            return

        self.save()
        crop_cfg = self.cfg.get("crop_export", {})
        out = self.resolve_crop_base_dir()
        crop_img_dir = (out / "images").resolve()
        csv_name = str(crop_cfg.get("csv_name", "panels.csv"))
        csv_path = (out / csv_name).resolve()

        if crop_img_dir == self.folder or self.folder.is_relative_to(crop_img_dir):
            messagebox.showerror("出力失敗", "切り抜き画像保存先を元画像フォルダと同じまたは親にはできません")
            return

        ann_root = (self.folder / self.cfg.get("annotation_dir", ".annotations")).resolve()
        if crop_img_dir == ann_root or crop_img_dir.is_relative_to(ann_root):
            messagebox.showerror("出力失敗", "出力先を .annotations 内にはできません")
            return

        if (crop_img_dir.exists() or csv_path.exists()) and not messagebox.askyesno(
            "切り抜きCSV出力",
            f"以下の場所へ単一パネル切り抜き画像とCSVを書き出します。\n"
            f"既存の images/ と CSV は上書き再構築されます。続行しますか？\n\n"
            f"切り抜き画像保存先: {crop_img_dir}\n"
            f"CSV保存先: {csv_path}",
        ):
            return

        source_mode = str(crop_cfg.get("source_mode", "auto")).lower()
        dataset_origin = str(crop_cfg.get("dataset_origin", self.folder.name))
        img_ext = str(crop_cfg.get("image_format", "jpg")).lstrip(".").lower()
        jpeg_quality = int(crop_cfg.get("jpeg_quality", 95))
        min_panel_width = float(crop_cfg.get("min_panel_width", 24.0))
        min_panel_height = float(crop_cfg.get("min_panel_height", 40.0))
        min_aspect_ratio = float(crop_cfg.get("min_aspect_ratio", 1.25))
        max_aspect_ratio = float(crop_cfg.get("max_aspect_ratio", 2.20))

        def run():
            try:
                if source_mode == "model":
                    self.get_model()

                if crop_img_dir.exists():
                    shutil.rmtree(crop_img_dir)
                crop_img_dir.mkdir(parents=True, exist_ok=True)

                rows = []
                excluded_count = 0
                total = len(self.images)

                for idx, image_path in enumerate(self.images, 1):
                    with Image.open(image_path) as raw_img:
                        img = raw_img.convert("RGB")
                        img_w, img_h = img.size

                        ann_file = self.ann_path(image_path)
                        if source_mode == "model":
                            boxes = self.predict_image_boxes(image_path)
                        elif source_mode == "annotations":
                            boxes = (
                                self.read_boxes(image_path, img_w, img_h)
                                if ann_file.exists()
                                else []
                            )
                        else:
                            if ann_file.exists():
                                boxes = self.read_boxes(image_path, img_w, img_h)
                            else:
                                boxes = self.predict_image_boxes(image_path)

                        boxes = sorted(boxes, key=lambda b: (b.y1, b.x1))
                        relative_from_folder = image_path.relative_to(self.folder)
                        if image_path.is_relative_to(out):
                            rel_posix = image_path.relative_to(out).as_posix()
                        else:
                            rel_posix = relative_from_folder.as_posix()

                        stem = "__".join(relative_from_folder.with_suffix("").parts)
                        digest = hashlib.sha1(rel_posix.encode("utf-8")).hexdigest()[:8]

                        panel_idx = 0
                        for box in boxes:
                            x1 = max(0.0, min(float(img_w), box.x1))
                            y1 = max(0.0, min(float(img_h), box.y1))
                            x2 = max(0.0, min(float(img_w), box.x2))
                            y2 = max(0.0, min(float(img_h), box.y2))
                            box_width = x2 - x1
                            box_height = y2 - y1
                            if box_width <= 0 or box_height <= 0:
                                continue

                            aspect_ratio = box_height / box_width

                            if box_height < min_panel_height:
                                excluded_count += 1
                                continue

                            if box_width < min_panel_width:
                                excluded_count += 1
                                continue

                            if not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
                                excluded_count += 1
                                continue

                            crop_left = max(0, min(img_w - 1, int(round(x1))))
                            crop_top = max(0, min(img_h - 1, int(round(y1))))
                            crop_right = max(crop_left + 1, min(img_w, int(round(x2))))
                            crop_bottom = max(crop_top + 1, min(img_h, int(round(y2))))

                            panel_id = f"{stem}_{digest}_panel_{panel_idx:04d}"
                            panel_idx += 1
                            panel_rel = f"images/{panel_id}.{img_ext}"
                            panel_out_path = out / panel_rel

                            cropped = img.crop(
                                (crop_left, crop_top, crop_right, crop_bottom)
                            )
                            if img_ext in ("jpg", "jpeg"):
                                cropped.save(
                                    panel_out_path, format="JPEG", quality=jpeg_quality
                                )
                            else:
                                cropped.save(panel_out_path)

                            center_x = (x1 + x2) / 2.0
                            center_y = (y1 + y2) / 2.0
                            class_name = (
                                self.classes[box.cls]
                                if box.cls < len(self.classes)
                                else str(box.cls)
                            )

                            rows.append(
                                {
                                    "dataset_origin": dataset_origin,
                                    "panel_id": panel_id,
                                    "source_image": rel_posix,
                                    "panel_image": panel_rel,
                                    "class_id": box.cls,
                                    "class_name": class_name,
                                    "confidence": (
                                        round(box.conf, 6)
                                        if box.conf is not None
                                        else ""
                                    ),
                                    "x1": round(x1, 3),
                                    "y1": round(y1, 3),
                                    "x2": round(x2, 3),
                                    "y2": round(y2, 3),
                                    "center_x": center_x,
                                    "center_y": center_y,
                                    "width": round(box_width, 3),
                                    "height": round(box_height, 3),
                                    "x_norm": round(center_x / img_w, 8),
                                    "y_norm": round(center_y / img_h, 8),
                                    "width_norm": round(box_width / img_w, 8),
                                    "height_norm": round(box_height / img_h, 8),
                                    "image_width": img_w,
                                    "image_height": img_h,
                                }
                            )

                    status_text = (
                        f"切り抜きCSV出力 {idx}/{total} "
                        f"採用={len(rows)} 除外={excluded_count}"
                    )
                    self.root.after(0, lambda text=status_text: self.status.set(text))

                csv_path.parent.mkdir(parents=True, exist_ok=True)
                with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=CROP_CSV_COLUMNS)
                    writer.writeheader()
                    writer.writerows(rows)

                def on_crop_done():
                    self.dataset_tab.set_csv_from_external(csv_path)
                    self.notebook.select(1)
                    messagebox.showinfo(
                        "切り抜きCSV完了",
                        f"出力が完了し、確認・修正タブへ読み込みました。\n"
                        f"対象画像数: {total}\n"
                        f"切り抜きパネル数: {len(rows)}\n"
                        f"除外パネル数: {excluded_count}\n"
                        f"切り抜き画像: {crop_img_dir}\n"
                        f"CSV: {csv_path}",
                    )

                self.root.after(0, on_crop_done)
            except Exception:
                error_detail = traceback.format_exc()
                print(error_detail)
                self.root.after(
                    0,
                    lambda message=error_detail: messagebox.showerror(
                        "切り抜きCSV失敗", message
                    ),
                )

        threading.Thread(target=run, daemon=True).start()

    def close(self):
        self.save()
        try:
            self.dataset_tab.save(silent=True)
        except Exception as error:
            if not messagebox.askyesno(
                "保存エラー",
                f"CSVを保存できませんでした:\n{error}\n\n保存せず終了しますか？",
            ):
                return
        try:
            self.dataset_tab._collect_all_cfg()
        except Exception:
            pass
        self.save_cfg()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    root = tk.Tk()
    App(root, args.config)
    root.mainloop()


if __name__ == "__main__":
    main()