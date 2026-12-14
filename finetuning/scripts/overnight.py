#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
太陽光パネル異常分類：全データ学習（複製対応 × cluster_disconnection/hotspot同数化 × 正常異常比率 1:4）
→ two_stage(Stage1 300ep + Stage2 100ep)＆途中保存 → 12条件動画一括作成パイプライン

主な機能:
1. CSVの全データを学習に使用（8:2分割なし）＋少数クラスの自動複製（x1, x4, x8）
2. cluster_disconnection と hotspot のデータ数を同数に揃えて学習
3. 異常:正常のサンプリング比率を 1:4 に固定して学習
4. two_stage 学習専用構成:
  - Stage 1: 画像バックボーンのみ 300 epoch 学習＆マイルストーン途中保存
  - Stage 2: 画像特徴固定（CNN固定） + 座標特徴融合ヘッド 100 epoch 学習＆マイルストーン途中保存
5. 3種類のスコア条件 × 4種類の確定閾値（計12条件）での動画一括作成＆検出サマリー比較CSV出力:
  - スコア条件: score > 0.7 のみ / score > 0.6 のみ / score >= 0.3 すべて
  - 異常確定閾値: 7, 10, 15, 20
6. --test-run オプションによる実行前パス・GPU・データ割合表示・学習1バッチ・動画数フレームの事前検証
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import re
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")  # バッチ実行時にGUIウィンドウで止まらないようにAggを使用
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from ultralytics import YOLO


# =====================================================================
# 1. パス・実験条件設定（ここを環境に合わせて編集してください）
# =====================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_CONFIG: dict[str, Any] = {
    "paths": {
        # 基準となる元データCSV（x1）。CSVの全データを学習に使用します
        "base_csv": str((SCRIPT_DIR / "../datasets/vertical/classify/v6/train/metadata/v6_dup.csv").resolve()),
        # すでに作成済みの倍率別CSVを直接使いたい場合はここに指定（空欄ならbase_csvから自動複製）
        "prebuilt_multiplier_csvs": {
            "x2": str((SCRIPT_DIR / "../datasets/vertical/classify/v6/train/metadata/v6_dup__dup_x2.csv").resolve()),
            "x4": str((SCRIPT_DIR / "../datasets/vertical/classify/v6/train/metadata/v6_dup__dup_x4.csv").resolve()),
            "x6": str((SCRIPT_DIR / "../datasets/vertical/classify/v6/train/metadata/v6_dup__dup_x6.csv").resolve()),
            "x8": str((SCRIPT_DIR / "../datasets/vertical/classify/v6/train/metadata/v6_dup__dup_x8.csv").resolve()),
            "x10": str((SCRIPT_DIR / "../datasets/vertical/classify/v6/train/metadata/v6_dup__dup_x10.csv").resolve()),
        },
        # CSV内の相対画像パスを解決する基準フォルダ
        "dataset_root": str(SCRIPT_DIR.parent.resolve()),
        # 事前学習済みYOLO分類モデル
        "pretrained_yolo_model": "yolo11n-cls.pt",
        # 動画作成時に使用する物体検出モデル (.engine または .pt)
        "det_model": str((SCRIPT_DIR / "../models/vertical/detect/v2_242526_e300.pt").resolve()),
        # トラッカー設定
        "tracker": "bytetrack.yaml",
        # 特徴量に max_similarity 等を含める場合のみ必要な分類モデル（center_x, center_yのみなら不使用）
        "similarity_model": str((SCRIPT_DIR / "../models/horizontal/classify/v3_300epoch.pt").resolve()),
        # 推論・動画作成する対象動画リスト
        "videos": [
            str((SCRIPT_DIR / "../../video/ES_2026_2_2_forTest.mp4").resolve()),
        ],
        # 全結果（学習モデル・グラフ・動画・サマリー）の出力親フォルダ
        "output_root": str((SCRIPT_DIR / "../outputs/overnight_experiment_v6_balanced_r4").resolve()),
    },
    "data": {
        "image_column": "panel_image",
        "label_column": "final_label",
        "group_column": "source_image",
        "feature_columns": ["center_x", "center_y"],
        # ラベル表記ゆれの自動統一（hot -> hotspot 等。不要なら空dict {}）
        "label_alias_map": {
            "hot": "hotspot",
        },
        "normal_label": "normal",
        # 少数クラス（4クラス分類）
        "minority_labels": ["cluster_disconnection", "hotspot", "crack"],
        # データ数を同数に揃える対象クラス
        "equalize_labels": ["cluster_disconnection", "hotspot"],
        "random_seed": 42,
    },
    "training": {
        # 学習する複製倍率リスト（x1, x4, x8）
        "multipliers": [1, 4, 8],
        # 異常:正常 のサンプリング比率リスト（4 -> 1:4 のみ）
        "normal_to_anomaly_ratios": [4],
        # 途中保存するマイルストーンエポック
        "evaluation_epochs": [1, 5, 10, 25, 50, 100, 200, 300],
        # 実行する学習方式（two_stageのみ）
        "methods": ["two_stage"],
        "image_size": 224,
        "batch_size": 128,
        "num_workers": 4,
        "allow_normal_replacement": True,
        "weight_decay": 1e-4,
        # two_stage 固有設定（Stage 1: 画像のみ300ep, Stage 2: CNN固定＋特徴量追加100ep）
        "two_stage_stage1_epochs": 300,
        "two_stage_stage2_epochs": 100,
        "two_stage_stage1_lr": 1e-4,
        "two_stage_stage2_lr": 1e-3,
        "scheduler_patience": 15,
        "scheduler_factor": 0.5,
        "min_lr": 1e-7,
        # False: 過去の学習済み重みを使わず毎回最初から学習し直す（途中再開したい場合は True または --resume）
        "resume": False,
        "resume_save_interval": 10,
    },
    "video_inference": {
        # 動画作成の対象にする倍率・比率・エポック
        "target_multipliers": [1, 4, 8],
        "target_ratios": [4],
        "target_epochs": [100],
        # 3種類のスコア条件 × 4種類の確定閾値（7, 10, 15, 20）= 計12条件
        "conditions": [
            # --- 条件群A: score > 0.7 のみ ---
            {
                "name": "score_gt07_th7",
                "description": "softmax > 0.7 のみ判定フレームに含め、異常確定閾値 = 7",
                "min_vote_confidence": 0.7,
                "compare_op": "gt",
                "strict_threshold": True,
                "confirm_threshold": 7,
            },
            {
                "name": "score_gt07_th10",
                "description": "softmax > 0.7 のみ判定フレームに含め、異常確定閾値 = 10",
                "min_vote_confidence": 0.7,
                "compare_op": "gt",
                "strict_threshold": True,
                "confirm_threshold": 10,
            },
            {
                "name": "score_gt07_th15",
                "description": "softmax > 0.7 のみ判定フレームに含め、異常確定閾値 = 15",
                "min_vote_confidence": 0.7,
                "compare_op": "gt",
                "strict_threshold": True,
                "confirm_threshold": 15,
            },
            {
                "name": "score_gt07_th20",
                "description": "softmax > 0.7 のみ判定フレームに含め、異常確定閾値 = 20",
                "min_vote_confidence": 0.7,
                "compare_op": "gt",
                "strict_threshold": True,
                "confirm_threshold": 20,
            },
            # --- 条件群B: score > 0.6 のみ ---
            {
                "name": "score_gt06_th7",
                "description": "softmax > 0.6 のみ判定フレームに含め、異常確定閾値 = 7",
                "min_vote_confidence": 0.6,
                "compare_op": "gt",
                "strict_threshold": True,
                "confirm_threshold": 7,
            },
            {
                "name": "score_gt06_th10",
                "description": "softmax > 0.6 のみ判定フレームに含め、異常確定閾値 = 10",
                "min_vote_confidence": 0.6,
                "compare_op": "gt",
                "strict_threshold": True,
                "confirm_threshold": 10,
            },
            {
                "name": "score_gt06_th15",
                "description": "softmax > 0.6 のみ判定フレームに含め、異常確定閾値 = 15",
                "min_vote_confidence": 0.6,
                "compare_op": "gt",
                "strict_threshold": True,
                "confirm_threshold": 15,
            },
            {
                "name": "score_gt06_th20",
                "description": "softmax > 0.6 のみ判定フレームに含め、異常確定閾値 = 20",
                "min_vote_confidence": 0.6,
                "compare_op": "gt",
                "strict_threshold": True,
                "confirm_threshold": 20,
            },
            # --- 条件群C: score >= 0.3 をすべて ---
            {
                "name": "score_ge03_th7",
                "description": "softmax >= 0.3 の全クラスを判定フレームに追加し、異常確定閾値 = 7",
                "min_vote_confidence": 0.3,
                "compare_op": "ge",
                "strict_threshold": True,
                "confirm_threshold": 7,
            },
            {
                "name": "score_ge03_th10",
                "description": "softmax >= 0.3 の全クラスを判定フレームに追加し、異常確定閾値 = 10",
                "min_vote_confidence": 0.3,
                "compare_op": "ge",
                "strict_threshold": True,
                "confirm_threshold": 10,
            },
            {
                "name": "score_ge03_th15",
                "description": "softmax >= 0.3 の全クラスを判定フレームに追加し、異常確定閾値 = 15",
                "min_vote_confidence": 0.3,
                "compare_op": "ge",
                "strict_threshold": True,
                "confirm_threshold": 15,
            },
            {
                "name": "score_ge03_th20",
                "description": "softmax >= 0.3 の全クラスを判定フレームに追加し、異常確定閾値 = 20",
                "min_vote_confidence": 0.3,
                "compare_op": "ge",
                "strict_threshold": True,
                "confirm_threshold": 20,
            },
        ],
        "det_conf": 0.25,
        "det_iou": 0.45,
        "classify_every": 3,
        "batch": 64,
        "neighbor_mode": "row",
        "row_tolerance": 0.3,
        "no_neighbor_value": 0.0,
        "min_crop_size": 10,
        "codec": "mp4v",
        "stale_after_frames": 300,
        "colors": {
            "normal": [0, 255, 0],
            "cluster_disconnection": [255, 0, 0],
            "hotspot": [0, 0, 255],
            "crack": [255, 255, 0],
        },
        "drawing": {
            "show_collecting_panel": False,
            "show_id": False,
            "show_majority_label": False,
            "show_vote_ratio": False,
            "show_confirmed_prefix": False,
            "line_width": 2,
            "font_scale": 0.35,
            "font_thickness": 1,
            "show_text_background": True,
        },
    },
}


# =====================================================================
# 2. 共通ユーティリティ
# =====================================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def safe_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def safe_name(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._") or "output"


def resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def normalize_label(label: str, alias_map: dict[str, str]) -> str:
    text = safe_text(label)
    if not text:
        return ""
    return alias_map.get(text, alias_map.get(text.lower(), text))


def get_device(device_arg: str | None = None) -> torch.device:
    if device_arg:
        if device_arg.lower() == "cpu" or not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(f"cuda:{device_arg.split(',')[0].strip()}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_last_linear(module: nn.Module) -> tuple[str, nn.Linear]:
    found = [(name, layer) for name, layer in module.named_modules() if isinstance(layer, nn.Linear)]
    if not found:
        raise RuntimeError("YOLO分類モデル内に nn.Linear が見つかりません")
    return found[-1]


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


def print_class_distribution(
    title: str,
    labels_array: pd.Series | np.ndarray | list[str],
    active_labels: list[str],
    normal_label: str = "normal",
) -> None:
    """クラスごとの件数・割合(%)および正常:異常の比率を分かりやすく表示する"""
    series = pd.Series(list(labels_array))
    counts = series.value_counts().reindex(active_labels, fill_value=0)
    total = int(counts.sum())

    print(f"--- {title} (合計: {total:,}件) ---")
    for lbl in active_labels:
        cnt = int(counts[lbl])
        pct = (cnt / total * 100.0) if total > 0 else 0.0
        print(f"  {lbl:<24s}: {cnt:>7,d}件 ({pct:6.2f}%)")

    normal_cnt = int(counts.get(normal_label, 0))
    anomaly_cnt = total - normal_cnt
    if anomaly_cnt > 0:
        ratio_val = normal_cnt / anomaly_cnt
        print(f"  [内訳まとめ] 異常合計={anomaly_cnt:,}件 ({anomaly_cnt/total*100:.2f}%) / "
              f"正常={normal_cnt:,}件 ({normal_cnt/total*100:.2f}%) -> 異常:正常 = 1 : {ratio_val:.2f}")


# =====================================================================
# 3. データ読み込み・クラス数統一・少数クラス複製（全データ学習用）
# =====================================================================

def load_and_clean_csv(csv_path: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSVが見つかりません: {csv_path}")

    data_cfg = cfg["data"]
    dataset_root = Path(cfg["paths"]["dataset_root"])
    img_col = data_cfg["image_column"]
    lbl_col = data_cfg["label_column"]
    grp_col = data_cfg["group_column"]
    feat_cols = list(data_cfg["feature_columns"])
    alias_map = dict(data_cfg.get("label_alias_map", {}))

    df = pd.read_csv(csv_path, low_memory=False)
    required = {img_col, lbl_col, *feat_cols}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"{csv_path.name} に必要な列がありません: {sorted(missing)}")

    work = df.copy()
    work[img_col] = work[img_col].map(safe_text)
    if grp_col in work.columns:
        work[grp_col] = work[grp_col].map(safe_text)
    work[lbl_col] = work[lbl_col].map(lambda v: normalize_label(v, alias_map))

    allowed_labels = [data_cfg["normal_label"], *data_cfg["minority_labels"]]
    work = work[
        work[lbl_col].isin(allowed_labels)
        & work[img_col].ne("")
    ].copy()

    work["_resolved_image"] = work[img_col].map(lambda v: str(resolve_path(v, dataset_root)))
    exists_mask = work["_resolved_image"].map(lambda p: Path(p).is_file())
    if not exists_mask.all():
        missing_n = int((~exists_mask).sum())
        print(f"[WARNING] {csv_path.name}: 画像ファイルが見つからない行を除外しました ({missing_n:,}件)")
        work = work[exists_mask].copy()

    for col in feat_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    bad_feat = work[feat_cols].isna().any(axis=1)
    if bad_feat.any():
        print(f"[WARNING] {csv_path.name}: 特徴量欠損行を除外しました ({int(bad_feat.sum()):,}件)")
        work = work[~bad_feat].copy()

    return work.reset_index(drop=True)


def balance_pair_classes(
    df: pd.DataFrame,
    lbl_col: str,
    equalize_labels: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """指定されたクラス同士（例: cluster_disconnection と hotspot）のデータ数を同数に揃える"""
    if not equalize_labels:
        return df.copy().reset_index(drop=True)

    counts = {lbl: int((df[lbl_col] == lbl).sum()) for lbl in equalize_labels}
    valid_counts = {lbl: c for lbl, c in counts.items() if c > 0}
    if len(valid_counts) <= 1:
        return df.copy().reset_index(drop=True)

    max_count = max(valid_counts.values())
    parts = [df]
    for idx, (lbl, cnt) in enumerate(valid_counts.items()):
        if cnt < max_count:
            need = max_count - cnt
            cls_df = df.loc[df[lbl_col] == lbl]
            sampled = cls_df.sample(n=need, replace=True, random_state=seed + idx)
            parts.append(sampled)

    return pd.concat(parts, ignore_index=True)


def duplicate_minority_rows(
    train_df: pd.DataFrame,
    multiplier: int,
    lbl_col: str,
    minority_labels: list[str],
) -> pd.DataFrame:
    if multiplier <= 1:
        return train_df.copy().reset_index(drop=True)

    target_mask = train_df[lbl_col].isin(minority_labels)
    minority_df = train_df.loc[target_mask].copy()
    if minority_df.empty:
        return train_df.copy().reset_index(drop=True)

    copies = [train_df] + [minority_df.copy() for _ in range(multiplier - 1)]
    return pd.concat(copies, ignore_index=True)


# =====================================================================
# 4. PyTorch Dataset / Sampler / Two-Stage モデルアーキテクチャ
# =====================================================================

class PanelDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        feature_columns: list[str],
        label_column: str,
        label_to_id: dict[str, int],
        image_size: int,
        is_train: bool,
    ):
        self.df = dataframe.reset_index(drop=True).copy()
        self.feature_columns = feature_columns
        self.label_column = label_column
        self.label_to_id = label_to_id
        self.image_size = image_size

        norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        if is_train:
            self.transform = transforms.Compose([
                transforms.ColorJitter(brightness=0.05, contrast=0.05),
                transforms.ToTensor(),
                norm,
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                norm,
            ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image_path = Path(row["_resolved_image"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"画像を読み込めませんでした: {image_path}")

        h, w = image.shape[:2]
        interp = cv2.INTER_AREA if max(h, w) > self.image_size else cv2.INTER_LINEAR
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=interp)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor_img = self.transform(Image.fromarray(image))

        metadata = torch.tensor(row[self.feature_columns].to_numpy(dtype=np.float32), dtype=torch.float32)
        label = torch.tensor(self.label_to_id[row[self.label_column]], dtype=torch.long)
        return tensor_img, metadata, label, str(image_path)


class AnomalyAllNormalRatioSampler(Sampler[int]):
    def __init__(
        self,
        labels: np.ndarray,
        normal_label: str,
        anomaly_labels: set[str],
        normal_to_anomaly_ratio: int,
        seed: int,
        allow_replacement: bool = True,
    ):
        self.labels = np.asarray(labels)
        self.ratio = int(normal_to_anomaly_ratio)
        self.seed = int(seed)
        self.allow_replacement = bool(allow_replacement)
        self.epoch = 0

        self.normal_indices = np.flatnonzero(self.labels == normal_label)
        self.anomaly_indices = np.flatnonzero(np.isin(self.labels, list(anomaly_labels)))
        if len(self.normal_indices) == 0 or len(self.anomaly_indices) == 0:
            raise ValueError("Trainデータに normal または異常クラスが存在しません")

        self.normal_count_per_epoch = len(self.anomaly_indices) * self.ratio
        if len(self.normal_indices) < self.normal_count_per_epoch and not self.allow_replacement:
            raise ValueError("正常データが不足しています")
        self.samples_per_epoch = len(self.anomaly_indices) + self.normal_count_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        replace = len(self.normal_indices) < self.normal_count_per_epoch
        sampled_normal = rng.choice(self.normal_indices, size=self.normal_count_per_epoch, replace=replace)
        epoch_indices = np.concatenate([self.anomaly_indices.copy(), sampled_normal])
        rng.shuffle(epoch_indices)
        return iter(epoch_indices.tolist())


class ImageFeatureExtractorHook(nn.Module):
    def __init__(self, image_model: nn.Module, target_linear: nn.Linear):
        super().__init__()
        self.image_model = image_model
        self.captured: torch.Tensor | None = None
        self.handle = target_linear.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self.captured = inputs[0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.captured = None
        _ = self.image_model(images)
        if self.captured is None:
            raise RuntimeError("分類Linear直前の画像特徴を取得できませんでした")
        return torch.flatten(self.captured, 1) if self.captured.ndim > 2 else self.captured


class TwoStageFusionModel(nn.Module):
    def __init__(self, pretrained_yolo: str, metadata_dim: int, num_classes: int, device: torch.device):
        super().__init__()
        image_model = YOLO(str(pretrained_yolo)).model.to(device)
        linear_name, old_linear = find_last_linear(image_model)
        self.image_feature_dim = old_linear.in_features
        self.linear_name = linear_name
        new_linear = nn.Linear(self.image_feature_dim, num_classes).to(device)
        nn.init.normal_(new_linear.weight, 0.0, 0.01)
        nn.init.zeros_(new_linear.bias)
        replace_module(image_model, linear_name, new_linear)
        _, target_linear = find_last_linear(image_model)

        self.extractor = ImageFeatureExtractorHook(image_model, target_linear)
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.image_feature_dim + 32, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def extract_image_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.extractor(images)

    def classify_features(self, image_features: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.cat([image_features, self.metadata_encoder(metadata)], dim=1))

    def forward(self, images: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.extract_image_features(images), metadata)


# =====================================================================
# 5. 学習・マイルストーン保存・可視化グラフ生成
# =====================================================================

def compute_classification_metrics(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def save_training_curves(history_df: pd.DataFrame, out_dir: Path, title_prefix: str) -> None:
    if history_df.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].plot(history_df["epoch"], history_df["train_loss"], label="Train")
    axes[0, 0].set_title(f"{title_prefix} Train Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    best_idx = history_df["train_macro_f1"].idxmax()
    best_ep = int(history_df.loc[best_idx, "epoch"])
    best_f1 = float(history_df.loc[best_idx, "train_macro_f1"])

    axes[0, 1].plot(history_df["epoch"], history_df["train_macro_f1"], label="Train")
    axes[0, 1].axvline(best_ep, color="red", linestyle=":", label=f"Best ep={best_ep} (F1={best_f1:.4f})")
    axes[0, 1].set_title(f"{title_prefix} Train Macro-F1")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Macro-F1")
    axes[0, 1].set_ylim(0.0, 1.05)
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    if "train_balanced_accuracy" in history_df.columns:
        axes[1, 0].plot(history_df["epoch"], history_df["train_balanced_accuracy"], label="Train")
    axes[1, 0].set_title(f"{title_prefix} Train Balanced Accuracy")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Balanced Accuracy")
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[1, 1].plot(history_df["epoch"], history_df["learning_rate"])
    axes[1, 1].set_title(f"{title_prefix} Learning Rate")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("LR")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


@dataclass
class SavedModelArtifact:
    run_id: str
    multiplier: int
    normal_to_anomaly_ratio: int
    method: str
    milestone_epoch: int
    checkpoint_path: Path
    scaler_path: Path
    checkpoint_format: str
    feature_columns: list[str]
    image_size: int
    pretrained_yolo: str
    best_train_macro_f1: float


def save_stage1_milestone_snapshot(
    budget_epoch: int,
    run_dir: Path,
    best_image_state_dict: dict[str, Any],
    best_epoch: int,
    best_score: float,
    labels: list[str],
    image_size: int,
    pretrained_yolo: str,
    linear_name: str,
    image_feature_dim: int,
    history: list[dict[str, Any]],
) -> None:
    ep_dir = run_dir / "stage1_milestones" / f"epochs{budget_epoch}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(ep_dir / "stage1_history.csv", index=False, encoding="utf-8-sig")
    save_training_curves(hist_df, ep_dir, f"Stage1 Budget {budget_epoch}ep")

    ckpt_payload = {
        "stage1_model_state_dict": best_image_state_dict,
        "pretrained_model": pretrained_yolo,
        "labels": labels,
        "image_size": image_size,
        "linear_name": linear_name,
        "image_feature_dim": image_feature_dim,
        "best_epoch": best_epoch,
        "requested_epochs": budget_epoch,
        "best_train_macro_f1": best_score,
    }
    torch.save(ckpt_payload, ep_dir / "stage1_best.pt")

    summary = {
        "stage": 1,
        "requested_epochs": budget_epoch,
        "best_epoch": best_epoch,
        "best_train_macro_f1": float(best_score),
    }
    (ep_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def save_milestone_snapshot(
    budget_epoch: int,
    run_dir: Path,
    model: nn.Module,
    best_state_dict: dict[str, Any],
    best_epoch: int,
    best_score: float,
    eval_loader: DataLoader,
    eval_df: pd.DataFrame,
    labels: list[str],
    feature_columns: list[str],
    image_size: int,
    pretrained_yolo: str,
    checkpoint_format: str,
    scaler_info: dict[str, Any],
    history: list[dict[str, Any]],
    device: torch.device,
    use_amp: bool,
    extra_ckpt_fields: dict[str, Any] | None = None,
    test_run: bool = False,
) -> dict[str, Any]:
    ep_dir = run_dir / f"epochs{budget_epoch}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    current_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state_dict)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    yt: list[int] = []
    yp: list[int] = []
    probs_all: list[list[float]] = []

    max_batches = 2 if test_run else None
    with torch.inference_mode():
        for bi, (x, m, y, _) in enumerate(eval_loader, 1):
            if max_batches and bi > max_batches:
                break
            x = x.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x, m)
                loss = criterion(logits, y)
            loss_sum += loss.item() * len(y)
            yt.extend(y.cpu().tolist())
            yp.extend(logits.argmax(1).cpu().tolist())
            probs_all.extend(torch.softmax(logits, 1).float().cpu().tolist())

    yt_arr = np.asarray(yt)
    yp_arr = np.asarray(yp)
    probs_arr = np.asarray(probs_all)
    eval_metrics = compute_classification_metrics(yt_arr, yp_arr)
    eval_metrics["loss"] = loss_sum / max(len(yt_arr), 1)

    report = classification_report(
        yt_arr,
        yp_arr,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(ep_dir / "train_classification_report.csv", encoding="utf-8-sig")

    cm = confusion_matrix(yt_arr, yp_arr, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Train Confusion Matrix (budget={budget_epoch}, best_ep={best_epoch})")
    fig.tight_layout()
    fig.savefig(ep_dir / "train_confusion_matrix.png", dpi=150)
    plt.close(fig)

    if len(yt_arr) == len(eval_df):
        pred_df = eval_df.drop(columns=["_resolved_image"], errors="ignore").copy()
        pred_df["train_true_label"] = [labels[int(v)] for v in yt_arr]
        pred_df["train_predicted_label"] = [labels[int(v)] for v in yp_arr]
        for i, lbl in enumerate(labels):
            pred_df[f"train_prob_{lbl}"] = probs_arr[:, i]
        pred_df.to_csv(ep_dir / "train_predictions.csv", index=False, encoding="utf-8-sig")

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(ep_dir / "history.csv", index=False, encoding="utf-8-sig")
    save_training_curves(hist_df, ep_dir, f"Stage2 Budget {budget_epoch}ep")

    ckpt_payload = {
        "model_state_dict": best_state_dict,
        "pretrained_model": pretrained_yolo,
        "labels": labels,
        "feature_columns": feature_columns,
        "image_size": image_size,
        "checkpoint_format": checkpoint_format,
        "scaler": scaler_info,
        "best_epoch": best_epoch,
        "requested_epochs": budget_epoch,
        "best_train_macro_f1": best_score,
    }
    if extra_ckpt_fields:
        ckpt_payload.update(extra_ckpt_fields)

    best_pt_path = ep_dir / "best.pt"
    torch.save(ckpt_payload, best_pt_path)

    per_class = {
        f"{lbl}_{m.replace('-score', '')}": float(report[lbl][m])
        for lbl in labels
        for m in ["precision", "recall", "f1-score"]
    }
    summary = {
        "requested_epochs": budget_epoch,
        "best_epoch": best_epoch,
        "best_train_macro_f1": float(best_score),
        "full_train_macro_f1": eval_metrics["macro_f1"],
        "full_train_balanced_accuracy": eval_metrics["balanced_accuracy"],
        "full_train_loss": eval_metrics["loss"],
        **per_class,
    }
    (ep_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    model.load_state_dict(current_state)
    return summary


def train_two_stage_run(
    multiplier: int,
    normal_to_anomaly_ratio: int,
    train_df: pd.DataFrame,
    scaler_info: dict[str, Any],
    labels: list[str],
    cfg: dict[str, Any],
    device: torch.device,
    test_run: bool = False,
) -> tuple[list[dict[str, Any]], list[SavedModelArtifact]]:
    tr_cfg = cfg["training"]
    data_cfg = cfg["data"]
    pretrained = cfg["paths"]["pretrained_yolo_model"]
    out_root = Path(cfg["paths"]["output_root"])

    method = "two_stage"
    ratio = int(normal_to_anomaly_ratio)
    run_id = f"x{multiplier}_r{ratio}_{method}"
    run_dir = out_root / "models" / f"x{multiplier}" / f"r{ratio}" / method
    run_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = run_dir / "feature_scaler.json"
    scaler_path.write_text(json.dumps(scaler_info, ensure_ascii=False, indent=2), encoding="utf-8")

    all_milestones = sorted(set(int(e) for e in tr_cfg["evaluation_epochs"]))
    stage1_target_epochs = 1 if test_run else int(tr_cfg["two_stage_stage1_epochs"])
    stage2_target_epochs = 1 if test_run else int(tr_cfg["two_stage_stage2_epochs"])

    stage1_milestones = [1] if test_run else [e for e in all_milestones if e <= stage1_target_epochs]
    if stage1_target_epochs not in stage1_milestones:
        stage1_milestones.append(stage1_target_epochs)

    stage2_milestones = [1] if test_run else [e for e in all_milestones if e <= stage2_target_epochs]
    if stage2_target_epochs not in stage2_milestones:
        stage2_milestones.append(stage2_target_epochs)

    max_batches = 2 if test_run else None

    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    feat_cols = list(data_cfg["feature_columns"])
    lbl_col = data_cfg["label_column"]
    img_size = int(tr_cfg["image_size"])
    batch_size = int(tr_cfg["batch_size"])
    num_workers = 0 if test_run else int(tr_cfg["num_workers"])
    use_amp = device.type == "cuda"

    seed_everything(int(data_cfg["random_seed"]) + multiplier * 100 + ratio)
    train_ds = PanelDataset(train_df, feat_cols, lbl_col, label_to_id, img_size, is_train=True)
    eval_ds = PanelDataset(train_df, feat_cols, lbl_col, label_to_id, img_size, is_train=False)
    sampler = AnomalyAllNormalRatioSampler(
        train_df[lbl_col].to_numpy(),
        normal_label=data_cfg["normal_label"],
        anomaly_labels=set(data_cfg["minority_labels"]) & set(labels),
        normal_to_anomaly_ratio=ratio,
        seed=int(data_cfg["random_seed"]) + ratio,
        allow_replacement=bool(tr_cfg["allow_normal_replacement"]),
    )

    if test_run:
        sampler.set_epoch(0)
        sampled_indices = list(iter(sampler))
        sampled_labels = train_df[lbl_col].iloc[sampled_indices].to_numpy()
        print_class_distribution(
            f"[TEST-RUN] {run_id} の 1 epoch あたり実サンプリング内訳（設定比率 1:{ratio}）",
            sampled_labels,
            labels,
            normal_label=data_cfg["normal_label"],
        )

    loader_kw = {"num_workers": num_workers, "pin_memory": use_amp}
    if num_workers > 0:
        loader_kw.update({"persistent_workers": True, "prefetch_factor": 2})

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, **loader_kw)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    model = TwoStageFusionModel(pretrained, len(feat_cols), len(labels), device).to(device)
    image_core = model.extractor.image_model
    criterion = nn.CrossEntropyLoss()
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # =================================================================
    # Stage 1: 画像バックボーンのみ 300 epoch 学習＆途中保存
    # =================================================================
    stage1_ckpt_path = run_dir / "stage1_best.pt"
    stage1_resume_path = run_dir / "stage1_resume.pt"
    resume_file = run_dir / "stage2_resume.pt"

    use_resume = bool(tr_cfg.get("resume", False)) and not test_run
    if not use_resume and not test_run:
        for old_file in (stage1_ckpt_path, stage1_resume_path, resume_file):
            if old_file.exists():
                old_file.unlink()
        print(f"[{run_id}] resume=False のため、最初から新規学習を開始します。", flush=True)

    if use_resume and stage1_ckpt_path.is_file():
        s1_data = torch.load(stage1_ckpt_path, map_location=device, weights_only=False)
        stage1_best_state = s1_data["stage1_model_state_dict"]
        image_core.load_state_dict(stage1_best_state)
        print(f"[{run_id}] Stage 1 完了済みチェックポイントを読み込みました (best_ep={s1_data.get('best_epoch')})")
    else:
        opt1 = torch.optim.AdamW(
            image_core.parameters(),
            lr=float(tr_cfg["two_stage_stage1_lr"]),
            weight_decay=float(tr_cfg["weight_decay"]),
        )
        sch1 = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt1,
            mode="max",
            factor=float(tr_cfg["scheduler_factor"]),
            patience=int(tr_cfg["scheduler_patience"]),
            min_lr=float(tr_cfg["min_lr"]),
        )
        s1_best_score = -math.inf
        s1_best_epoch = 1
        stage1_best_state = None
        s1_hist: list[dict[str, Any]] = []
        s1_start_epoch = 0

        if use_resume and stage1_resume_path.is_file():
            ck1 = torch.load(stage1_resume_path, map_location=device, weights_only=False)
            image_core.load_state_dict(ck1["image_core"])
            opt1.load_state_dict(ck1["optimizer"])
            sch1.load_state_dict(ck1["scheduler"])
            s1_hist = ck1["history"]
            s1_best_score = ck1["best_score"]
            stage1_best_state = ck1["best_state"]
            s1_best_epoch = ck1["best_epoch"]
            s1_start_epoch = ck1["epoch"]
            print(f"[{run_id} Stage1] epoch {s1_start_epoch} から再開します", flush=True)

        for ep in range(s1_start_epoch, stage1_target_epochs):
            sampler.set_epoch(ep)
            image_core.train()
            loss_sum, yt, yp = 0.0, [], []
            for bi, (imgs, _m, y, _) in enumerate(train_loader, 1):
                if max_batches and bi > max_batches:
                    break
                imgs, y = imgs.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt1.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = image_core(imgs)
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                    loss = criterion(logits, y)
                grad_scaler.scale(loss).backward()
                grad_scaler.step(opt1)
                grad_scaler.update()
                loss_sum += loss.item() * len(y)
                yt.extend(y.cpu().tolist())
                yp.extend(logits.argmax(1).detach().cpu().tolist())

            tm = compute_classification_metrics(yt, yp)
            sch1.step(tm["macro_f1"])
            cur_ep = ep + 1
            s1_hist.append({
                "epoch": cur_ep,
                "train_loss": loss_sum / max(len(yt), 1),
                "train_macro_f1": tm["macro_f1"],
                "train_balanced_accuracy": tm["balanced_accuracy"],
                "learning_rate": opt1.param_groups[0]["lr"],
            })
            if tm["macro_f1"] > s1_best_score + 1e-6 or stage1_best_state is None:
                s1_best_score = tm["macro_f1"]
                s1_best_epoch = cur_ep
                stage1_best_state = copy.deepcopy(image_core.state_dict())

            if cur_ep % 25 == 0 or cur_ep in stage1_milestones:
                print(
                    f"[{run_id} Stage1] {cur_ep:03d}/{stage1_target_epochs} "
                    f"train_F1={tm['macro_f1']:.4f} best={s1_best_score:.4f}",
                    flush=True,
                )

            if cur_ep in stage1_milestones:
                save_stage1_milestone_snapshot(
                    budget_epoch=cur_ep,
                    run_dir=run_dir,
                    best_image_state_dict=stage1_best_state,
                    best_epoch=s1_best_epoch,
                    best_score=s1_best_score,
                    labels=labels,
                    image_size=img_size,
                    pretrained_yolo=pretrained,
                    linear_name=model.linear_name,
                    image_feature_dim=model.image_feature_dim,
                    history=s1_hist,
                )

            if cur_ep % int(tr_cfg.get("resume_save_interval", 10)) == 0 or cur_ep == stage1_target_epochs:
                torch.save({
                    "image_core": image_core.state_dict(),
                    "optimizer": opt1.state_dict(),
                    "scheduler": sch1.state_dict(),
                    "history": s1_hist,
                    "best_score": s1_best_score,
                    "best_state": stage1_best_state,
                    "best_epoch": s1_best_epoch,
                    "epoch": cur_ep,
                }, stage1_resume_path)

        torch.save({
            "stage1_model_state_dict": stage1_best_state,
            "best_epoch": s1_best_epoch,
            "best_train_macro_f1": s1_best_score,
        }, stage1_ckpt_path)
        image_core.load_state_dict(stage1_best_state)
        pd.DataFrame(s1_hist).to_csv(run_dir / "stage1_history.csv", index=False, encoding="utf-8-sig")

    # =================================================================
    # Stage 2: 画像特徴固定（CNN固定） + 座標特徴融合ヘッド 100 epoch 学習＆途中保存
    # =================================================================
    for p in image_core.parameters():
        p.requires_grad = False
    image_core.eval()

    opt2 = torch.optim.AdamW(
        list(model.metadata_encoder.parameters()) + list(model.classifier.parameters()),
        lr=float(tr_cfg["two_stage_stage2_lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    sch2 = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt2,
        mode="max",
        factor=float(tr_cfg["scheduler_factor"]),
        patience=int(tr_cfg["scheduler_patience"]),
        min_lr=float(tr_cfg["min_lr"]),
    )

    history: list[dict[str, Any]] = []
    best_score = -math.inf
    best_state = None
    best_epoch = 1
    start_epoch = 0
    results_rows: list[dict[str, Any]] = []
    artifacts: list[SavedModelArtifact] = []

    if use_resume and resume_file.is_file():
        ck = torch.load(resume_file, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt2.load_state_dict(ck["optimizer"])
        sch2.load_state_dict(ck["scheduler"])
        history = ck["history"]
        best_score = ck["best_score"]
        best_state = ck["best_state"]
        best_epoch = ck["best_epoch"]
        start_epoch = ck["epoch"]
        results_rows = ck.get("results_rows", [])
        print(f"[{run_id} Stage2] epoch {start_epoch} から再開します", flush=True)

    for ep in range(start_epoch, stage2_target_epochs):
        sampler.set_epoch(stage1_target_epochs + ep)
        model.train()
        image_core.eval()
        loss_sum, yt, yp = 0.0, [], []

        for bi, (imgs, meta, y, _) in enumerate(train_loader, 1):
            if max_batches and bi > max_batches:
                break
            imgs = imgs.to(device, non_blocking=True)
            meta = meta.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt2.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(imgs, meta)
                loss = criterion(logits, y)
            grad_scaler.scale(loss).backward()
            grad_scaler.step(opt2)
            grad_scaler.update()
            loss_sum += loss.item() * len(y)
            yt.extend(y.cpu().tolist())
            yp.extend(logits.argmax(1).detach().cpu().tolist())

        tm = compute_classification_metrics(yt, yp)
        sch2.step(tm["macro_f1"])
        cur_ep = ep + 1
        history.append({
            "epoch": cur_ep,
            "train_loss": loss_sum / max(len(yt), 1),
            "train_macro_f1": tm["macro_f1"],
            "train_balanced_accuracy": tm["balanced_accuracy"],
            "learning_rate": opt2.param_groups[0]["lr"],
        })

        if tm["macro_f1"] > best_score + 1e-6 or best_state is None:
            best_score = tm["macro_f1"]
            best_epoch = cur_ep
            best_state = copy.deepcopy(model.state_dict())

        if cur_ep % 25 == 0 or cur_ep in stage2_milestones:
            print(
                f"[{run_id} Stage2] {cur_ep:03d}/{stage2_target_epochs} "
                f"train_F1={tm['macro_f1']:.4f} best={best_score:.4f}",
                flush=True,
            )

        if cur_ep in stage2_milestones:
            summary = save_milestone_snapshot(
                budget_epoch=cur_ep,
                run_dir=run_dir,
                model=model,
                best_state_dict=best_state,
                best_epoch=best_epoch,
                best_score=best_score,
                eval_loader=eval_loader,
                eval_df=train_df,
                labels=labels,
                feature_columns=feat_cols,
                image_size=img_size,
                pretrained_yolo=pretrained,
                checkpoint_format="two_stage",
                scaler_info=scaler_info,
                history=history,
                device=device,
                use_amp=use_amp,
                extra_ckpt_fields={
                    "stage1_model_state_dict": stage1_best_state,
                    "linear_name": model.linear_name,
                    "image_feature_dim": model.image_feature_dim,
                    "normal_to_anomaly_ratio": ratio,
                },
                test_run=test_run,
            )
            summary.update({
                "multiplier": f"x{multiplier}",
                "normal_to_anomaly_ratio": ratio,
                "anomaly_normal_ratio": f"1:{ratio}",
                "method": method,
                "run_id": run_id,
            })
            results_rows.append(summary)

        if cur_ep % int(tr_cfg.get("resume_save_interval", 10)) == 0 or cur_ep in stage2_milestones:
            torch.save({
                "model": model.state_dict(),
                "optimizer": opt2.state_dict(),
                "scheduler": sch2.state_dict(),
                "history": history,
                "best_score": best_score,
                "best_state": best_state,
                "best_epoch": best_epoch,
                "epoch": cur_ep,
                "results_rows": results_rows,
            }, resume_file)

    for m_ep in stage2_milestones:
        ep_ckpt = run_dir / f"epochs{m_ep}" / "best.pt"
        ep_metrics = json.loads((run_dir / f"epochs{m_ep}" / "metrics.json").read_text(encoding="utf-8"))
        artifacts.append(
            SavedModelArtifact(
                run_id=f"{run_id}_ep{m_ep}",
                multiplier=multiplier,
                normal_to_anomaly_ratio=ratio,
                method=method,
                milestone_epoch=m_ep,
                checkpoint_path=ep_ckpt,
                scaler_path=scaler_path,
                checkpoint_format="two_stage",
                feature_columns=feat_cols,
                image_size=img_size,
                pretrained_yolo=pretrained,
                best_train_macro_f1=float(ep_metrics["best_train_macro_f1"]),
            )
        )

    del model, train_loader, eval_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results_rows, artifacts


# =====================================================================
# 6. 動画推論・複数条件同時投票・描画（12条件同時処理対応）
# =====================================================================

@dataclass
class TrackedPanel:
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
class VoteState:
    history: deque[tuple[str, float, int]] = field(default_factory=deque)
    total_counts: Counter = field(default_factory=Counter)
    total_scores: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    last_seen_frame: int = -1
    confirmed_label: str | None = None
    confirmed_frame: int | None = None
    confirmed_ratio: float = 0.0

    def add_batch(self, preds: list[tuple[str, float]], frame_index: int) -> None:
        if not preds:
            return
        for lbl, score in preds:
            self.history.append((lbl, score, frame_index))
            self.total_counts[lbl] += 1
            self.total_scores[lbl] += score
        self.last_seen_frame = frame_index

    @property
    def active_frames(self) -> int:
        return len({f for _, _, f in self.history}) if self.history else 0

    def count(self, label: str) -> int:
        return int(self.total_counts.get(label, 0))

    def winner(self) -> tuple[str | None, float, int]:
        n_votes = len(self.history)
        if not self.total_counts or n_votes == 0:
            return None, 0.0, 0
        lbl = max(self.total_counts, key=lambda x: (self.total_counts[x], self.total_scores[x], x))
        return lbl, self.total_counts[lbl] / n_votes, n_votes

    def update_confirmation(self, frame_index: int, anomaly_labels: set[str], threshold_count: int) -> None:
        if self.confirmed_label is not None:
            return
        n_frames = self.active_frames
        candidates = []
        for lbl in anomaly_labels:
            cnt = self.count(lbl)
            if n_frames >= threshold_count and cnt >= threshold_count:
                ratio = cnt / max(len(self.history), 1)
                candidates.append((-cnt, -ratio, lbl, ratio))
        if candidates:
            candidates.sort()
            _, _, selected_lbl, selected_ratio = candidates[0]
            self.confirmed_label = selected_lbl
            self.confirmed_frame = frame_index
            self.confirmed_ratio = float(selected_ratio)


@dataclass
class LoadedInferenceModel:
    artifact: SavedModelArtifact
    model: nn.Module
    labels: list[str]
    feature_columns: list[str]
    image_size: int
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray


def load_inference_artifact(artifact: SavedModelArtifact, device: torch.device) -> LoadedInferenceModel:
    ck = torch.load(artifact.checkpoint_path, map_location="cpu", weights_only=False)
    scaler_info = ck.get("scaler") or json.loads(artifact.scaler_path.read_text(encoding="utf-8"))
    cols = list(scaler_info["feature_columns"])
    mean = np.asarray(scaler_info["mean"], dtype=np.float32)
    scale = np.asarray(scaler_info["scale"], dtype=np.float32)
    scale = np.where(scale == 0, 1.0, scale)

    labels = list(ck["labels"])
    pretrained = str(ck.get("pretrained_model", artifact.pretrained_yolo))
    img_size = int(ck.get("image_size", artifact.image_size))
    fmt = str(ck.get("checkpoint_format", artifact.checkpoint_format))

    if fmt == "two_stage":
        model = TwoStageFusionModel(pretrained, len(cols), len(labels), device).to(device)
    else:
        raise ValueError(f"未対応チェックポイント形式: {fmt}")

    missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=False)
    missing = [k for k in missing if "target_linear" not in k]
    unexpected = [k for k in unexpected if "target_linear" not in k]
    if missing or unexpected:
        raise RuntimeError(f"モデル復元エラー ({artifact.run_id}): missing={missing}, unexpected={unexpected}")

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return LoadedInferenceModel(artifact, model, labels, cols, img_size, mean, scale)


def extract_panels_from_frame(result, frame: np.ndarray, min_crop_size: int) -> list[TrackedPanel]:
    panels: list[TrackedPanel] = []
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return panels
    h, w = frame.shape[:2]
    xyxy = boxes.xyxy.detach().cpu().numpy()
    ids = boxes.id.detach().cpu().numpy().astype(int)
    confs = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.zeros(len(ids))
    for coords, tid, conf in zip(xyxy, ids, confs):
        x1, y1, x2, y2 = coords.astype(int)
        x1, y1 = int(np.clip(x1, 0, w - 1)), int(np.clip(y1, 0, h - 1))
        x2, y2 = int(np.clip(x2, x1 + 1, w)), int(np.clip(y2, y1 + 1, h))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or min(crop.shape[:2]) < min_crop_size:
            continue
        panels.append(
            TrackedPanel(
                track_id=int(tid),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                cx=(x1 + x2) / 2.0,
                cy=(y1 + y2) / 2.0,
                width=x2 - x1,
                height=y2 - y1,
                det_conf=float(conf),
                crop_rgb=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
            )
        )
    return panels


def assign_panel_neighbors(panels: list[TrackedPanel], mode: str, tolerance_mult: float) -> None:
    if not panels:
        return
    if mode == "global":
        groups = [sorted(range(len(panels)), key=lambda i: panels[i].cx)]
    else:
        tol = max(5.0, float(np.median([p.height for p in panels])) * tolerance_mult)
        groups: list[list[int]] = []
        means: list[float] = []
        for idx in sorted(range(len(panels)), key=lambda i: panels[i].cy):
            cands = [(abs(panels[idx].cy - m), ri) for ri, m in enumerate(means) if abs(panels[idx].cy - m) <= tol]
            if cands:
                _, ri = min(cands)
                groups[ri].append(idx)
                means[ri] = float(np.mean([panels[i].cy for i in groups[ri]]))
            else:
                groups.append([idx])
                means.append(panels[idx].cy)
        for g in groups:
            g.sort(key=lambda i: panels[i].cx)

    for g in groups:
        for pos, idx in enumerate(g):
            panels[idx].left_index = g[pos - 1] if pos > 0 else None
            panels[idx].right_index = g[pos + 1] if pos + 1 < len(g) else None


def get_panel_feature(name: str, panel: TrackedPanel, frame_w: int, frame_h: int) -> float:
    key = name.strip().lower()
    mapping = {
        "center_x": panel.cx,
        "center_y": panel.cy,
        "x": panel.cx,
        "y": panel.cy,
        "normalized_center_x": panel.cx / max(frame_w, 1),
        "normalized_center_y": panel.cy / max(frame_h, 1),
        "panel_width": float(panel.width),
        "panel_height": float(panel.height),
        "left_similarity": panel.left_similarity,
        "right_similarity": panel.right_similarity,
        "max_similarity": max(panel.left_similarity, panel.right_similarity),
        "max_neighbor_similarity": max(panel.left_similarity, panel.right_similarity),
    }
    if key not in mapping:
        raise KeyError(f"未対応の特徴量名です: {name!r}")
    return float(mapping[key])


def make_image_tensor_batch(panels: list[TrackedPanel], img_size: int, device: torch.device) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    tensors = []
    for p in panels:
        h, w = p.crop_rgb.shape[:2]
        interp = cv2.INTER_AREA if max(h, w) > img_size else cv2.INTER_LINEAR
        resized = cv2.resize(p.crop_rgb, (img_size, img_size), interpolation=interp)
        t = torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1))).float().div_(255.0)
        tensors.append((t - mean) / std)
    return torch.stack(tensors).to(device, non_blocking=True)


def run_multi_model_video_inference(
    video_path: Path,
    artifacts: list[SavedModelArtifact],
    cfg: dict[str, Any],
    device: torch.device,
    device_text: str,
    test_run: bool = False,
) -> list[dict[str, Any]]:
    vid_cfg = cfg["video_inference"]
    data_cfg = cfg["data"]
    out_root = Path(cfg["paths"]["output_root"])
    det_path = Path(cfg["paths"]["det_model"])
    tracker = str(cfg["paths"]["tracker"])

    conditions = list(vid_cfg["conditions"])
    anomaly_labels = set(data_cfg["minority_labels"])
    colors = {k: tuple(int(c) for c in v) for k, v in vid_cfg["colors"].items()}
    drawing = vid_cfg["drawing"]

    loaded_models = [load_inference_artifact(art, device) for art in artifacts]
    if not loaded_models:
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = YOLO(str(det_path))
    classify_every = int(vid_cfg["classify_every"])
    batch_size = int(vid_cfg["batch"])
    stale_after = int(vid_cfg["stale_after_frames"])
    max_frames = 10 if test_run else 0

    states: dict[tuple[str, str], dict[int, VoteState]] = {
        (m.artifact.run_id, cond["name"]): {}
        for m in loaded_models
        for cond in conditions
    }
    archived_confirmed: dict[tuple[str, str], dict[int, VoteState]] = {
        (m.artifact.run_id, cond["name"]): {}
        for m in loaded_models
        for cond in conditions
    }
    frame_boxes: list[list[tuple[int, int, int, int, int]]] = []

    frame_idx = 0
    t0 = time.perf_counter()

    # --- Pass 1: 物体検出・トラッキング & 全モデル・全条件の一括推論・投票 ---
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames > 0 and frame_idx >= max_frames):
                break

            results = detector.track(
                source=frame,
                persist=True,
                tracker=tracker,
                conf=float(vid_cfg["det_conf"]),
                iou=float(vid_cfg["det_iou"]),
                device=device_text,
                verbose=False,
            )
            panels = extract_panels_from_frame(results[0], frame, int(vid_cfg["min_crop_size"])) if results else []
            assign_panel_neighbors(panels, str(vid_cfg["neighbor_mode"]), float(vid_cfg["row_tolerance"]))
            frame_boxes.append([(p.track_id, p.x1, p.y1, p.x2, p.y2) for p in panels])

            if panels and (frame_idx % classify_every == 0):
                for m in loaded_models:
                    raw_meta = np.asarray(
                        [[get_panel_feature(c, p, width, height) for c in m.feature_columns] for p in panels],
                        dtype=np.float32,
                    )
                    meta_tensor = torch.from_numpy(((raw_meta - m.scaler_mean) / m.scaler_scale).astype(np.float32)).to(device)

                    probs_list: list[np.ndarray] = []
                    with torch.inference_mode():
                        for start in range(0, len(panels), batch_size):
                            end = min(start + batch_size, len(panels))
                            img_batch = make_image_tensor_batch(panels[start:end], m.image_size, device)
                            feats = m.model.extract_image_features(img_batch)
                            logits = m.model.classify_features(feats, meta_tensor[start:end])
                            probs_list.append(torch.softmax(logits, 1).cpu().numpy())
                    probs_all = np.concatenate(probs_list, axis=0)

                    for cond in conditions:
                        c_name = cond["name"]
                        min_conf = float(cond["min_vote_confidence"])
                        compare_op = str(cond.get("compare_op", "ge")).lower()
                        strict_th = bool(cond.get("strict_threshold", True))
                        confirm_th = int(cond["confirm_threshold"])
                        st_map = states[(m.artifact.run_id, c_name)]
                        arc_map = archived_confirmed[(m.artifact.run_id, c_name)]

                        for p, prob_row in zip(panels, probs_all):
                            sorted_idx = np.argsort(prob_row)[::-1]
                            if compare_op == "gt":
                                preds = [
                                    (m.labels[int(idx)], float(prob_row[idx]))
                                    for idx in sorted_idx
                                    if float(prob_row[idx]) > min_conf
                                ]
                            else:
                                preds = [
                                    (m.labels[int(idx)], float(prob_row[idx]))
                                    for idx in sorted_idx
                                    if float(prob_row[idx]) >= min_conf
                                ]

                            if not preds and not strict_th:
                                top_i = int(sorted_idx[0])
                                preds = [(m.labels[top_i], float(prob_row[top_i]))]

                            st = st_map.setdefault(p.track_id, VoteState())
                            st.add_batch(preds, frame_idx)
                            st.update_confirmation(frame_idx, anomaly_labels, confirm_th)
                            if st.confirmed_label is not None:
                                arc_map[p.track_id] = st

            if stale_after > 0:
                visible_ids = {p.track_id for p in panels}
                for key, st_map in states.items():
                    for tid in list(st_map):
                        if tid not in visible_ids and (frame_idx - st_map[tid].last_seen_frame) > stale_after:
                            if st_map[tid].confirmed_label is not None:
                                archived_confirmed[key][tid] = st_map[tid]
                            del st_map[tid]

            frame_idx += 1
            if frame_idx % 200 == 0:
                print(f"[Video {video_path.name} Pass 1/2] {frame_idx} frames processed...", flush=True)
    finally:
        cap.release()

    for key, st_map in states.items():
        for tid, st in st_map.items():
            archived_confirmed[key][tid] = st

    # --- Pass 2: 確定した異常ラベルを動画冒頭から遡及描画してMP4保存（チャンク分割で安全に出力） ---
    video_out_dir = out_root / "videos" / safe_name(video_path.stem)
    video_out_dir.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*str(vid_cfg["codec"]))

    total_written = 0
    model_chunk_size = 8  # 同時オープンVideoWriter数を最大 8 * len(conditions) に制限
    for chunk_start in range(0, len(loaded_models), model_chunk_size):
        model_chunk = loaded_models[chunk_start:chunk_start + model_chunk_size]
        writers: dict[tuple[str, str], cv2.VideoWriter] = {}
        cap_draw = cv2.VideoCapture(str(video_path))
        try:
            for m in model_chunk:
                for cond in conditions:
                    out_mp4 = video_out_dir / f"{m.artifact.run_id}__{cond['name']}.mp4"
                    w_obj = cv2.VideoWriter(str(out_mp4), fourcc, fps, (width, height))
                    if not w_obj.isOpened():
                        raise RuntimeError(f"VideoWriterを開けません: {out_mp4}")
                    writers[(m.artifact.run_id, cond["name"])] = w_obj

            for draw_idx in range(frame_idx):
                ok, frame = cap_draw.read()
                if not ok:
                    break
                boxes_in_frame = frame_boxes[draw_idx]

                for m in model_chunk:
                    for cond in conditions:
                        key = (m.artifact.run_id, cond["name"])
                        st_all = archived_confirmed[key]
                        canvas = frame.copy()

                        for tid, x1, y1, x2, y2 in boxes_in_frame:
                            st = st_all.get(tid)
                            if st is None:
                                continue

                            if st.confirmed_label in anomaly_labels:
                                disp_lbl = f"confirmed_{st.confirmed_label}"
                                color = colors.get(st.confirmed_label, (0, 0, 255))
                                ratio, vcnt = st.confirmed_ratio, len(st.history)
                            else:
                                maj_lbl, ratio, vcnt = st.winner()
                                if maj_lbl is None:
                                    if not drawing.get("show_collecting_panel", False):
                                        continue
                                    disp_lbl = "collecting"
                                    color = (0, 255, 255)
                                else:
                                    disp_lbl = maj_lbl
                                    color = colors.get(maj_lbl, (0, 255, 0))

                            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, int(drawing["line_width"]))
                            text_parts = []
                            if drawing.get("show_id", False):
                                text_parts.append(f"ID:{tid}")
                            if drawing.get("show_majority_label", False):
                                text_parts.append(disp_lbl)
                            if drawing.get("show_vote_ratio", False):
                                text_parts.append(f"{ratio:.2f}({vcnt})")
                            if text_parts:
                                txt = " ".join(text_parts)
                                font = cv2.FONT_HERSHEY_SIMPLEX
                                sc = float(drawing["font_scale"])
                                th = int(drawing["font_thickness"])
                                (tw, th_px), base_px = cv2.getTextSize(txt, font, sc, th)
                                tx, ty = x1, max(th_px + 4, y1 - 3)
                                if drawing.get("show_text_background", True):
                                    cv2.rectangle(canvas, (tx, ty - th_px - 4), (min(width - 1, tx + tw + 4), ty + base_px), (0, 0, 0), -1)
                                cv2.putText(canvas, txt, (tx + 2, ty - 2), font, sc, color, th, cv2.LINE_AA)

                        writers[key].write(canvas)
            total_written += len(writers)
        finally:
            cap_draw.release()
            for w_obj in writers.values():
                w_obj.release()

    elapsed = time.perf_counter() - t0
    print(f"[Video {video_path.name}] 全 {total_written} 本の動画出力完了 ({elapsed:.1f}秒)", flush=True)

    summary_rows: list[dict[str, Any]] = []
    for m in loaded_models:
        for cond in conditions:
            key = (m.artifact.run_id, cond["name"])
            st_all = archived_confirmed[key]
            confirmed_counts = Counter(
                st.confirmed_label for st in st_all.values() if st.confirmed_label in anomaly_labels
            )
            confirm_frames = [
                st.confirmed_frame for st in st_all.values()
                if st.confirmed_label in anomaly_labels and st.confirmed_frame is not None
            ]
            row = {
                "video": video_path.name,
                "run_id": m.artifact.run_id,
                "multiplier": f"x{m.artifact.multiplier}",
                "normal_to_anomaly_ratio": m.artifact.normal_to_anomaly_ratio,
                "anomaly_normal_ratio": f"1:{m.artifact.normal_to_anomaly_ratio}",
                "method": m.artifact.method,
                "epoch": m.artifact.milestone_epoch,
                "condition": cond["name"],
                "compare_op": cond.get("compare_op", "ge"),
                "min_vote_confidence": cond["min_vote_confidence"],
                "confirm_threshold": cond["confirm_threshold"],
                "total_tracked_panels": len(st_all),
                "total_confirmed_anomalies": sum(confirmed_counts.values()),
                "confirmed_hotspot": confirmed_counts.get("hotspot", 0),
                "confirmed_cluster_disconnection": confirmed_counts.get("cluster_disconnection", 0),
                "confirmed_crack": confirmed_counts.get("crack", 0),
                "mean_confirm_frame": round(float(np.mean(confirm_frames)), 1) if confirm_frames else None,
                "output_video": str(video_out_dir / f"{m.artifact.run_id}__{cond['name']}.mp4"),
            }
            summary_rows.append(row)

    return summary_rows


# =====================================================================
# 7. 事前テストラン（パス・データ・GPUメモリ・動画フレームの健全性チェック）
# =====================================================================

def run_preflight_checks(cfg: dict[str, Any], device: torch.device) -> None:
    print("=" * 80)
    print("事前チェック（ドライラン検証）を開始します...")
    print("=" * 80)

    paths = cfg["paths"]
    base_csv = Path(paths["base_csv"])
    dataset_root = Path(paths["dataset_root"])
    det_model = Path(paths["det_model"])
    out_root = Path(paths["output_root"])

    if not base_csv.is_file():
        raise FileNotFoundError(f"[NG] 学習用元CSVが見つかりません: {base_csv}")
    print(f"[OK] 学習用元CSV: {base_csv}")

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"[NG] dataset_root フォルダが見つかりません: {dataset_root}")
    print(f"[OK] dataset_root: {dataset_root}")

    for mult_key, custom_csv in paths.get("prebuilt_multiplier_csvs", {}).items():
        if custom_csv and not Path(custom_csv).is_file():
            raise FileNotFoundError(f"[NG] 指定された倍率CSV ({mult_key}) が見つかりません: {custom_csv}")
        if custom_csv:
            print(f"[OK] 倍率CSV ({mult_key}): {custom_csv}")

    if not det_model.is_file():
        raise FileNotFoundError(f"[NG] 物体検出モデルが見つかりません: {det_model}")
    print(f"[OK] 物体検出モデル: {det_model}")

    videos = [Path(v) for v in paths.get("videos", [])]
    if not videos:
        raise ValueError("[NG] 動画パス (paths.videos) が1つも指定されていません")
    for vp in videos:
        if not vp.is_file():
            raise FileNotFoundError(f"[NG] 対象動画が見つかりません: {vp}")
        print(f"[OK] 対象動画: {vp}")

    out_root.mkdir(parents=True, exist_ok=True)
    probe_file = out_root / ".write_test"
    probe_file.write_text("ok", encoding="utf-8")
    probe_file.unlink()
    print(f"[OK] 出力先書き込み権限: {out_root}")
    print(f"[OK] 使用デバイス: {device}")


# =====================================================================
# 8. メインオーケストレーション
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="全データ学習(two_stage 300ep+100ep × 比率1:4)＆12条件動画一括作成パイプライン")
    parser.add_argument("--config", type=Path, default=None, help="外部JSON設定ファイル（省略時は内蔵DEFAULT_CONFIGを使用）")
    parser.add_argument("--write-config", type=Path, default=None, help="現在の設定をJSONファイルに書き出して終了")
    parser.add_argument("--test-run", action="store_true", help="全パス確認＋データ割合表示＋1バッチ学習＋10フレーム動画出力のテストランを実行")
    parser.add_argument("--resume", action="store_true", help="前回の途中保存チェックポイントから学習を再開する（省略時は毎回最初から学習）")
    parser.add_argument("--skip-train", action="store_true", help="学習をスキップして既存モデルから動画作成のみ実行")
    parser.add_argument("--skip-video", action="store_true", help="動画作成をスキップして学習のみ実行")
    parser.add_argument("--device", default=None, help="GPUデバイス番号（例: 0）または cpu")
    args = parser.parse_args()

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config is not None:
        user_cfg = json.loads(args.config.read_text(encoding="utf-8"))
        for section, values in user_cfg.items():
            if isinstance(values, dict) and section in cfg:
                cfg[section].update(values)
            else:
                cfg[section] = values

    if args.resume:
        cfg["training"]["resume"] = True

    if args.write_config is not None:
        args.write_config.parent.mkdir(parents=True, exist_ok=True)
        args.write_config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"設定ファイルを保存しました: {args.write_config}")
        return

    device = get_device(args.device)
    device_text = args.device if args.device else ("0" if device.type == "cuda" else "cpu")

    # 1. 事前パス・環境チェック
    run_preflight_checks(cfg, device)

    out_root = Path(cfg["paths"]["output_root"])
    (out_root / "used_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. データ読み込み（分割なし・CSV全データを学習に使用）
    data_cfg = cfg["data"]
    lbl_col = data_cfg["label_column"]
    feat_cols = list(data_cfg["feature_columns"])
    equalize_labels = list(data_cfg.get("equalize_labels", ["cluster_disconnection", "hotspot"]))
    seed = int(data_cfg["random_seed"])

    raw_base_df = load_and_clean_csv(Path(cfg["paths"]["base_csv"]), cfg)
    candidate_labels = [data_cfg["normal_label"], *data_cfg["minority_labels"]]
    active_labels = [lbl for lbl in candidate_labels if (raw_base_df[lbl_col] == lbl).sum() > 0]
    print(f"\n採用クラス一覧 ({len(active_labels)}クラス): {active_labels}")
    print_class_distribution("元CSV（x1・同数化前）クラス内訳", raw_base_df[lbl_col], active_labels, data_cfg["normal_label"])

    # cluster_disconnection と hotspot のデータ数を同数に揃える
    base_train_df = balance_pair_classes(raw_base_df, lbl_col, equalize_labels, seed=seed)
    print_class_distribution(
        f"x1基準データ（{equalize_labels} 同数化後）クラス内訳",
        base_train_df[lbl_col],
        active_labels,
        data_cfg["normal_label"],
    )

    # スケーラーは全学習データでfit
    scaler = StandardScaler().fit(base_train_df[feat_cols].to_numpy(dtype=np.float32))
    scaler_info = {
        "feature_columns": feat_cols,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }

    # 3. 倍率 × 正常異常比率ごとの two_stage 学習（Stage1 300ep + Stage2 100ep＆マイルストーン途中保存）
    tr_cfg = cfg["training"]
    multipliers = [int(m) for m in tr_cfg["multipliers"]]
    raw_ratios = tr_cfg.get("normal_to_anomaly_ratios") or [tr_cfg.get("normal_to_anomaly_ratio", 4)]
    ratios = [int(r) for r in raw_ratios]
    methods = list(tr_cfg["methods"])
    prebuilt_map = cfg["paths"].get("prebuilt_multiplier_csvs", {})

    all_train_metrics: list[dict[str, Any]] = []
    all_artifacts: list[SavedModelArtifact] = []

    if not args.skip_train:
        for mult in multipliers:
            prebuilt_path_str = prebuilt_map.get(f"x{mult}")
            if prebuilt_path_str:
                mult_train_df = load_and_clean_csv(Path(prebuilt_path_str), cfg)
                mult_train_df = balance_pair_classes(mult_train_df, lbl_col, equalize_labels, seed=seed + mult)
            else:
                mult_train_df = duplicate_minority_rows(
                    base_train_df,
                    multiplier=mult,
                    lbl_col=lbl_col,
                    minority_labels=[l for l in data_cfg["minority_labels"] if l in active_labels],
                )

            mult_train_df.loc[:, feat_cols] = scaler.transform(mult_train_df[feat_cols].to_numpy(dtype=np.float32))

            for ratio in ratios:
                print(f"\n{'='*80}\n[倍率 x{mult} | 異常:正常 = 1:{ratio}] 全データTrain件数={len(mult_train_df):,}")
                print_class_distribution(
                    f"倍率 x{mult} 学習データプールのクラス割合",
                    mult_train_df[lbl_col],
                    active_labels,
                    data_cfg["normal_label"],
                )
                print("=" * 80, flush=True)

                for method in methods:
                    if method != "two_stage":
                        raise ValueError(f"このスクリプトは two_stage 専用です（指定値: {method}）")

                    rows, arts = train_two_stage_run(
                        multiplier=mult,
                        normal_to_anomaly_ratio=ratio,
                        train_df=mult_train_df,
                        scaler_info=scaler_info,
                        labels=active_labels,
                        cfg=cfg,
                        device=device,
                        test_run=args.test_run,
                    )
                    all_train_metrics.extend(rows)
                    all_artifacts.extend(arts)
                    pd.DataFrame(all_train_metrics).to_csv(
                        out_root / "training_comparison_summary.csv", index=False, encoding="utf-8-sig"
                    )
    else:
        for mult in multipliers:
            for ratio in ratios:
                method = "two_stage"
                run_dir = out_root / "models" / f"x{mult}" / f"r{ratio}" / method
                scaler_path = run_dir / "feature_scaler.json"
                for m_ep in tr_cfg["evaluation_epochs"]:
                    ep_ckpt = run_dir / f"epochs{m_ep}" / "best.pt"
                    if ep_ckpt.is_file():
                        ep_metrics = json.loads((run_dir / f"epochs{m_ep}" / "metrics.json").read_text(encoding="utf-8"))
                        all_artifacts.append(
                            SavedModelArtifact(
                                run_id=f"x{mult}_r{ratio}_{method}_ep{m_ep}",
                                multiplier=mult,
                                normal_to_anomaly_ratio=ratio,
                                method=method,
                                milestone_epoch=int(m_ep),
                                checkpoint_path=ep_ckpt,
                                scaler_path=scaler_path,
                                checkpoint_format="two_stage",
                                feature_columns=feat_cols,
                                image_size=int(tr_cfg["image_size"]),
                                pretrained_yolo=cfg["paths"]["pretrained_yolo_model"],
                                best_train_macro_f1=float(ep_metrics.get("best_train_macro_f1", 0.0)),
                            )
                        )

    # 4. 指定倍率・比率・エポックのモデルで動画一括作成（12条件）
    if not args.skip_video:
        vid_cfg = cfg["video_inference"]
        target_mults = set(int(x) for x in vid_cfg["target_multipliers"])
        target_ratios = set(int(x) for x in vid_cfg.get("target_ratios", ratios))
        target_eps = [1] if args.test_run else [int(x) for x in vid_cfg["target_epochs"]]

        video_target_artifacts = [
            art for art in all_artifacts
            if (
                art.multiplier in target_mults
                and art.normal_to_anomaly_ratio in target_ratios
                and art.milestone_epoch in target_eps
            )
        ]

        print(f"\n{'='*80}")
        print(f"動画作成対象モデル数: {len(video_target_artifacts)} モデル × {len(vid_cfg['conditions'])} 条件")
        for art in video_target_artifacts:
            print(f"  - {art.run_id} (1:{art.normal_to_anomaly_ratio}, train_macro_f1={art.best_train_macro_f1:.4f})")
        print("=" * 80, flush=True)

        all_video_summaries: list[dict[str, Any]] = []
        for vp in cfg["paths"]["videos"]:
            v_rows = run_multi_model_video_inference(
                video_path=Path(vp),
                artifacts=video_target_artifacts,
                cfg=cfg,
                device=device,
                device_text=device_text,
                test_run=args.test_run,
            )
            all_video_summaries.extend(v_rows)
            pd.DataFrame(all_video_summaries).to_csv(
                out_root / "video_evaluation_summary.csv", index=False, encoding="utf-8-sig"
            )

    if args.test_run:
        print("\n" + "=" * 80)
        print("テストラン（--test-run）が正常に完了しました！すべてのパス・データ割合・学習・動画出力に問題ありません。")
        print("=" * 80)
    else:
        print("\n" + "=" * 80)
        print("すべての学習および動画作成パイプラインが正常に完了しました！")
        print(f"結果保存先: {out_root}")
        print("=" * 80)


if __name__ == "__main__":
    main()