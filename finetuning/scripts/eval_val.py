#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
太陽光パネル異常分類：全学習条件モデル一括評価・比較パイプライン（v6/val用）

主な機能:
1. output_root/models 配下の全条件（複製倍率 × 正常異常比率 × マイルストーンエポック）を自動検出
2. v6/val/metadata/v6.csv を用いて全モデルを一括推論（学習時のScaler・クラス定義をモデルごとに厳密適用）
3. 以下の2軸で全条件の精度を比較・CSV出力:
   - 標準推論（argmax）での全体指標（Macro-F1, Balanced Accuracy, Accuracy, Loss）＋クラス別 Precision/Recall/F1
   - 動画推論と同じスコア閾値条件（argmax, score > 0.7, score > 0.6, score >= 0.3）ごとの異常検知性能比較
4. 学習時スコアとの乖離（過学習チェック）およびエポック推移グラフ・ヒートマップ・混同行列の自動出力
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from ultralytics import YOLO


# =====================================================================
# 1. デフォルトパス・評価条件設定
# =====================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_EVAL_CONFIG: dict[str, Any] = {
    "paths": {
        # 評価用メタデータCSV（v6/val）
        "val_csv": str((SCRIPT_DIR / "../datasets/vertical/classify/v6/val/metadata/v6.csv").resolve()),
        # CSV内の相対画像パスを解決する基準フォルダ
        "dataset_root": str(SCRIPT_DIR.parent.resolve()),
        # 学習済みモデルが保存されている親ディレクトリ
        "models_root": str((SCRIPT_DIR / "../outputs/overnight_experiment_v6_fulltrain/models").resolve()),
        # 事前学習済みYOLOモデル（チェックポイント内に記録がない場合のフォールバック）
        "pretrained_yolo_model": "yolo11n-cls.pt",
        # 評価結果の出力先ディレクトリ
        "output_dir": str((SCRIPT_DIR / "../outputs/overnight_experiment_v6_fulltrain/val_evaluation").resolve()),
    },
    "data": {
        "image_column": "panel_image",
        "label_column": "final_label",
        "group_column": "source_image",
        "feature_columns": ["center_x", "center_y"],
        "label_alias_map": {
            "hot": "hotspot",
        },
        "normal_label": "normal",
        "minority_labels": ["cluster_disconnection", "hotspot", "crack"],
    },
    "evaluation": {
        "batch_size": 256,
        "num_workers": 4,
        # 絞り込みたい場合はリスト指定（None の場合は存在する全モデルを自動評価）
        "filter_multipliers": None,  # 例: [1, 4, 8]
        "filter_ratios": None,       # 例: [4, 6, 8, 10]
        "filter_epochs": None,       # 例: [100, 200, 300]
        # 全モデル分の混同行列PNGと予測CSVを保存するか（Falseの場合は上位15モデルのみ個別保存）
        "save_all_model_artifacts": True,
        "top_k_detailed": 15,
        # 動画推論条件に対応したスコア閾値比較ルール
        "score_conditions": [
            {
                "name": "argmax_no_threshold",
                "description": "標準推論（最大確率クラスをそのまま採用）",
                "mode": "argmax",
                "threshold": 0.0,
                "compare_op": "ge",
            },
            {
                "name": "score_gt07",
                "description": "異常クラスの softmax > 0.7 の場合のみ異常判定（未満は normal 扱い）",
                "mode": "anomaly_threshold",
                "threshold": 0.7,
                "compare_op": "gt",
            },
            {
                "name": "score_gt06",
                "description": "異常クラスの softmax > 0.6 の場合のみ異常判定（未満は normal 扱い）",
                "mode": "anomaly_threshold",
                "threshold": 0.6,
                "compare_op": "gt",
            },
            {
                "name": "score_ge03",
                "description": "異常クラスの softmax >= 0.3 の場合のみ異常判定（未満は normal 扱い）",
                "mode": "anomaly_threshold",
                "threshold": 0.3,
                "compare_op": "ge",
            },
        ],
    },
}


# =====================================================================
# 2. ユーティリティ・モデル定義（学習コードと完全一致）
# =====================================================================

def safe_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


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
# 3. 評価用データ読み込み & Dataset
# =====================================================================

def load_val_csv(csv_path: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(f"評価用CSVが見つかりません: {csv_path}")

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
    before_n = len(work)
    work = work[work[lbl_col].isin(allowed_labels) & work[img_col].ne("")].copy()
    if len(work) < before_n:
        print(f"[INFO] 対象外ラベルまたは空パス行を除外: {before_n - len(work):,}件")

    work["_resolved_image"] = work[img_col].map(lambda v: str(resolve_path(v, dataset_root)))
    exists_mask = work["_resolved_image"].map(lambda p: Path(p).is_file())
    if not exists_mask.all():
        missing_n = int((~exists_mask).sum())
        print(f"[WARNING] 画像ファイルが存在しない行を除外しました: {missing_n:,}件")
        work = work[exists_mask].copy()

    for col in feat_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    bad_feat = work[feat_cols].isna().any(axis=1)
    if bad_feat.any():
        print(f"[WARNING] 特徴量欠損行を除外しました: {int(bad_feat.sum()):,}件")
        work = work[~bad_feat].copy()

    return work.reset_index(drop=True)


class ValPanelDataset(Dataset):
    """スケーリング前の生メタデータと正規化済み画像テンソルを返すDataset"""

    def __init__(self, dataframe: pd.DataFrame, feature_columns: list[str], image_size: int):
        self.df = dataframe.reset_index(drop=True)
        self.image_paths = self.df["_resolved_image"].tolist()
        self.raw_features = self.df[feature_columns].to_numpy(dtype=np.float32)
        self.image_size = int(image_size)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        image_path = self.image_paths[index]
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"画像を読み込めませんでした: {image_path}")

        h, w = image.shape[:2]
        interp = cv2.INTER_AREA if max(h, w) > self.image_size else cv2.INTER_LINEAR
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=interp)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor_img = self.transform(Image.fromarray(image))
        raw_meta = torch.from_numpy(self.raw_features[index])
        return tensor_img, raw_meta


# =====================================================================
# 4. 学習済みモデル探索
# =====================================================================

def discover_checkpoints(models_root: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    if not models_root.is_dir():
        raise FileNotFoundError(f"モデルディレクトリが見つかりません: {models_root}")

    ev_cfg = cfg["evaluation"]
    f_mults = set(int(x) for x in ev_cfg["filter_multipliers"]) if ev_cfg.get("filter_multipliers") else None
    f_ratios = set(int(x) for x in ev_cfg["filter_ratios"]) if ev_cfg.get("filter_ratios") else None
    f_epochs = set(int(x) for x in ev_cfg["filter_epochs"]) if ev_cfg.get("filter_epochs") else None

    entries: list[dict[str, Any]] = []
    # 想定パス: models/x{mult}/r{ratio}/two_stage/epochs{ep}/best.pt
    for ckpt_path in sorted(models_root.glob("x*/r*/*/epochs*/best.pt")):
        ep_dir = ckpt_path.parent
        method_dir = ep_dir.parent
        ratio_dir = method_dir.parent
        mult_dir = ratio_dir.parent

        m_mult = re.fullmatch(r"x(\d+)", mult_dir.name)
        m_ratio = re.fullmatch(r"r(\d+)", ratio_dir.name)
        m_ep = re.fullmatch(r"epochs(\d+)", ep_dir.name)
        if not (m_mult and m_ratio and m_ep):
            continue

        mult = int(m_mult.group(1))
        ratio = int(m_ratio.group(1))
        epoch = int(m_ep.group(1))
        method = method_dir.name

        if f_mults is not None and mult not in f_mults:
            continue
        if f_ratios is not None and ratio not in f_ratios:
            continue
        if f_epochs is not None and epoch not in f_epochs:
            continue

        train_metrics: dict[str, Any] = {}
        metrics_json = ep_dir / "metrics.json"
        if metrics_json.is_file():
            train_metrics = json.loads(metrics_json.read_text(encoding="utf-8"))

        entries.append({
            "run_id": f"x{mult}_r{ratio}_{method}_ep{epoch}",
            "multiplier": mult,
            "multiplier_str": f"x{mult}",
            "normal_to_anomaly_ratio": ratio,
            "anomaly_normal_ratio": f"1:{ratio}",
            "method": method,
            "epoch": epoch,
            "checkpoint_path": ckpt_path,
            "scaler_path": method_dir / "feature_scaler.json",
            "train_metrics": train_metrics,
        })

    entries.sort(key=lambda d: (d["multiplier"], d["normal_to_anomaly_ratio"], d["epoch"]))
    return entries


# =====================================================================
# 5. スコア条件適用・指標計算・グラフ描画
# =====================================================================

def apply_score_condition(
    probs: np.ndarray,
    labels: list[str],
    normal_label: str,
    anomaly_labels: set[str],
    cond: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """
    確率行列 probs (N, C) に対して指定のスコア条件を適用し、
    予測クラスID配列 y_pred (N,) と 条件成立フラグ配列 triggered (N,) を返す。
    """
    mode = cond["mode"]
    if mode == "argmax":
        y_pred = probs.argmax(axis=1)
        triggered = np.ones(len(probs), dtype=bool)
        return y_pred, triggered

    normal_id = labels.index(normal_label)
    anomaly_ids = [i for i, lbl in enumerate(labels) if lbl in anomaly_labels]
    threshold = float(cond["threshold"])
    compare_op = str(cond.get("compare_op", "ge")).lower()

    y_pred = np.full(len(probs), normal_id, dtype=np.int64)
    triggered = np.zeros(len(probs), dtype=bool)

    if not anomaly_ids:
        return y_pred, triggered

    anom_probs = probs[:, anomaly_ids]
    best_anom_local = anom_probs.argmax(axis=1)
    best_anom_score = anom_probs[np.arange(len(probs)), best_anom_local]
    best_anom_global = np.asarray([anomaly_ids[i] for i in best_anom_local], dtype=np.int64)

    if compare_op == "gt":
        mask = best_anom_score > threshold
    else:
        mask = best_anom_score >= threshold

    y_pred[mask] = best_anom_global[mask]
    triggered[mask] = True
    return y_pred, triggered


def compute_binary_anomaly_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normal_id: int,
) -> dict[str, float]:
    """normal vs 異常全体（2値）の Precision / Recall / F1 を計算"""
    true_anom = (y_true != normal_id).astype(int)
    pred_anom = (y_pred != normal_id).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        true_anom, pred_anom, average="binary", zero_division=0
    )
    return {
        "anomaly_binary_precision": float(p),
        "anomaly_binary_recall": float(r),
        "anomaly_binary_f1": float(f1),
        "predicted_anomaly_count": int(pred_anom.sum()),
        "true_anomaly_count": int(true_anom.sum()),
    }


def save_comparison_plots(summary_df: pd.DataFrame, cond_df: pd.DataFrame, out_dir: Path, labels: list[str]) -> None:
    if summary_df.empty:
        return

    # 1. 倍率 × 比率ごとのエポック推移曲線（Val Macro-F1）
    multipliers = sorted(summary_df["multiplier"].unique())
    n_mult = len(multipliers)
    fig, axes = plt.subplots(1, n_mult, figsize=(6 * n_mult, 5), squeeze=False)
    for idx, mult in enumerate(multipliers):
        ax = axes[0, idx]
        sub_m = summary_df[summary_df["multiplier"] == mult]
        for ratio, grp in sub_m.groupby("normal_to_anomaly_ratio"):
            grp_sorted = grp.sort_values("epoch")
            ax.plot(
                grp_sorted["epoch"],
                grp_sorted["val_macro_f1"],
                marker="o",
                label=f"1:{ratio}",
            )
        ax.set_title(f"Multiplier x{mult} - Val Macro-F1 by Epoch")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val Macro-F1")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.4)
        ax.legend(title="Anomaly:Normal")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_epoch_curves_by_ratio.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. 条件（x倍率_r比率） × エポック のヒートマップ
    pivot = summary_df.pivot_table(
        index=["multiplier", "normal_to_anomaly_ratio"],
        columns="epoch",
        values="val_macro_f1",
    )
    if not pivot.empty:
        fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.1), max(5, len(pivot.index) * 0.55)))
        im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"ep{c}" for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"x{m} | 1:{r}" for m, r in pivot.index])
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.to_numpy()[i, j]
                if not np.isnan(val):
                    text_color = "white" if val > 0.65 else "black"
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=text_color, fontsize=8)
        ax.set_title("Validation Macro-F1 Heatmap (Multiplier x Ratio vs Epoch)")
        fig.colorbar(im, ax=ax, label="Val Macro-F1")
        fig.tight_layout()
        fig.savefig(out_dir / "comparison_heatmap_val_macro_f1.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 3. Top 10 モデルのクラス別 F1 比較
    top10 = summary_df.sort_values("val_macro_f1", ascending=False).head(10)
    f1_cols = [f"{lbl}_f1" for lbl in labels if f"{lbl}_f1" in top10.columns]
    if not top10.empty and f1_cols:
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(top10))
        width = 0.8 / len(f1_cols)
        for i, col in enumerate(f1_cols):
            lbl_name = col.replace("_f1", "")
            ax.bar(x + (i - (len(f1_cols) - 1) / 2) * width, top10[col], width=width, label=lbl_name)
        ax.set_xticks(x)
        ax.set_xticklabels(top10["run_id"], rotation=30, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("F1 Score")
        ax.set_title("Top 10 Models - Per-Class Validation F1 Comparison")
        ax.grid(True, axis="y", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "comparison_top10_class_f1.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 4. スコア閾値条件ごとの平均・最大 Macro-F1 比較
    if not cond_df.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        cond_summary = cond_df.groupby("score_condition", sort=False).agg(
            mean_macro_f1=("val_macro_f1", "mean"),
            max_macro_f1=("val_macro_f1", "max"),
            mean_anom_f1=("anomaly_binary_f1", "mean"),
            max_anom_f1=("anomaly_binary_f1", "max"),
        ).reset_index()
        x = np.arange(len(cond_summary))
        w = 0.2
        ax.bar(x - 1.5 * w, cond_summary["mean_macro_f1"], width=w, label="Mean Macro-F1")
        ax.bar(x - 0.5 * w, cond_summary["max_macro_f1"], width=w, label="Max Macro-F1")
        ax.bar(x + 0.5 * w, cond_summary["mean_anom_f1"], width=w, label="Mean Anomaly Binary F1")
        ax.bar(x + 1.5 * w, cond_summary["max_anom_f1"], width=w, label="Max Anomaly Binary F1")
        ax.set_xticks(x)
        ax.set_xticklabels(cond_summary["score_condition"], rotation=15, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("F1 Score")
        ax.set_title("Score Threshold Conditions Comparison across All Models")
        ax.grid(True, axis="y", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "comparison_score_thresholds.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 5. モデルごとの Anomaly Binary F1 比較（標準 argmax 推論・スコア順）
    anom_sorted = summary_df.sort_values("anomaly_binary_f1", ascending=True).reset_index(drop=True)
    fig_height = max(5.0, len(anom_sorted) * 0.35)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    bars = ax.barh(anom_sorted["run_id"], anom_sorted["anomaly_binary_f1"], color="#2b7bba", height=0.7)
    for bar, val in zip(bars, anom_sorted["anomaly_binary_f1"]):
        ax.text(
            min(val + 0.01, 1.04),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8,
        )
    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("Anomaly Binary F1 (Normal vs Any Anomaly)")
    ax.set_title("Anomaly Binary F1 by Model (Standard Argmax)")
    ax.grid(True, axis="x", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_model_anomaly_binary_f1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# 6. メイン評価パイプライン
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="学習済み全条件モデルの一括Validation評価・比較スクリプト")
    parser.add_argument("--val-csv", type=Path, default=None, help="評価用CSVパス（デフォルト: v6/val/metadata/v6.csv）")
    parser.add_argument("--models-root", type=Path, default=None, help="学習済みmodelsフォルダのパス")
    parser.add_argument("--output-dir", type=Path, default=None, help="評価結果の出力先フォルダ")
    parser.add_argument("--batch-size", type=int, default=None, help="推論バッチサイズ")
    parser.add_argument("--device", default=None, help="GPU番号（例: 0）または cpu")
    parser.add_argument("--test-run", action="store_true", help="先頭3モデル・2バッチのみで動作確認")
    args = parser.parse_args()

    cfg = json.loads(json.dumps(DEFAULT_EVAL_CONFIG))
    if args.val_csv is not None:
        cfg["paths"]["val_csv"] = str(args.val_csv.resolve())
    if args.models_root is not None:
        cfg["paths"]["models_root"] = str(args.models_root.resolve())
    if args.output_dir is not None:
        cfg["paths"]["output_dir"] = str(args.output_dir.resolve())
    if args.batch_size is not None:
        cfg["evaluation"]["batch_size"] = int(args.batch_size)

    device = get_device(args.device)
    use_amp = device.type == "cuda"

    val_csv_path = Path(cfg["paths"]["val_csv"])
    models_root = Path(cfg["paths"]["models_root"])
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    details_root = out_dir / "per_model_details"
    details_root.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Validation 一括評価・比較を開始します")
    print(f"  評価CSV      : {val_csv_path}")
    print(f"  モデル探索先 : {models_root}")
    print(f"  結果出力先   : {out_dir}")
    print(f"  使用デバイス : {device}")
    print("=" * 80)

    # 1. 評価データ読み込み
    val_df = load_val_csv(val_csv_path, cfg)
    data_cfg = cfg["data"]
    lbl_col = data_cfg["label_column"]
    feat_cols = list(data_cfg["feature_columns"])
    normal_label = data_cfg["normal_label"]
    anomaly_labels = set(data_cfg["minority_labels"])

    print(f"\n評価データ総件数: {len(val_df):,} 件")
    print("評価データ クラス内訳:")
    print(val_df[lbl_col].value_counts().to_string())

    # 2. モデルチェックポイント探索
    checkpoints = discover_checkpoints(models_root, cfg)
    if not checkpoints:
        raise RuntimeError(f"評価対象の best.pt が見つかりません: {models_root}")
    if args.test_run:
        checkpoints = checkpoints[:3]
    print(f"\n検出された評価対象モデル数: {len(checkpoints)} モデル", flush=True)

    # 3. データローダー構築（画像サイズごとにキャッシュ）
    ev_cfg = cfg["evaluation"]
    batch_size = int(ev_cfg["batch_size"])
    num_workers = 0 if args.test_run else int(ev_cfg["num_workers"])
    loader_cache: dict[int, tuple[ValPanelDataset, DataLoader]] = {}
    model_arch_cache: dict[tuple[str, int, int], TwoStageFusionModel] = {}

    criterion = nn.CrossEntropyLoss()
    all_summary_rows: list[dict[str, Any]] = []
    all_condition_rows: list[dict[str, Any]] = []
    cached_predictions: dict[str, dict[str, Any]] = {}

    t_start = time.perf_counter()

    for idx, entry in enumerate(checkpoints, 1):
        run_id = entry["run_id"]
        ckpt_path = entry["checkpoint_path"]
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        model_labels = list(ck["labels"])
        label_to_id = {lbl: i for i, lbl in enumerate(model_labels)}
        img_size = int(ck.get("image_size", 224))
        pretrained = str(ck.get("pretrained_model", cfg["paths"]["pretrained_yolo_model"]))

        scaler_info = ck.get("scaler")
        if scaler_info is None and entry["scaler_path"].is_file():
            scaler_info = json.loads(entry["scaler_path"].read_text(encoding="utf-8"))
        if scaler_info is None:
            raise RuntimeError(f"スケーラー情報が見つかりません: {ckpt_path}")

        ckpt_feat_cols = list(scaler_info.get("feature_columns", feat_cols))
        mean = np.asarray(scaler_info["mean"], dtype=np.float32)
        scale = np.asarray(scaler_info["scale"], dtype=np.float32)
        scale = np.where(scale == 0, 1.0, scale)

        # モデルに存在するクラスのみを評価対象にフィルタリング
        valid_mask = val_df[lbl_col].isin(model_labels)
        if not valid_mask.all():
            eval_df = val_df[valid_mask].reset_index(drop=True)
            ds = ValPanelDataset(eval_df, ckpt_feat_cols, img_size)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)
        else:
            eval_df = val_df
            if img_size not in loader_cache:
                ds = ValPanelDataset(eval_df, ckpt_feat_cols, img_size)
                loader_kw = {"num_workers": num_workers, "pin_memory": use_amp}
                if num_workers > 0:
                    loader_kw.update({"persistent_workers": True, "prefetch_factor": 2})
                loader_cache[img_size] = (ds, DataLoader(ds, batch_size=batch_size, shuffle=False, **loader_kw))
            ds, loader = loader_cache[img_size]

        y_true_all = np.asarray([label_to_id[lbl] for lbl in eval_df[lbl_col]], dtype=np.int64)
        if args.test_run:
            y_true_all = y_true_all[: batch_size * 2]

        # モデル構造を再利用して重みだけ高速ロード
        arch_key = (pretrained, len(ckpt_feat_cols), len(model_labels))
        if arch_key not in model_arch_cache:
            model_arch_cache[arch_key] = TwoStageFusionModel(
                pretrained, len(ckpt_feat_cols), len(model_labels), device
            ).to(device)
        model = model_arch_cache[arch_key]

        missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=False)
        missing = [k for k in missing if "target_linear" not in k]
        unexpected = [k for k in unexpected if "target_linear" not in k]
        if missing or unexpected:
            raise RuntimeError(f"モデル重みロードエラー ({run_id}): missing={missing}, unexpected={unexpected}")
        model.eval()

        mean_t = torch.from_numpy(mean).to(device)
        scale_t = torch.from_numpy(scale).to(device)

        probs_chunks: list[np.ndarray] = []
        loss_sum = 0.0
        sample_offset = 0

        with torch.inference_mode():
            for bi, (imgs, raw_meta) in enumerate(loader, 1):
                if args.test_run and bi > 2:
                    break
                bs = imgs.size(0)
                imgs = imgs.to(device, non_blocking=True)
                meta = (raw_meta.to(device, non_blocking=True) - mean_t) / scale_t
                y_batch = torch.from_numpy(y_true_all[sample_offset : sample_offset + bs]).to(device)

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(imgs, meta)
                    loss = criterion(logits, y_batch)

                loss_sum += float(loss.item()) * bs
                probs_chunks.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
                sample_offset += bs

        probs = np.concatenate(probs_chunks, axis=0)
        y_true = y_true_all[: len(probs)]
        val_loss = loss_sum / max(len(y_true), 1)

        # 標準 argmax 評価
        y_pred_argmax = probs.argmax(axis=1)
        macro_f1 = float(f1_score(y_true, y_pred_argmax, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred_argmax, average="weighted", zero_division=0))
        bal_acc = float(balanced_accuracy_score(y_true, y_pred_argmax))
        acc = float(accuracy_score(y_true, y_pred_argmax))

        report = classification_report(
            y_true,
            y_pred_argmax,
            labels=list(range(len(model_labels))),
            target_names=model_labels,
            output_dict=True,
            zero_division=0,
        )
        per_class_metrics = {
            f"{lbl}_{m.replace('-score', '')}": float(report[lbl][m])
            for lbl in model_labels
            for m in ["precision", "recall", "f1-score"]
        }
        per_class_support = {f"{lbl}_support": int(report[lbl]["support"]) for lbl in model_labels}

        normal_id = model_labels.index(normal_label)
        bin_metrics = compute_binary_anomaly_metrics(y_true, y_pred_argmax, normal_id)

        tr_m = entry["train_metrics"]
        train_best_f1 = tr_m.get("best_train_macro_f1")
        train_full_f1 = tr_m.get("full_train_macro_f1")

        summary_row = {
            "run_id": run_id,
            "multiplier": entry["multiplier"],
            "multiplier_str": entry["multiplier_str"],
            "normal_to_anomaly_ratio": entry["normal_to_anomaly_ratio"],
            "anomaly_normal_ratio": entry["anomaly_normal_ratio"],
            "method": entry["method"],
            "epoch": entry["epoch"],
            "train_best_epoch": ck.get("best_epoch"),
            "train_best_macro_f1": float(train_best_f1) if train_best_f1 is not None else None,
            "train_full_macro_f1": float(train_full_f1) if train_full_f1 is not None else None,
            "train_val_f1_gap": round(float(train_full_f1) - macro_f1, 6) if train_full_f1 is not None else None,
            "val_macro_f1": macro_f1,
            "val_weighted_f1": weighted_f1,
            "val_balanced_accuracy": bal_acc,
            "val_accuracy": acc,
            "val_loss": val_loss,
            **bin_metrics,
            **per_class_metrics,
            **per_class_support,
            "checkpoint_path": str(ckpt_path),
        }
        all_summary_rows.append(summary_row)

        # 全スコア閾値条件での比較評価
        for cond in ev_cfg["score_conditions"]:
            y_pred_c, triggered = apply_score_condition(
                probs=probs,
                labels=model_labels,
                normal_label=normal_label,
                anomaly_labels=anomaly_labels & set(model_labels),
                cond=cond,
            )
            c_macro_f1 = float(f1_score(y_true, y_pred_c, average="macro", zero_division=0))
            c_bal_acc = float(balanced_accuracy_score(y_true, y_pred_c))
            c_acc = float(accuracy_score(y_true, y_pred_c))
            c_rep = classification_report(
                y_true,
                y_pred_c,
                labels=list(range(len(model_labels))),
                target_names=model_labels,
                output_dict=True,
                zero_division=0,
            )
            c_per_class = {
                f"{lbl}_{m.replace('-score', '')}": float(c_rep[lbl][m])
                for lbl in model_labels
                for m in ["precision", "recall", "f1-score"]
            }
            c_bin = compute_binary_anomaly_metrics(y_true, y_pred_c, normal_id)
            all_condition_rows.append({
                "run_id": run_id,
                "multiplier": entry["multiplier"],
                "multiplier_str": entry["multiplier_str"],
                "normal_to_anomaly_ratio": entry["normal_to_anomaly_ratio"],
                "anomaly_normal_ratio": entry["anomaly_normal_ratio"],
                "epoch": entry["epoch"],
                "score_condition": cond["name"],
                "threshold": cond["threshold"],
                "compare_op": cond.get("compare_op", "ge"),
                "triggered_rate": float(triggered.mean()),
                "val_macro_f1": c_macro_f1,
                "val_balanced_accuracy": c_bal_acc,
                "val_accuracy": c_acc,
                **c_bin,
                **c_per_class,
            })

        cached_predictions[run_id] = {
            "eval_df": eval_df.iloc[: len(y_true)].copy(),
            "y_true": y_true,
            "y_pred": y_pred_argmax,
            "probs": probs,
            "labels": model_labels,
            "report": report,
            "macro_f1": macro_f1,
        }

        print(
            f"[{idx:02d}/{len(checkpoints):02d}] {run_id:<28} | "
            f"Val Macro-F1={macro_f1:.4f} | BalAcc={bal_acc:.4f} | "
            f"Anom-F1={bin_metrics['anomaly_binary_f1']:.4f} | Loss={val_loss:.4f}",
            flush=True,
        )

    # 4. 比較サマリーCSVの保存（Macro-F1順ソート）
    summary_df = pd.DataFrame(all_summary_rows).sort_values(
        ["val_macro_f1", "val_balanced_accuracy"], ascending=[False, False]
    ).reset_index(drop=True)
    summary_df.insert(0, "rank_macro_f1", np.arange(1, len(summary_df) + 1))
    summary_df.to_csv(out_dir / "val_all_models_summary.csv", index=False, encoding="utf-8-sig")

    cond_df = pd.DataFrame(all_condition_rows).sort_values(
        ["score_condition", "val_macro_f1"], ascending=[True, False]
    ).reset_index(drop=True)
    cond_df.to_csv(out_dir / "val_threshold_conditions_summary.csv", index=False, encoding="utf-8-sig")

    # 条件ごとのベストモデル抽出サマリー
    best_per_cond = (
        cond_df.sort_values("val_macro_f1", ascending=False)
        .groupby("score_condition", as_index=False)
        .first()
    )
    best_per_cond.to_csv(out_dir / "val_best_model_per_threshold.csv", index=False, encoding="utf-8-sig")

    # 倍率×比率ごとのベストエポック抽出サマリー
    best_per_grid = (
        summary_df.sort_values("val_macro_f1", ascending=False)
        .groupby(["multiplier", "normal_to_anomaly_ratio"], as_index=False)
        .first()
        .sort_values(["multiplier", "normal_to_anomaly_ratio"])
    )
    best_per_grid.to_csv(out_dir / "val_best_epoch_per_grid.csv", index=False, encoding="utf-8-sig")

    # 5. 個別モデルの混同行列・レポート・予測結果の保存
    save_all = bool(ev_cfg.get("save_all_model_artifacts", True))
    top_k = int(ev_cfg.get("top_k_detailed", 15))
    target_detail_ids = set(summary_df["run_id"].tolist() if save_all else summary_df["run_id"].head(top_k).tolist())

    for run_id in target_detail_ids:
        item = cached_predictions[run_id]
        m_dir = details_root / run_id
        m_dir.mkdir(parents=True, exist_ok=True)

        pd.DataFrame(item["report"]).T.to_csv(m_dir / "val_classification_report.csv", encoding="utf-8-sig")

        m_labels = item["labels"]
        cm = confusion_matrix(item["y_true"], item["y_pred"], labels=list(range(len(m_labels))))
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(cm, display_labels=m_labels).plot(ax=ax, cmap="Blues", values_format="d")
        ax.set_title(f"Val Confusion Matrix: {run_id}\n(Macro-F1={item['macro_f1']:.4f})")
        fig.tight_layout()
        fig.savefig(m_dir / "val_confusion_matrix.png", dpi=150)
        plt.close(fig)

        pred_df = item["eval_df"].drop(columns=["_resolved_image"], errors="ignore").copy()
        pred_df["val_true_label"] = [m_labels[int(v)] for v in item["y_true"]]
        pred_df["val_predicted_label"] = [m_labels[int(v)] for v in item["y_pred"]]
        pred_df["is_correct"] = item["y_true"] == item["y_pred"]
        for ci, lbl in enumerate(m_labels):
            pred_df[f"val_prob_{lbl}"] = item["probs"][:, ci]
        pred_df.to_csv(m_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")

    # 6. 全体比較グラフ生成
    common_labels = cached_predictions[summary_df.iloc[0]["run_id"]]["labels"]
    save_comparison_plots(summary_df, cond_df, out_dir, common_labels)

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 80)
    print(f"全 {len(checkpoints)} モデルの Validation 評価が完了しました ({elapsed:.1f}秒)")
    print("=" * 80)
    print("\n【Val Macro-F1 上位10モデル（標準 argmax 推論）】")
    disp_cols = [
        "rank_macro_f1",
        "run_id",
        "multiplier_str",
        "anomaly_normal_ratio",
        "epoch",
        "val_macro_f1",
        "val_balanced_accuracy",
        "anomaly_binary_precision",
        "anomaly_binary_recall",
        "anomaly_binary_f1",
    ]
    print(summary_df[disp_cols].head(10).to_string(index=False))

    print("\n【スコア閾値条件ごとのベストモデル】")
    cond_disp_cols = [
        "score_condition",
        "run_id",
        "val_macro_f1",
        "anomaly_binary_precision",
        "anomaly_binary_recall",
        "anomaly_binary_f1",
        "triggered_rate",
    ]
    print(best_per_cond[cond_disp_cols].to_string(index=False))
    print(f"\n詳細CSVおよび比較グラフの保存先: {out_dir}")


if __name__ == "__main__":
    main()