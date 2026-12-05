"""
YOLO 2段階学習：cv2.resizeでメモリ上リサイズ

元画像を cv2.imread() で読み込み、cv2.resize() によりメモリ上で 224x224 へ変換してから
Tensor 化して学習・評価・可視化を行うスクリプト。

- 元画像ファイルは変更しません。
- リサイズ済み画像をディスクへ保存しません。
- 縮小時は cv2.INTER_AREA、拡大時は cv2.INTER_LINEAR を使用します。
- OpenCV の BGR 画像を RGB へ変換してから torchvision Transform へ渡します。
"""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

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
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from ultralytics import YOLO


# ==============================================================================
# 設定
# ==============================================================================
#"C:\Lab2026\pv-anomaly-detection\finetuning\datasets\horizontal\classify\v6\metadata\v6_x8.csv"
CSV_PATH = Path(r"datasets\horizontal\classify\v6\metadata\v6_x8.csv")
DATASET_ROOT = Path(r"")
OUTPUT_DIR = Path(r"models/horizontal/classify/v6_x8_1to8_300_100_xy")

PRETRAINED_YOLO_MODEL = "yolo11n-cls.pt"
IMAGE_COLUMN = "panel_image"
LABEL_COLUMN = "final_label"
GROUP_COLUMN = "source_image"
FEATURE_COLUMNS = ["center_x", "center_y"]
LABELS = ["normal", "cluster_disconnection", "hotspot"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}
NORMAL_LABEL = "normal"
ANOMALY_LABELS = {"cluster_disconnection", "hotspot"}

NORMAL_TO_ANOMALY_RATIO = 8
ALLOW_NORMAL_REPLACEMENT = True
IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 4
VALIDATION_RATIO = 0.20
RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STAGE1_EPOCHS = 300
STAGE1_LEARNING_RATE = 1e-4
STAGE1_WEIGHT_DECAY = 1e-4
STAGE1_PATIENCE = 100000

STAGE2_EPOCHS = 100
STAGE2_LEARNING_RATE = 1e-3
STAGE2_WEIGHT_DECAY = 1e-4
STAGE2_PATIENCE = 1000000


# ==============================================================================
# ユーティリティ関数
# ==============================================================================
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_text_series(series: pd.Series) -> pd.Series:
    return series.where(series.notna(), "").astype(str).str.strip()


def resolve_path(value, root: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def make_group_split(
    data: pd.DataFrame,
    group_column: str,
    validation_ratio: float,
    seed: int,
    max_trials: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    global_ratio = data[LABEL_COLUMN].value_counts(normalize=True).reindex(LABELS, fill_value=0.0)
    best = None
    for trial in range(max_trials):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=validation_ratio,
            random_state=seed + trial,
        )
        train_idx, val_idx = next(splitter.split(data, groups=data[group_column]))
        train_part, val_part = data.iloc[train_idx], data.iloc[val_idx]
        train_counts = train_part[LABEL_COLUMN].value_counts().reindex(LABELS, fill_value=0)
        val_counts = val_part[LABEL_COLUMN].value_counts().reindex(LABELS, fill_value=0)
        missing_penalty = int((train_counts == 0).sum() + (val_counts == 0).sum()) * 1000
        val_ratio = val_counts / max(len(val_part), 1)
        score = (
            missing_penalty
            + float(np.abs(val_ratio - global_ratio).sum())
            + abs(len(val_part) / len(data) - validation_ratio)
        )
        if best is None or score < best[0]:
            best = (score, train_idx, val_idx)
    _, train_idx, val_idx = best
    return (
        data.iloc[train_idx].copy().reset_index(drop=True),
        data.iloc[val_idx].copy().reset_index(drop=True),
    )


# ==============================================================================
# Dataset & Sampler
# ==============================================================================
train_transform = transforms.Compose([
    transforms.ColorJitter(brightness=0.05, contrast=0.05),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class PanelDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform):
        self.df = dataframe.reset_index(drop=True).copy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image_path = Path(row["_resolved_image"])

        # OpenCVはBGR形式で読み込む
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"画像を読み込めませんでした: {image_path}")

        height, width = image.shape[:2]

        # 縮小はINTER_AREA、拡大はINTER_LINEAR
        if width > IMAGE_SIZE or height > IMAGE_SIZE:
            interpolation = cv2.INTER_AREA
        else:
            interpolation = cv2.INTER_LINEAR

        # ディスクへ保存せず、メモリ上だけで224x224へ変換
        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=interpolation,
        )

        # BGRからRGBへ変換し、torchvision Transform用のPIL Imageにする
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        image = self.transform(image)

        metadata = torch.tensor(
            row[FEATURE_COLUMNS].to_numpy(dtype=np.float32),
            dtype=torch.float32,
        )
        label = torch.tensor(
            LABEL_TO_ID[row[LABEL_COLUMN]],
            dtype=torch.long,
        )
        return image, metadata, label, str(image_path)


class AnomalyAllNormalRatioSampler(Sampler[int]):
    def __init__(
        self,
        labels,
        normal_to_anomaly_ratio: int = 4,
        seed: int = 42,
        allow_normal_replacement: bool = True,
    ):
        self.labels = np.asarray(labels)
        self.ratio = int(normal_to_anomaly_ratio)
        self.seed = int(seed)
        self.allow_normal_replacement = bool(allow_normal_replacement)
        self.epoch = 0
        self.normal_indices = np.flatnonzero(self.labels == NORMAL_LABEL)
        self.anomaly_indices = np.flatnonzero(np.isin(self.labels, list(ANOMALY_LABELS)))
        if len(self.normal_indices) == 0 or len(self.anomaly_indices) == 0:
            raise ValueError("trainにnormalまたは異常データがありません")
        self.normal_count_per_epoch = len(self.anomaly_indices) * self.ratio
        if len(self.normal_indices) < self.normal_count_per_epoch and not self.allow_normal_replacement:
            raise ValueError("正常データが不足しています")
        self.samples_per_epoch = len(self.anomaly_indices) + self.normal_count_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        replacement = len(self.normal_indices) < self.normal_count_per_epoch
        sampled_normal = rng.choice(
            self.normal_indices,
            size=self.normal_count_per_epoch,
            replace=replacement,
        )
        epoch_indices = np.concatenate([self.anomaly_indices.copy(), sampled_normal])
        rng.shuffle(epoch_indices)
        return iter(epoch_indices.tolist())


# ==============================================================================
# モデル定義・学習・評価関数
# ==============================================================================
def find_last_linear(module: nn.Module) -> tuple[str, nn.Linear]:
    found = [(n, c) for n, c in module.named_modules() if isinstance(c, nn.Linear)]
    if not found:
        raise RuntimeError("YOLO分類モデル内にnn.Linearが見つかりません")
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


def unpack_logits(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def train_stage1_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> dict[str, float]:
    model.train()
    total = 0.0
    yt, yp = [], []
    for images, _m, labels, _p in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        logits = unpack_logits(model(images))
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * labels.size(0)
        yt += labels.detach().cpu().tolist()
        yp += logits.argmax(1).detach().cpu().tolist()
    r = calculate_metrics(yt, yp)
    r["loss"] = total / max(len(yt), 1)
    return r


@torch.inference_mode()
def validate_stage1(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    total = 0.0
    yt, yp = [], []
    for images, _m, labels, _p in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = unpack_logits(model(images))
        loss = criterion(logits, labels)
        total += loss.item() * labels.size(0)
        yt += labels.cpu().tolist()
        yp += logits.argmax(1).cpu().tolist()
    r = calculate_metrics(yt, yp)
    r["loss"] = total / max(len(yt), 1)
    return r, np.asarray(yt), np.asarray(yp)


class ImageFeatureExtractor(nn.Module):
    def __init__(self, image_model: nn.Module, target_linear: nn.Linear):
        super().__init__()
        self.image_model = image_model
        self.target_linear = target_linear
        self.captured = None
        self.handle = target_linear.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs) -> None:
        self.captured = inputs[0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.captured = None
        _ = self.image_model(images)
        if self.captured is None:
            raise RuntimeError("分類Linear直前の画像特徴を取得できませんでした")
        return torch.flatten(self.captured, 1) if self.captured.ndim > 2 else self.captured


class FusionClassifier(nn.Module):
    def __init__(
        self,
        extractor: ImageFeatureExtractor,
        image_dim: int,
        metadata_dim: int,
        num_classes: int,
    ):
        super().__init__()
        self.extractor = extractor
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

    def forward(self, images: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.classifier(
            torch.cat([self.extractor(images), self.metadata_encoder(metadata)], dim=1)
        )


def train_stage2_epoch(
    model: FusionClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> dict[str, float]:
    model.train()
    model.extractor.image_model.eval()
    total = 0.0
    yt, yp = [], []
    for images, metadata, labels, _p in loader:
        images, metadata, labels = (
            images.to(DEVICE),
            metadata.to(DEVICE),
            labels.to(DEVICE),
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(images, metadata)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * labels.size(0)
        yt += labels.detach().cpu().tolist()
        yp += logits.argmax(1).detach().cpu().tolist()
    r = calculate_metrics(yt, yp)
    r["loss"] = total / max(len(yt), 1)
    return r


@torch.inference_mode()
def validate_stage2(
    model: FusionClassifier,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total = 0.0
    yt, yp, yprob = [], [], []
    for images, metadata, labels, _p in loader:
        images, metadata, labels = (
            images.to(DEVICE),
            metadata.to(DEVICE),
            labels.to(DEVICE),
        )
        logits = model(images, metadata)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, 1)
        total += loss.item() * labels.size(0)
        yt += labels.cpu().tolist()
        yp += logits.argmax(1).cpu().tolist()
        yprob += probs.cpu().tolist()
    r = calculate_metrics(yt, yp)
    r["loss"] = total / max(len(yt), 1)
    return r, np.asarray(yt), np.asarray(yp), np.asarray(yprob)


# ==============================================================================
# 可視化・履歴保存関数
# ==============================================================================
def load_history_df(history_list: list[dict] | None, csv_path: Path) -> pd.DataFrame:
    if history_list is not None and len(history_list) > 0:
        return pd.DataFrame(history_list).copy()
    if not csv_path.is_file():
        raise FileNotFoundError(f"履歴CSVが見つかりません: {csv_path}")
    print(f"履歴をCSVから読み込みます: {csv_path}")
    return pd.read_csv(csv_path)


def plot_stage_history(history_df: pd.DataFrame, stage_name: str, output_dir: Path) -> None:
    history_df = history_df.copy()

    required = {
        "epoch",
        "train_loss",
        "val_loss",
        "train_macro_f1",
        "val_macro_f1",
        "learning_rate",
    }
    missing = required - set(history_df.columns)
    if missing:
        raise KeyError(f"{stage_name}の履歴に必要な列がありません: {sorted(missing)}")

    best_index = history_df["val_macro_f1"].idxmax()
    best_epoch = int(history_df.loc[best_index, "epoch"])
    best_f1 = float(history_df.loc[best_index, "val_macro_f1"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(history_df["epoch"], history_df["train_loss"], label="Train")
    axes[0, 0].plot(history_df["epoch"], history_df["val_loss"], "--", label="Validation")
    axes[0, 0].set_title(f"{stage_name} Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Cross Entropy Loss")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(history_df["epoch"], history_df["train_macro_f1"], label="Train")
    axes[0, 1].plot(history_df["epoch"], history_df["val_macro_f1"], "--", label="Validation")
    axes[0, 1].axvline(
        best_epoch,
        color="red",
        linestyle=":",
        label=f"Best epoch={best_epoch}, F1={best_f1:.4f}",
    )
    axes[0, 1].set_title(f"{stage_name} Macro-F1")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Macro-F1")
    axes[0, 1].set_ylim(0.0, 1.05)
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    if "train_balanced_accuracy" in history_df.columns:
        axes[1, 0].plot(
            history_df["epoch"],
            history_df["train_balanced_accuracy"],
            label="Train",
        )
    if "val_balanced_accuracy" in history_df.columns:
        axes[1, 0].plot(
            history_df["epoch"],
            history_df["val_balanced_accuracy"],
            "--",
            label="Validation",
        )
    axes[1, 0].set_title(f"{stage_name} Balanced Accuracy")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Balanced Accuracy")
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[1, 1].plot(history_df["epoch"], history_df["learning_rate"])
    axes[1, 1].set_title(f"{stage_name} Learning Rate")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Learning Rate")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(True)

    fig.suptitle(f"{stage_name}")
    plt.tight_layout()

    save_path = output_dir / f"{stage_name.lower().replace(' ', '_')}_epoch_metrics.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"保存: {save_path}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation Macro-F1: {best_f1:.6f}")


def plot_stage_comparison_grid(
    stage1_history_df: pd.DataFrame,
    stage2_history_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(
        stage1_history_df["epoch"],
        stage1_history_df["val_macro_f1"],
        label="Stage 1 validation",
    )
    axes[0].plot(
        stage2_history_df["epoch"],
        stage2_history_df["val_macro_f1"],
        label="Stage 2 validation",
    )
    axes[0].set_title("Validation Macro-F1 comparison")
    axes[0].set_xlabel("Epoch within each stage")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(
        stage1_history_df["epoch"],
        stage1_history_df["val_balanced_accuracy"],
        label="Stage 1 validation",
    )
    axes[1].plot(
        stage2_history_df["epoch"],
        stage2_history_df["val_balanced_accuracy"],
        label="Stage 2 validation",
    )
    axes[1].set_title("Validation Balanced Accuracy comparison")
    axes[1].set_xlabel("Epoch within each stage")
    axes[1].set_ylabel("Balanced Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()
    save_path = output_dir / "stage1_stage2_validation_comparison.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("保存:", save_path)


def save_graph(
    df: pd.DataFrame,
    stage: str,
    metric: str,
    train_col: str | None,
    val_col: str | None,
    ylabel: str,
    output_dir: Path,
    ylim: tuple[float, float] | None = None,
    log: bool = False,
    best: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    if train_col and train_col in df.columns:
        ax.plot(df["epoch"], df[train_col], label="Train")
    if val_col and val_col in df.columns:
        ax.plot(df["epoch"], df[val_col], "--", label="Validation")
        if best:
            i = df[val_col].idxmax()
            epoch = int(df.loc[i, "epoch"])
            value = float(df.loc[i, val_col])
            ax.axvline(
                epoch,
                color="red",
                linestyle=":",
                label=f"Best epoch={epoch}, value={value:.4f}",
            )
            ax.scatter([epoch], [value], color="red", zorder=5)
    ax.set_title(f"{stage} {metric}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if log:
        ax.set_yscale("log")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    filename = f"{stage.lower().replace(' ', '_')}_{metric.lower().replace(' ', '_').replace('-', '_')}.png"
    path = output_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("保存:", path)


def save_stage(df: pd.DataFrame, stage: str, output_dir: Path) -> None:
    save_graph(df, stage, "Loss", "train_loss", "val_loss", "Cross Entropy Loss", output_dir)
    save_graph(
        df,
        stage,
        "Macro-F1",
        "train_macro_f1",
        "val_macro_f1",
        "Macro-F1",
        output_dir,
        ylim=(0, 1.05),
        best=True,
    )
    save_graph(
        df,
        stage,
        "Balanced Accuracy",
        "train_balanced_accuracy",
        "val_balanced_accuracy",
        "Balanced Accuracy",
        output_dir,
        ylim=(0, 1.05),
    )
    save_graph(df, stage, "Learning Rate", "learning_rate", None, "Learning Rate", output_dir, log=True)


def save_comparison(
    stage1_history_df: pd.DataFrame,
    stage2_history_df: pd.DataFrame,
    column: str,
    title: str,
    ylabel: str,
    filename: str,
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(stage1_history_df["epoch"], stage1_history_df[column], label="Stage 1 Validation")
    ax.plot(stage2_history_df["epoch"], stage2_history_df[column], label="Stage 2 Validation")
    ax.set_title(title)
    ax.set_xlabel("Epoch within each stage")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("保存:", path)


# ==============================================================================
# メイン処理
# ==============================================================================
def main() -> None:
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("DEVICE:", DEVICE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(RANDOM_SEED)

    # 1. メタデータCSV読み込みと検証
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSVが見つかりません: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH, low_memory=False)
    required_columns = {IMAGE_COLUMN, LABEL_COLUMN, GROUP_COLUMN, *FEATURE_COLUMNS}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise KeyError(f"CSVに必要な列がありません: {sorted(missing_columns)}")

    work_df = df.copy()
    work_df[LABEL_COLUMN] = safe_text_series(work_df[LABEL_COLUMN])
    work_df[GROUP_COLUMN] = safe_text_series(work_df[GROUP_COLUMN])
    work_df = work_df[work_df[LABEL_COLUMN].isin(LABELS) & work_df[GROUP_COLUMN].ne("")].copy()

    work_df["_resolved_image"] = work_df[IMAGE_COLUMN].map(
        lambda v: str(resolve_path(v, DATASET_ROOT).resolve())
    )
    image_exists = work_df["_resolved_image"].map(lambda v: Path(v).is_file())
    if not image_exists.all():
        print("見つからない画像数:", int((~image_exists).sum()))
    work_df = work_df[image_exists].reset_index(drop=True)

    for column in FEATURE_COLUMNS:
        work_df[column] = pd.to_numeric(work_df[column], errors="coerce")
    invalid_features = work_df[FEATURE_COLUMNS].isna().any(axis=1)
    if invalid_features.any():
        print("特徴量欠損のため除外:", int(invalid_features.sum()))
        work_df = work_df[~invalid_features].reset_index(drop=True)

    print("使用可能データ数:", len(work_df))
    print(work_df[LABEL_COLUMN].value_counts().reindex(LABELS, fill_value=0))

    # 2. グループ分割と特徴量スケーリング
    train_df, val_df = make_group_split(work_df, GROUP_COLUMN, VALIDATION_RATIO, RANDOM_SEED)
    assert set(train_df[GROUP_COLUMN]).isdisjoint(set(val_df[GROUP_COLUMN]))
    print("TRAIN\n", train_df[LABEL_COLUMN].value_counts().reindex(LABELS, fill_value=0))
    print("VALIDATION\n", val_df[LABEL_COLUMN].value_counts().reindex(LABELS, fill_value=0))

    feature_scaler = StandardScaler()
    train_df.loc[:, FEATURE_COLUMNS] = feature_scaler.fit_transform(
        train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    )
    val_df.loc[:, FEATURE_COLUMNS] = feature_scaler.transform(
        val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    )
    scaler_info = {
        "feature_columns": FEATURE_COLUMNS,
        "mean": feature_scaler.mean_.tolist(),
        "scale": feature_scaler.scale_.tolist(),
    }
    (OUTPUT_DIR / "feature_scaler.json").write_text(
        json.dumps(scaler_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3. Dataset / Sampler / DataLoader 構築
    train_dataset = PanelDataset(train_df, train_transform)
    val_dataset = PanelDataset(val_df, val_transform)
    train_sampler = AnomalyAllNormalRatioSampler(
        train_df[LABEL_COLUMN].to_numpy(),
        NORMAL_TO_ANOMALY_RATIO,
        RANDOM_SEED,
        ALLOW_NORMAL_REPLACEMENT,
    )

    print("train_loader作成開始")
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    print("train_loader作成完了")
    print(
        "1 epoch:",
        len(train_sampler),
        "normal:",
        train_sampler.normal_count_per_epoch,
        "anomaly:",
        len(train_sampler.anomaly_indices),
    )

    print("テストロード開始")
    _ = next(iter(train_loader))
    print("テストロード完了")

    # 4. Stage 1: YOLO画像分類モデルの学習
    yolo = YOLO(PRETRAINED_YOLO_MODEL)
    yolo_core = yolo.model.to(DEVICE)
    linear_name, old_linear = find_last_linear(yolo_core)
    image_feature_dim = old_linear.in_features

    new_linear = nn.Linear(image_feature_dim, len(LABELS))
    nn.init.normal_(new_linear.weight, 0.0, 0.01)
    nn.init.zeros_(new_linear.bias)
    replace_module(yolo_core, linear_name, new_linear)
    linear_name, image_classifier_linear = find_last_linear(yolo_core)
    yolo_core = yolo_core.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    stage1_optimizer = torch.optim.AdamW(
        yolo_core.parameters(),
        lr=STAGE1_LEARNING_RATE,
        weight_decay=STAGE1_WEIGHT_DECAY,
    )
    stage1_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        stage1_optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    stage1_history = []
    stage1_best_score = -math.inf
    stage1_best_state = None
    stage1_no_improvement = 0
    stage1_path = OUTPUT_DIR / "stage1_image_only_yolo_ratio_1to4.pt"

    for epoch in range(STAGE1_EPOCHS):
        train_sampler.set_epoch(epoch)
        tm = train_stage1_epoch(yolo_core, train_loader, stage1_optimizer, criterion)
        vm, _, _ = validate_stage1(yolo_core, val_loader, criterion)
        stage1_scheduler.step(vm["macro_f1"])

        stage1_history.append({
            "epoch": epoch + 1,
            **{f"train_{k}": v for k, v in tm.items()},
            **{f"val_{k}": v for k, v in vm.items()},
            "learning_rate": stage1_optimizer.param_groups[0]["lr"],
        })
        print(
            f"Stage1 {epoch + 1:03d}/{STAGE1_EPOCHS} | "
            f"train loss={tm['loss']:.4f} macro-F1={tm['macro_f1']:.4f} | "
            f"val loss={vm['loss']:.4f} macro-F1={vm['macro_f1']:.4f} "
            f"balanced-acc={vm['balanced_accuracy']:.4f}"
        )

        if vm["macro_f1"] > stage1_best_score + 1e-6:
            stage1_best_score = vm["macro_f1"]
            stage1_best_state = copy.deepcopy(yolo_core.state_dict())
            stage1_no_improvement = 0
            torch.save(
                {
                    "model_state_dict": stage1_best_state,
                    "pretrained_model": PRETRAINED_YOLO_MODEL,
                    "labels": LABELS,
                    "image_size": IMAGE_SIZE,
                    "linear_name": linear_name,
                    "image_feature_dim": image_feature_dim,
                    "normal_to_anomaly_ratio": NORMAL_TO_ANOMALY_RATIO,
                    "best_val_macro_f1": stage1_best_score,
                    "epoch": epoch + 1,
                },
                stage1_path,
            )
        else:
            stage1_no_improvement += 1

        if stage1_no_improvement >= STAGE1_PATIENCE:
            break

    if stage1_best_state is None:
        raise RuntimeError("Stage 1のベストモデルを保存できませんでした")

    yolo_core.load_state_dict(stage1_best_state)
    pd.DataFrame(stage1_history).to_csv(
        OUTPUT_DIR / "stage1_history_ratio_1to4.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 5. Stage 2: 画像特徴 + メタデータ融合分類器の学習
    for p in yolo_core.parameters():
        p.requires_grad = False
    yolo_core.eval()

    image_feature_extractor = ImageFeatureExtractor(yolo_core, image_classifier_linear).to(DEVICE)
    fusion_model = FusionClassifier(
        image_feature_extractor,
        image_feature_dim,
        len(FEATURE_COLUMNS),
        len(LABELS),
    ).to(DEVICE)

    stage2_optimizer = torch.optim.AdamW(
        list(fusion_model.metadata_encoder.parameters())
        + list(fusion_model.classifier.parameters()),
        lr=STAGE2_LEARNING_RATE,
        weight_decay=STAGE2_WEIGHT_DECAY,
    )
    stage2_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        stage2_optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    stage2_history = []
    stage2_best_score = -math.inf
    stage2_best_state = None
    stage2_no_improvement = 0
    stage2_path = OUTPUT_DIR / "stage2_fusion_head_only_ratio_1to4.pt"

    for epoch in range(STAGE2_EPOCHS):
        train_sampler.set_epoch(STAGE1_EPOCHS + epoch)
        tm = train_stage2_epoch(fusion_model, train_loader, stage2_optimizer, criterion)
        vm, yt, yp, yprob = validate_stage2(fusion_model, val_loader, criterion)
        stage2_scheduler.step(vm["macro_f1"])

        stage2_history.append({
            "epoch": epoch + 1,
            **{f"train_{k}": v for k, v in tm.items()},
            **{f"val_{k}": v for k, v in vm.items()},
            "learning_rate": stage2_optimizer.param_groups[0]["lr"],
        })
        print(
            f"Stage2 {epoch + 1:03d}/{STAGE2_EPOCHS} | "
            f"train loss={tm['loss']:.4f} macro-F1={tm['macro_f1']:.4f} | "
            f"val loss={vm['loss']:.4f} macro-F1={vm['macro_f1']:.4f} "
            f"balanced-acc={vm['balanced_accuracy']:.4f}"
        )

        if vm["macro_f1"] > stage2_best_score + 1e-6:
            stage2_best_score = vm["macro_f1"]
            stage2_best_state = copy.deepcopy(fusion_model.state_dict())
            stage2_no_improvement = 0
            torch.save(
                {
                    "model_state_dict": stage2_best_state,
                    "stage1_model_state_dict": stage1_best_state,
                    "pretrained_model": PRETRAINED_YOLO_MODEL,
                    "labels": LABELS,
                    "feature_columns": FEATURE_COLUMNS,
                    "image_size": IMAGE_SIZE,
                    "linear_name": linear_name,
                    "image_feature_dim": image_feature_dim,
                    "normal_to_anomaly_ratio": NORMAL_TO_ANOMALY_RATIO,
                    "best_val_macro_f1": stage2_best_score,
                    "epoch": epoch + 1,
                },
                stage2_path,
            )
        else:
            stage2_no_improvement += 1

        if stage2_no_improvement >= STAGE2_PATIENCE:
            break

    if stage2_best_state is None:
        raise RuntimeError("Stage 2のベストモデルを保存できませんでした")

    fusion_model.load_state_dict(stage2_best_state)
    pd.DataFrame(stage2_history).to_csv(
        OUTPUT_DIR / "stage2_history_ratio_1to4.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 6. 検証データでの最終評価と予測CSV保存
    stage1_metrics, stage1_true, stage1_pred = validate_stage1(yolo_core, val_loader, criterion)
    stage2_metrics, stage2_true, stage2_pred, stage2_prob = validate_stage2(
        fusion_model, val_loader, criterion
    )

    summary_df = pd.DataFrame([
        {"model": "Stage 1: image only", **stage1_metrics},
        {"model": "Stage 2: image + metadata at classifier only", **stage2_metrics},
    ])
    print("\n=== Validation Summary ===")
    print(summary_df.to_string(index=False))

    print("\n=== Stage 2 Classification Report ===")
    print(
        classification_report(
            stage2_true,
            stage2_pred,
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(stage2_true, stage2_pred, labels=list(range(len(LABELS))))
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(
        cmap="Blues",
        values_format="d",
        ax=ax,
    )
    ax.set_title("Stage 2 validation confusion matrix")
    fig.tight_layout()
    cm_path = OUTPUT_DIR / "stage2_validation_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("保存:", cm_path)

    prediction_df = val_df.copy()
    prediction_df["validation_true_label"] = [ID_TO_LABEL[int(v)] for v in stage2_true]
    prediction_df["validation_predicted_label"] = [ID_TO_LABEL[int(v)] for v in stage2_pred]
    for class_id, label in ID_TO_LABEL.items():
        prediction_df[f"validation_prob_{label}"] = stage2_prob[:, class_id]
    prediction_df.drop(columns=["_resolved_image"], errors="ignore").to_csv(
        OUTPUT_DIR / "validation_predictions_ratio_1to4.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 7. 学習曲線の可視化・保存
    stage1_history_df = load_history_df(
        stage1_history,
        OUTPUT_DIR / "stage1_history_ratio_1to4.csv",
    )
    stage2_history_df = load_history_df(
        stage2_history,
        OUTPUT_DIR / "stage2_history_ratio_1to4.csv",
    )

    print("\n=== Stage 1 Tail ===")
    print(stage1_history_df.tail().to_string(index=False))
    print("\n=== Stage 2 Tail ===")
    print(stage2_history_df.tail().to_string(index=False))

    plot_stage_history(stage1_history_df, "Stage 1", OUTPUT_DIR)
    plot_stage_history(stage2_history_df, "Stage 2", OUTPUT_DIR)
    plot_stage_comparison_grid(stage1_history_df, stage2_history_df, OUTPUT_DIR)

    save_stage(stage1_history_df, "Stage 1", OUTPUT_DIR)
    save_stage(stage2_history_df, "Stage 2", OUTPUT_DIR)
    save_comparison(
        stage1_history_df,
        stage2_history_df,
        "val_macro_f1",
        "Stage 1 / Stage 2 Validation Macro-F1",
        "Macro-F1",
        "stage1_stage2_validation_macro_f1.png",
        OUTPUT_DIR,
    )
    save_comparison(
        stage1_history_df,
        stage2_history_df,
        "val_balanced_accuracy",
        "Stage 1 / Stage 2 Validation Balanced Accuracy",
        "Balanced Accuracy",
        "stage1_stage2_validation_balanced_accuracy.png",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
