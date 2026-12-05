from __future__ import annotations

import copy
import gc
import json
import math
import multiprocessing as mp
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from ultralytics import YOLO


SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_CSV_PATHS = {
    "x1": SCRIPT_DIR / "../datasets/horizontal/classify/v5/metadata/v5_euc.csv",
}
DATASET_ORDER = ["x1"]
SPLIT_BASE_DATASET = "x1"
DATASET_ROOT = SCRIPT_DIR.parent
OUTPUT_ROOT = SCRIPT_DIR / "../models/horizontal/classify/v5_dataset_feature_conditions"
PRETRAINED_YOLO_MODEL = "yolo11n-cls.pt"

IMAGE_COLUMN = "panel_image"
LABEL_COLUMN = "final_label"
GROUP_COLUMN = "source_image"
LABELS = ["normal", "cluster_disconnection", "hotspot"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = {i: label for label, i in LABEL_TO_ID.items()}
NORMAL_LABEL = "normal"
ANOMALY_LABELS = {"cluster_disconnection", "hotspot"}

# -----------------------------------------------------------------------------
# 学習したい特徴量条件をここに追加する。
# 値はCSVに存在する列名のリストにする。
# 画像のみの条件は空リスト [] を指定できる。
#
# similarity_max は実際のCSV列名に合わせて変更してください。
# 例:
#   "cosine_similarity_max"
#   "left_right_cosine_similarity_max"
# -----------------------------------------------------------------------------
FEATURE_CONDITIONS = {
    "euc": ["max_neighbor_euclidean_similarity"],
    "man": ["max_neighbor_manhattan_distance"],
    "pea": ["max_neighbor_pearson_distance"]
}

EVALUATION_EPOCHS = [300]
MAX_EPOCHS = max(EVALUATION_EPOCHS)
PARTIAL_LAST_N_LIST = [3]
SKIP_COMPLETED_RUNS = True
RESUME_INTERRUPTED_RUNS = True
RESUME_SAVE_INTERVAL = 5
NORMAL_TO_ANOMALY_RATIO = 4
IMAGE_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 8
VALIDATION_RATIO = 0.20
RANDOM_SEED = 42
HEAD_LEARNING_RATE = 1e-3
CNN_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
MIN_LEARNING_RATE = 1e-7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()
NON_BLOCKING = torch.cuda.is_available()
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# main()で設定する共有データ
DATASET_SPLITS: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}
SCALER_INFO: dict[str, dict] = {}
TOTAL_YOLO_BLOCKS = 0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_path(value: str) -> str:
    path = Path(str(value))
    return str((path if path.is_absolute() else DATASET_ROOT / path).resolve())


def all_required_feature_columns() -> list[str]:
    return sorted({column for columns in FEATURE_CONDITIONS.values() for column in columns})


def validate_feature_conditions() -> None:
    if not FEATURE_CONDITIONS:
        raise ValueError("FEATURE_CONDITIONS が空です")
    for name, columns in FEATURE_CONDITIONS.items():
        if not name or not isinstance(name, str):
            raise ValueError(f"特徴量条件名が不正です: {name!r}")
        if len(columns) != len(set(columns)):
            raise ValueError(f"{name}: 特徴量列が重複しています: {columns}")


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, low_memory=False)
    feature_columns = all_required_feature_columns()
    required = {IMAGE_COLUMN, LABEL_COLUMN, GROUP_COLUMN, *feature_columns}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(
            f"{path}: missing={sorted(missing)}\n"
            f"CSVの列名に合わせて FEATURE_CONDITIONS を修正してください。"
        )

    for column in [IMAGE_COLUMN, LABEL_COLUMN, GROUP_COLUMN]:
        df[column] = df[column].where(df[column].notna(), "").astype(str).str.strip()

    df = df[
        df[LABEL_COLUMN].isin(LABELS)
        & df[GROUP_COLUMN].ne("")
        & df[IMAGE_COLUMN].ne("")
    ].copy()

    df["_resolved_image"] = df[IMAGE_COLUMN].map(resolve_path)
    exists = df["_resolved_image"].map(lambda value: Path(value).is_file())
    if (~exists).any():
        print(f"[WARNING] {path.name}: image missing={(~exists).sum():,}")
    df = df[exists].copy()

    for column in feature_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # 条件ごとに欠損行を除外すると検証データが変わるため、全条件で共通の行を使用する。
    if feature_columns:
        bad = df[feature_columns].isna().any(axis=1)
        if bad.any():
            print(f"[WARNING] {path.name}: feature missing={bad.sum():,}")
        df = df[~bad].copy()

    return df.reset_index(drop=True)


def group_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_ratio = df[LABEL_COLUMN].value_counts(normalize=True).reindex(LABELS, fill_value=0)
    best = None

    for trial in range(500):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=VALIDATION_RATIO,
            random_state=RANDOM_SEED + trial,
        )
        train_idx, val_idx = next(splitter.split(df, groups=df[GROUP_COLUMN]))
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        train_counts = train_df[LABEL_COLUMN].value_counts().reindex(LABELS, fill_value=0)
        val_counts = val_df[LABEL_COLUMN].value_counts().reindex(LABELS, fill_value=0)
        score = (
            int(train_counts.eq(0).sum() + val_counts.eq(0).sum()) * 1000
            + float(abs(val_counts / len(val_df) - overall_ratio).sum())
        )
        if best is None or score < best[0]:
            best = (score, train_idx, val_idx)

    if best is None:
        raise RuntimeError("グループ分割に失敗しました")
    return (
        df.iloc[best[1]].copy().reset_index(drop=True),
        df.iloc[best[2]].copy().reset_index(drop=True),
    )


normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
plain_transform = transforms.Compose([transforms.ToTensor(), normalize])
train_transform = transforms.Compose(
    [transforms.ColorJitter(brightness=0.05, contrast=0.05), transforms.ToTensor(), normalize]
)


class PanelDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, feature_columns: list[str]):
        self.df = df.reset_index(drop=True).copy()
        self.transform = transform
        self.feature_columns = list(feature_columns)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        path = Path(row["_resolved_image"])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(path)

        height, width = image.shape[:2]
        interpolation = cv2.INTER_AREA if max(height, width) > IMAGE_SIZE else cv2.INTER_LINEAR
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interpolation)
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        if self.feature_columns:
            metadata = row[self.feature_columns].to_numpy(dtype=np.float32)
        else:
            metadata = np.empty((0,), dtype=np.float32)

        return (
            self.transform(image),
            torch.from_numpy(metadata),
            torch.tensor(LABEL_TO_ID[row[LABEL_COLUMN]], dtype=torch.long),
            str(path),
        )


class RatioSampler(Sampler[int]):
    def __init__(self, labels):
        labels = np.asarray(labels)
        self.normal = np.flatnonzero(labels == NORMAL_LABEL)
        self.anomaly = np.flatnonzero(np.isin(labels, list(ANOMALY_LABELS)))
        self.epoch = 0
        self.n_normal = len(self.anomaly) * NORMAL_TO_ANOMALY_RATIO
        if not len(self.normal) or not len(self.anomaly):
            raise ValueError("normal/anomaly missing")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.anomaly) + self.n_normal

    def __iter__(self):
        rng = np.random.default_rng(RANDOM_SEED + self.epoch)
        normal = rng.choice(
            self.normal,
            self.n_normal,
            replace=self.n_normal > len(self.normal),
        )
        indices = np.concatenate([self.anomaly, normal])
        rng.shuffle(indices)
        return iter(indices.tolist())


def find_last_linear(module: nn.Module):
    linears = [(name, layer) for name, layer in module.named_modules() if isinstance(layer, nn.Linear)]
    if not linears:
        raise RuntimeError("Linear missing")
    return linears[-1]


class YOLOFeatureExtractor(nn.Module):
    def __init__(self, last_n: int):
        super().__init__()
        self.image_model = YOLO(PRETRAINED_YOLO_MODEL).model
        _, self.target_linear = find_last_linear(self.image_model)
        self.feature_dim = self.target_linear.in_features
        self.captured = None
        self.target_linear.register_forward_pre_hook(self._hook)

        for parameter in self.image_model.parameters():
            parameter.requires_grad = False

        blocks = list(self.image_model.model)
        self.total_blocks = len(blocks)
        if not 1 <= last_n <= len(blocks):
            raise ValueError(last_n)

        self.trainable_blocks = blocks[-last_n:]
        for block in self.trainable_blocks:
            for parameter in block.parameters():
                parameter.requires_grad = True

        # 元の分類器は特徴抽出にだけ使い、分類器自体は更新しない。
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


class FusionHead(nn.Module):
    def __init__(self, image_dim: int, metadata_dim: int):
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
            classifier_input_dim = image_dim + 32
        else:
            self.meta = None
            classifier_input_dim = image_dim

        self.cls = nn.Sequential(
            nn.Linear(classifier_input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, len(LABELS)),
        )

    def forward(self, image_features: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        if self.meta is None:
            fused = image_features
        else:
            fused = torch.cat([image_features, self.meta(metadata)], dim=1)
        return self.cls(fused)


class FullModel(nn.Module):
    def __init__(self, extractor: nn.Module, head: nn.Module):
        super().__init__()
        self.extractor = extractor
        self.head = head

    def forward(self, image: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.head(self.extractor(image), metadata)


def metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def cnn_condition(last_n: int) -> str:
    return f"last{last_n}"


def run_name(dataset: str, feature_condition: str, last_n: int) -> str:
    return (
        f"{dataset}_features-{feature_condition}_{cnn_condition(last_n)}_"
        f"maxepochs{MAX_EPOCHS}_ratio1to{NORMAL_TO_ANOMALY_RATIO}"
    )


def existing_result(dataset, feature_condition, last_n, budget, out):
    candidates = [out / f"epochs{budget}" / "metrics.json"]
    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            data.setdefault("dataset_name", dataset)
            data.setdefault("feature_condition", feature_condition)
            data.setdefault("feature_columns", FEATURE_CONDITIONS[feature_condition])
            data.setdefault("cnn_condition", cnn_condition(last_n))
            data.setdefault("requested_epochs", budget)
            return data
    return None


def run_experiment(dataset: str, feature_condition: str, last_n: int):
    feature_columns = FEATURE_CONDITIONS[feature_condition]
    split = DATASET_SPLITS[dataset][feature_condition]
    train_df, val_df = split["train"], split["val"]
    name = run_name(dataset, feature_condition, last_n)
    out = OUTPUT_ROOT / dataset / feature_condition / name
    out.mkdir(parents=True, exist_ok=True)

    results = {
        epoch: existing_result(dataset, feature_condition, last_n, epoch, out)
        for epoch in EVALUATION_EPOCHS
    }
    results = {key: value for key, value in results.items() if value is not None}
    if SKIP_COMPLETED_RUNS and len(results) == len(EVALUATION_EPOCHS):
        print("SKIP ALL:", name)
        return [results[epoch] for epoch in EVALUATION_EPOCHS]

    seed_everything(RANDOM_SEED)
    sampler = RatioSampler(train_df[LABEL_COLUMN].to_numpy())
    extractor = YOLOFeatureExtractor(last_n).to(DEVICE)
    head = FusionHead(extractor.feature_dim, len(feature_columns)).to(DEVICE)
    model = FullModel(extractor, head).to(DEVICE)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in extractor.parameters() if p.requires_grad],
                "lr": CNN_LEARNING_RATE,
            },
            {"params": head.parameters(), "lr": HEAD_LEARNING_RATE},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=MIN_LEARNING_RATE,
    )
    amp_scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    loader_options = {
        "num_workers": NUM_WORKERS,
        "pin_memory": torch.cuda.is_available(),
    }
    if NUM_WORKERS > 0:
        loader_options.update({"persistent_workers": True, "prefetch_factor": 2})

    train_loader = DataLoader(
        PanelDataset(train_df, train_transform, feature_columns),
        batch_size=BATCH_SIZE,
        sampler=sampler,
        **loader_options,
    )
    val_loader = DataLoader(
        PanelDataset(val_df, plain_transform, feature_columns),
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_options,
    )
    criterion = nn.CrossEntropyLoss()

    @torch.inference_mode()
    def evaluate():
        model.eval()
        loss_sum = 0.0
        y_true, y_pred, probabilities = [], [], []
        for image, metadata, label, _ in val_loader:
            image = image.to(DEVICE, non_blocking=NON_BLOCKING)
            metadata = metadata.to(DEVICE, non_blocking=NON_BLOCKING)
            label = label.to(DEVICE, non_blocking=NON_BLOCKING)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                logits = model(image, metadata)
                loss = criterion(logits, label)
            loss_sum += loss.item() * len(label)
            y_true.extend(label.cpu().tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())
            probabilities.extend(torch.softmax(logits, 1).float().cpu().tolist())

        values = metrics(y_true, y_pred)
        values["loss"] = loss_sum / len(y_true)
        return values, np.asarray(y_true), np.asarray(y_pred), np.asarray(probabilities)

    history = []
    best_score = -math.inf
    best_state = None
    best_epoch = None
    start_epoch = 0
    elapsed_before = 0.0
    resume = out / "resume_latest.pt"

    if RESUME_INTERRUPTED_RUNS and resume.is_file():
        checkpoint = torch.load(resume, map_location=DEVICE, weights_only=False)
        compatible = (
            checkpoint.get("batch_size") == BATCH_SIZE
            and checkpoint.get("num_workers") == NUM_WORKERS
            and checkpoint.get("max_epochs") == MAX_EPOCHS
            and checkpoint.get("feature_columns") == feature_columns
        )
        if compatible:
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            amp_scaler.load_state_dict(checkpoint["amp"])
            history = checkpoint["history"]
            best_score = checkpoint["best_score"]
            best_state = checkpoint["best_state"]
            best_epoch = checkpoint["best_epoch"]
            start_epoch = checkpoint["epoch"]
            elapsed_before = checkpoint.get("elapsed", 0.0)
            print(f"RESUME: {name} epoch {start_epoch}")
        else:
            print("IGNORE incompatible resume:", resume)

    started = time.time()

    def save_resume(epoch: int) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "amp": amp_scaler.state_dict(),
                "history": history,
                "best_score": best_score,
                "best_state": best_state,
                "best_epoch": best_epoch,
                "epoch": epoch,
                "elapsed": elapsed_before + time.time() - started,
                "batch_size": BATCH_SIZE,
                "num_workers": NUM_WORKERS,
                "max_epochs": MAX_EPOCHS,
                "feature_condition": feature_condition,
                "feature_columns": feature_columns,
            },
            resume,
        )

    def save_budget(budget: int):
        if best_state is None:
            raise RuntimeError("best_state がありません")

        directory = out / f"epochs{budget}"
        directory.mkdir(parents=True, exist_ok=True)
        current_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        values, y_true, y_pred, probabilities = evaluate()

        report = classification_report(
            y_true,
            y_pred,
            labels=range(len(LABELS)),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )
        pd.DataFrame(report).T.to_csv(
            directory / "classification_report.csv", encoding="utf-8-sig"
        )

        predictions = val_df.copy()
        predictions["validation_true_label"] = [ID_TO_LABEL[int(v)] for v in y_true]
        predictions["validation_predicted_label"] = [ID_TO_LABEL[int(v)] for v in y_pred]
        for class_id, label_name in ID_TO_LABEL.items():
            predictions[f"validation_prob_{label_name}"] = probabilities[:, class_id]
        predictions.drop(columns=["_resolved_image"], errors="ignore").to_csv(
            directory / "validation_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(history).to_csv(
            directory / "history.csv", index=False, encoding="utf-8-sig"
        )

        torch.save(
            {
                "model_state_dict": best_state,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_score,
                "feature_condition": feature_condition,
                "feature_columns": feature_columns,
                "scaler": SCALER_INFO[feature_condition],
            },
            directory / "best.pt",
        )

        per_class = {
            f"{label}_{key.replace('-score', '')}": report[label][key]
            for label in LABELS
            for key in ["precision", "recall", "f1-score"]
        }
        summary = {
            "dataset_name": dataset,
            "feature_condition": feature_condition,
            "feature_columns": feature_columns,
            "metadata_dim": len(feature_columns),
            "cnn_condition": cnn_condition(last_n),
            "requested_epochs": budget,
            "trained_epochs": budget,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_score,
            "final_val_macro_f1": values["macro_f1"],
            "final_val_balanced_accuracy": values["balanced_accuracy"],
            "final_val_loss": values["loss"],
            "samples_per_epoch": len(sampler),
            "steps_per_epoch": math.ceil(len(sampler) / BATCH_SIZE),
            "total_optimizer_steps": math.ceil(len(sampler) / BATCH_SIZE) * budget,
            "elapsed_minutes": (elapsed_before + time.time() - started) / 60,
            "run_name": name,
            **per_class,
        }
        (directory / "metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        model.load_state_dict(current_state)
        return summary

    for epoch in range(start_epoch, MAX_EPOCHS):
        epoch_started = time.time()
        sampler.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        y_true, y_pred = [], []

        for batch_index, (image, metadata, label, _) in enumerate(train_loader, 1):
            if batch_index == 1 or batch_index % 50 == 0 or batch_index == len(train_loader):
                print(f"  {name}: batch {batch_index}/{len(train_loader)}", flush=True)

            image = image.to(DEVICE, non_blocking=NON_BLOCKING)
            metadata = metadata.to(DEVICE, non_blocking=NON_BLOCKING)
            label = label.to(DEVICE, non_blocking=NON_BLOCKING)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                logits = model(image, metadata)
                loss = criterion(logits, label)

            amp_scaler.scale(loss).backward()
            amp_scaler.step(optimizer)
            amp_scaler.update()
            loss_sum += loss.item() * len(label)
            y_true.extend(label.cpu().tolist())
            y_pred.extend(logits.argmax(1).detach().cpu().tolist())

        train_values = metrics(y_true, y_pred)
        val_values, _, _, _ = evaluate()
        scheduler.step(val_values["macro_f1"])
        current_epoch = epoch + 1
        seconds = time.time() - epoch_started
        history.append(
            {
                "epoch": current_epoch,
                "train_loss": loss_sum / len(y_true),
                "train_macro_f1": train_values["macro_f1"],
                "val_loss": val_values["loss"],
                "val_macro_f1": val_values["macro_f1"],
                "val_balanced_accuracy": val_values["balanced_accuracy"],
                "epoch_seconds": seconds,
            }
        )
        print(
            f"{name} {current_epoch:03d}/{MAX_EPOCHS} "
            f"F1={val_values['macro_f1']:.4f} "
            f"BA={val_values['balanced_accuracy']:.4f} time={seconds:.1f}s",
            flush=True,
        )

        if val_values["macro_f1"] > best_score + 1e-6:
            best_score = val_values["macro_f1"]
            best_epoch = current_epoch
            best_state = copy.deepcopy(model.state_dict())

        if current_epoch % RESUME_SAVE_INTERVAL == 0:
            save_resume(current_epoch)

        if current_epoch in EVALUATION_EPOCHS:
            if not (SKIP_COMPLETED_RUNS and current_epoch in results):
                results[current_epoch] = save_budget(current_epoch)
            save_resume(current_epoch)

    if all(epoch in results for epoch in EVALUATION_EPOCHS):
        resume.unlink(missing_ok=True)

    del model, extractor, head, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [results[epoch] for epoch in EVALUATION_EPOCHS]


def main() -> None:
    global DATASET_SPLITS, SCALER_INFO, TOTAL_YOLO_BLOCKS

    validate_feature_conditions()
    if SPLIT_BASE_DATASET not in DATASET_CSV_PATHS:
        raise KeyError(
            f"SPLIT_BASE_DATASET={SPLIT_BASE_DATASET!r} が DATASET_CSV_PATHS にありません"
        )

    print(
        "PyTorch:", torch.__version__,
        "DEVICE:", DEVICE,
        "AMP:", USE_AMP,
        "workers:", NUM_WORKERS,
        "batch:", BATCH_SIZE,
    )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("feature conditions:")
    for name, columns in FEATURE_CONDITIONS.items():
        print(f"  {name}: {columns if columns else '[image only]'}")

    seed_everything(RANDOM_SEED)
    frames = {name: load_dataset(path) for name, path in DATASET_CSV_PATHS.items()}
    for name, df in frames.items():
        print(name, len(df), df[LABEL_COLUMN].value_counts().to_dict())

    base_train, shared_val = group_split(frames[SPLIT_BASE_DATASET])
    train_groups = set(base_train[GROUP_COLUMN])
    val_groups = set(shared_val[GROUP_COLUMN])
    assert train_groups.isdisjoint(val_groups)

    DATASET_SPLITS = {}
    SCALER_INFO = {}
    for feature_condition, feature_columns in FEATURE_CONDITIONS.items():
        if feature_columns:
            feature_scaler = StandardScaler().fit(
                base_train[feature_columns].to_numpy(np.float32)
            )
            SCALER_INFO[feature_condition] = {
                "feature_columns": feature_columns,
                "mean": feature_scaler.mean_.tolist(),
                "scale": feature_scaler.scale_.tolist(),
            }
        else:
            feature_scaler = None
            SCALER_INFO[feature_condition] = {
                "feature_columns": [],
                "mean": [],
                "scale": [],
            }

        for dataset_name, df in frames.items():
            train_df = df[df[GROUP_COLUMN].isin(train_groups)].copy().reset_index(drop=True)
            val_df = shared_val.copy().reset_index(drop=True)

            if feature_scaler is not None:
                train_df.loc[:, feature_columns] = feature_scaler.transform(
                    train_df[feature_columns].to_numpy(np.float32)
                )
                val_df.loc[:, feature_columns] = feature_scaler.transform(
                    val_df[feature_columns].to_numpy(np.float32)
                )

            DATASET_SPLITS.setdefault(dataset_name, {})[feature_condition] = {
                "train": train_df,
                "val": val_df,
            }

    probe = YOLOFeatureExtractor(1)
    TOTAL_YOLO_BLOCKS = probe.total_blocks
    del probe

    specs = [
        (dataset, feature_condition, last_n)
        for dataset in DATASET_ORDER
        for feature_condition in FEATURE_CONDITIONS
        for last_n in PARTIAL_LAST_N_LIST
    ]
    results = []
    print("training runs:", len(specs), flush=True)

    summary_keys = [
        "dataset_name",
        "feature_condition",
        "cnn_condition",
        "requested_epochs",
    ]
    for index, (dataset, feature_condition, last_n) in enumerate(specs, 1):
        print(
            f"\n{'=' * 80}\n"
            f"RUN {index}/{len(specs)} dataset={dataset} "
            f"features={feature_condition} last{last_n}\n"
            f"{'=' * 80}",
            flush=True,
        )
        results.extend(run_experiment(dataset, feature_condition, last_n))
        summary = pd.DataFrame(results).drop_duplicates(summary_keys, keep="last")
        summary.to_csv(
            OUTPUT_ROOT / "comparison_summary_in_progress.csv",
            index=False,
            encoding="utf-8-sig",
        )

    pd.DataFrame(results).drop_duplicates(summary_keys, keep="last").to_csv(
        OUTPUT_ROOT / "comparison_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("ALL COMPLETE", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
