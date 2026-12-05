#!/usr/bin/env python3
"""
YOLO分類モデルの分類器直前特徴を使い、基準パネルと左右4近傍との距離・類似度を計算してCSVへ追加する。

既存列は保持し、各近傍の値に加えて、各指標の4近傍内での最大・平均・最小も記録する。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

NEIGHBORS = ("left2", "left1", "right1", "right2")
REQUIRED_COLUMNS = ("panel_image",) + tuple(f"{n}_panel_image" for n in NEIGHBORS)
METRICS = (
    "euclidean_distance",
    "euclidean_similarity",
    "normalized_euclidean_distance",
    "manhattan_distance",
    "pearson_distance",
)
AGGREGATIONS = ("max", "mean", "min")


def pair_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """同じ次元の2特徴ベクトルから複数の距離・類似度を計算する。"""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"特徴次元が一致しません: {a.shape} != {b.shape}")

    diff = a - b
    euclidean = float(np.linalg.norm(diff))
    manhattan = float(np.abs(diff).sum())

    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm > 0.0 and b_norm > 0.0:
        normalized_euclidean = float(np.linalg.norm(a / a_norm - b / b_norm))
    else:
        normalized_euclidean = math.nan

    a_centered = a - a.mean()
    b_centered = b - b.mean()
    pearson_denom = float(np.linalg.norm(a_centered) * np.linalg.norm(b_centered))
    if pearson_denom > 0.0:
        pearson_correlation = float(np.dot(a_centered, b_centered) / pearson_denom)
        pearson_correlation = float(np.clip(pearson_correlation, -1.0, 1.0))
        pearson_distance = 1.0 - pearson_correlation
    else:
        pearson_distance = math.nan

    return {
        "euclidean_distance": euclidean,
        "euclidean_similarity": 1.0 / (1.0 + euclidean),
        "normalized_euclidean_distance": normalized_euclidean,
        "manhattan_distance": manhattan,
        "pearson_distance": pearson_distance,
    }


def aggregate_metric_values(values: list[float]) -> dict[str, float]:
    """欠損・NaNを除外して最大、平均、最小を返す。値がなければNaN。"""
    valid = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    if valid.size == 0:
        return {"max": math.nan, "mean": math.nan, "min": math.nan}
    return {
        "max": float(valid.max()),
        "mean": float(valid.mean()),
        "min": float(valid.min()),
    }


def format_number(value: float) -> str:
    return "" if not math.isfinite(value) else f"{value:.10g}"


def resolve_image_path(raw: str, csv_dir: Path, dataset_root: Path | None) -> Path:
    """CSV内の絶対・相対パスを実在する画像パスへ解決する。"""
    path = Path(raw)
    if path.is_absolute():
        return path

    candidates: list[Path] = []
    if dataset_root is not None:
        candidates.append(dataset_root / path)
    candidates.extend((csv_dir / path, Path.cwd() / path))

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


class FeatureExtractor:
    """Ultralytics YOLO分類モデルから指定層または分類器直前の特徴を取得する。"""

    def __init__(
        self,
        weights: Path,
        imgsz: int,
        device: str,
        cache_size: int,
        resize_mode: str,
        feature_layer: str | None,
    ) -> None:
        try:
            import cv2
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "依存関係が不足しています。"
                "pip install ultralytics torch opencv-python numpy を実行してください"
            ) from exc

        self.cv2 = cv2
        self.torch = torch
        self.imgsz = imgsz
        self.resize_mode = resize_mode

        yolo = YOLO(str(weights))
        self.model = yolo.model.eval()
        selected_device = device if device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected_device)
        self.model.to(self.device)

        modules = dict(self.model.named_modules())
        self.captured = None
        self.linear = None

        if feature_layer:
            if feature_layer not in modules:
                examples = ", ".join(list(modules)[-12:])
                raise RuntimeError(
                    f"特徴層が見つかりません: {feature_layer}. モデル末尾の層例: {examples}"
                )
            self.layer_name = feature_layer
            self.feature_module = modules[feature_layer]
            self.hook = self.feature_module.register_forward_hook(self._capture_output)
        else:
            linear_layers = [
                (name, module)
                for name, module in modules.items()
                if isinstance(module, torch.nn.Linear)
            ]
            if not linear_layers:
                raise RuntimeError("モデル内にLinear分類器が見つかりません")
            self.layer_name, self.linear = linear_layers[-1]
            self.hook = self.linear.register_forward_pre_hook(self._capture_input)

        self.cache_size = max(0, cache_size)
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.last_feature_dimension: int | None = None

    def _capture_input(self, _module, inputs) -> None:
        self.captured = inputs[0].detach()

    def _capture_output(self, _module, _inputs, output) -> None:
        if isinstance(output, (tuple, list)):
            output = output[0]
        self.captured = output.detach()

    def _resize_before_tensor(self, image: np.ndarray) -> np.ndarray:
        """RULE.mdに従い、tensor化する前にcv2.resizeで画像を整形する。"""
        cv2 = self.cv2
        size = self.imgsz

        if self.resize_mode == "stretch":
            return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)

        height, width = image.shape[:2]
        scale = max(size / width, size / height)
        new_width = max(size, int(round(width * scale)))
        new_height = max(size, int(round(height * scale)))
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        x1 = (new_width - size) // 2
        y1 = (new_height - size) // 2
        return resized[y1:y1 + size, x1:x1 + size]

    def _to_tensor(self, rgb_image: np.ndarray):
        # HWC uint8 RGB -> BCHW float32。リサイズはこの処理より前に完了している。
        tensor = self.torch.from_numpy(np.ascontiguousarray(rgb_image)).permute(2, 0, 1)
        tensor = tensor.float().div_(255.0)
        mean = self.torch.tensor((0.485, 0.456, 0.406), dtype=tensor.dtype).view(3, 1, 1)
        std = self.torch.tensor((0.229, 0.224, 0.225), dtype=tensor.dtype).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor.unsqueeze(0).to(self.device)

    def __call__(self, image_path: Path) -> np.ndarray:
        key = str(image_path)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if not image_path.is_file():
            raise FileNotFoundError(str(image_path))

        bgr = self.cv2.imread(str(image_path), self.cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"画像を読み込めません: {image_path}")
        rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        rgb = self._resize_before_tensor(rgb)
        model_input = self._to_tensor(rgb)

        self.captured = None
        with self.torch.inference_mode():
            _ = self.model(model_input)
        if self.captured is None:
            raise RuntimeError(f"特徴を取得できませんでした: {self.layer_name}")

        feature = self.captured[0].float()
        if feature.ndim == 3:
            # CHWなら空間方向だけを平均し、C次元ベクトルにする。
            feature = feature.mean(dim=(1, 2))
        else:
            feature = feature.reshape(-1)
        vector = feature.cpu().numpy().reshape(-1)
        self.last_feature_dimension = int(vector.size)

        if self.cache_size:
            self.cache[key] = vector
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return vector

    @property
    def feature_dimension(self) -> int | None:
        if self.linear is not None:
            return int(getattr(self.linear, "in_features", 0)) or self.last_feature_dimension
        return self.last_feature_dimension


def added_columns() -> list[str]:
    """CSVへ追加する列名を順番どおりに返す。"""
    columns: list[str] = []
    for neighbor in NEIGHBORS:
        columns.extend(f"{neighbor}_{metric}" for metric in METRICS)
    for metric in METRICS:
        columns.extend(f"{agg}_neighbor_{metric}" for agg in AGGREGATIONS)
    columns.extend(
        (
            "distance_valid_neighbor_count",
            "distance_feature_dimension",
            "distance_feature_layer",
            "distance_error",
        )
    )
    return columns


def process(args: argparse.Namespace) -> int:
    source = args.input_csv.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.overwrite and args.output:
        raise ValueError("--overwrite と --output は同時指定できません")

    suffix = "_distance_test.csv" if args.test_run else "_with_distances.csv"
    destination = (
        source
        if args.overwrite
        else (args.output.resolve() if args.output else source.with_name(source.stem + suffix))
    )
    temporary = destination.with_name(destination.name + ".tmp")

    extractor = FeatureExtractor(
        weights=args.weights,
        imgsz=args.imgsz,
        device=args.device,
        cache_size=args.cache_size,
        resize_mode=args.resize_mode,
        feature_layer=args.feature_layer,
    )

    processed_rows = 0
    empty_neighbors = 0
    failed_calculations = 0
    row_limit = args.test_rows if args.test_run else None

    try:
        with source.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.DictReader(input_file)
            if not reader.fieldnames:
                raise ValueError("CSVヘッダーがありません")

            missing_columns = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
            if missing_columns:
                raise ValueError("必要な列がありません: " + ", ".join(missing_columns))

            output_columns = list(reader.fieldnames)
            for column in added_columns():
                if column not in output_columns:
                    output_columns.append(column)

            temporary.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open("w", encoding="utf-8-sig", newline="") as output_file:
                writer = csv.DictWriter(output_file, fieldnames=output_columns)
                writer.writeheader()

                for row in reader:
                    if row_limit is not None and processed_rows >= row_limit:
                        break

                    errors: list[str] = []
                    values_by_metric: dict[str, list[float]] = {metric: [] for metric in METRICS}
                    valid_neighbor_count = 0

                    try:
                        center_path = resolve_image_path(
                            row["panel_image"], source.parent, args.dataset_root
                        )
                        center_feature = extractor(center_path)
                    except Exception as exc:
                        center_feature = None
                        errors.append(f"panel_image: {exc}")
                        failed_calculations += 1

                    for neighbor in NEIGHBORS:
                        path_column = f"{neighbor}_panel_image"
                        raw_path = (row.get(path_column) or "").strip()

                        if not raw_path:
                            empty_neighbors += 1
                            for metric in METRICS:
                                row[f"{neighbor}_{metric}"] = ""
                            continue

                        try:
                            if center_feature is None:
                                raise RuntimeError("基準画像の特徴取得失敗")
                            neighbor_path = resolve_image_path(
                                raw_path, source.parent, args.dataset_root
                            )
                            neighbor_feature = extractor(neighbor_path)
                            calculated = pair_metrics(center_feature, neighbor_feature)
                            valid_neighbor_count += 1

                            for metric, value in calculated.items():
                                row[f"{neighbor}_{metric}"] = format_number(value)
                                if math.isfinite(value):
                                    values_by_metric[metric].append(value)
                        except Exception as exc:
                            failed_calculations += 1
                            errors.append(f"{neighbor}: {exc}")
                            for metric in METRICS:
                                row[f"{neighbor}_{metric}"] = ""
                            if args.strict:
                                raise

                    # 各指標について、利用可能な左右4近傍の最大・平均・最小を追加する。
                    for metric in METRICS:
                        aggregates = aggregate_metric_values(values_by_metric[metric])
                        for aggregation, value in aggregates.items():
                            row[f"{aggregation}_neighbor_{metric}"] = format_number(value)

                    row["distance_valid_neighbor_count"] = valid_neighbor_count
                    row["distance_feature_dimension"] = extractor.feature_dimension or ""
                    row["distance_feature_layer"] = extractor.layer_name
                    row["distance_error"] = " | ".join(errors)
                    writer.writerow(row)

                    processed_rows += 1
                    if processed_rows % args.log_every == 0:
                        print(f"処理済み: {processed_rows:,}行", file=sys.stderr)

        os.replace(temporary, destination)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    print(f"処理行数: {processed_rows:,}")
    print(f"空の近傍: {empty_neighbors:,}")
    print(f"画像/推論エラー: {failed_calculations:,}")
    print(f"特徴層: {extractor.layer_name} ({extractor.feature_dimension}次元)")
    print(f"出力先: {destination}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="パス修正済みCSV")
    parser.add_argument("--weights", type=Path, required=True, help="学習済みYOLO分類モデル .pt")
    parser.add_argument("-o", "--output", type=Path, help="出力CSV")
    parser.add_argument("--overwrite", action="store_true", help="入力CSVを安全に上書き")
    parser.add_argument("--dataset-root", type=Path, help="CSV内相対パスの基準ディレクトリ")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument(
        "--resize-mode",
        choices=("stretch", "center-crop"),
        default="stretch",
        help="cv2でtensor化前に行う画像整形。既定値はCSVと同じstretch",
    )
    parser.add_argument(
        "--feature-layer",
        help="任意のnamed_modules層。省略時は最後のLinear分類器への入力",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0 など")
    parser.add_argument("--cache-size", type=int, default=10000)
    parser.add_argument("--test-run", action="store_true", help="先頭の少数行だけ処理")
    parser.add_argument("--test-rows", type=int, default=100)
    parser.add_argument("--strict", action="store_true", help="最初のエラーで停止")
    parser.add_argument("--log-every", type=int, default=500)
    return parser


if __name__ == "__main__":
    try:
        raise SystemExit(process(build_parser().parse_args()))
    except Exception as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        raise SystemExit(1)
