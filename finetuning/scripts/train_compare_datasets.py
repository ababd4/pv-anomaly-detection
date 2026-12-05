#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2つのYOLOデータセットを、指定したepoch数ごとに独立して学習し、
各モデルをval splitで評価して、CSV/JSON/グラフを保存するスクリプト。

想定ディレクトリ例:
project/
├─ train_compare.py
├─ yolo26n.pt
└─ datasets/
   ├─ v2_2425/
   │  └─ data.yaml
   └─ v2_242526/
      └─ data.yaml

実行例:
    python train_compare.py
    python train_compare.py --model ../yolo26n.pt --device 0
    python train_compare.py --datasets v2_2425=./datasets/v2_2425/data.yaml v2_242526=./datasets/v2_242526/data.yaml

必要パッケージ:
    pip install ultralytics pandas matplotlib

重要:
- epoch=0 は学習を行わず、初期モデル（事前学習済みモデル）をそのままval評価します。
- 1, 10, 50, ... epochは、すべて同じ初期モデルから独立して学習します。
- 比較の公平性のため、同じseed、画像サイズ、batch等を使用します。
- 既に完了済みでsummary.jsonと重みが残っている実験は、既定では再利用します。
- data.yaml内のvalが正しく設定されている必要があります。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from ultralytics import YOLO


DEFAULT_DATASETS: Dict[str, str] = {
    "v2_2425": "datasets/vertical/detect/v2_2425/data.yaml",
    "v2_242526": "datasets/vertical/detect/v2_242526/data.yaml",
}
DEFAULT_EPOCHS: Tuple[int, ...] = (0, 10, 25, 50, 100, 200, 300, 400, 500)


@dataclass
class ExperimentResult:
    dataset: str
    data_yaml: str
    epochs: int
    status: str
    run_dir: str = ""
    best_model: str = ""
    last_model: str = ""
    evaluated_model: str = ""
    precision: float = math.nan
    recall: float = math.nan
    map50: float = math.nan
    map50_95: float = math.nan
    fitness: float = math.nan
    train_seconds: float = math.nan
    val_seconds: float = math.nan
    error: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="複数データセット × 複数epochでYOLOを学習・val評価・グラフ化します。"
    )
    parser.add_argument("--model", default="yolo26n.pt", help="学習開始時の重み (.pt)")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[f"{k}={v}" for k, v in DEFAULT_DATASETS.items()],
        metavar="NAME=DATA_YAML",
        help="例: v2_2425=datasets/v2_2425/data.yaml",
    )
    parser.add_argument("--epochs", nargs="+", type=int, default=list(DEFAULT_EPOCHS))
    parser.add_argument("--output", default="runs/epoch_comparison", help="結果の保存先")
    parser.add_argument("--device", default="0", help="例: 0 / 0,1 / cpu / mps")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--batch",
        type=float,
        default=16,
        help="正の整数、またはUltralytics対応時は -1 (自動batch)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=0, help="0で早期終了を無効化")
    parser.add_argument("--cache", action="store_true", help="画像をキャッシュ")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true", help="完了済み実験も再学習")
    parser.add_argument(
        "--continue-on-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="1実験が失敗しても残りを続行",
    )
    return parser.parse_args()


def parse_datasets(items: Iterable[str]) -> Dict[str, Path]:
    result: Dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"データセット指定は NAME=DATA_YAML 形式にしてください: {item}")
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"不正なデータセット指定です: {item}")
        if name in result:
            raise ValueError(f"データセット名が重複しています: {name}")
        result[name] = Path(path).expanduser().resolve()
    return result


def normalize_batch(value: Any) -> Any:
    """argparseのdefaultがint/floatのどちらでも安全にbatch値を整形。"""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def as_float(value: Any) -> float:
    """Tensor、NumPy scalar、Python数値などを安全にfloat化。"""
    if value is None:
        return math.nan
    try:
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def first_finite(*values: Any) -> float:
    for value in values:
        number = as_float(value)
        if math.isfinite(number):
            return number
    return math.nan


def extract_metrics(metrics: Any) -> Dict[str, float]:
    """Ultralyticsのバージョン差を吸収して検出指標を取得。"""
    results_dict = getattr(metrics, "results_dict", {}) or {}
    box = getattr(metrics, "box", None)

    precision = first_finite(
        results_dict.get("metrics/precision(B)"),
        results_dict.get("metrics/precision"),
        getattr(box, "mp", None),
    )
    recall = first_finite(
        results_dict.get("metrics/recall(B)"),
        results_dict.get("metrics/recall"),
        getattr(box, "mr", None),
    )
    map50 = first_finite(
        results_dict.get("metrics/mAP50(B)"),
        results_dict.get("metrics/mAP50"),
        getattr(box, "map50", None),
    )
    map50_95 = first_finite(
        results_dict.get("metrics/mAP50-95(B)"),
        results_dict.get("metrics/mAP50-95"),
        getattr(box, "map", None),
    )
    fitness = first_finite(results_dict.get("fitness"), getattr(metrics, "fitness", None))

    return {
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map50_95": map50_95,
        "fitness": fitness,
    }


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=True)


def load_completed(summary_path: Path) -> Optional[ExperimentResult]:
    if not summary_path.exists():
        return None
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        result = ExperimentResult(**data)
        model_path = Path(result.evaluated_model)
        if result.status == "completed" and model_path.exists():
            return result
    except Exception:
        return None
    return None


def find_run_dir(train_result: Any, expected_dir: Path) -> Path:
    save_dir = getattr(train_result, "save_dir", None)
    if save_dir:
        return Path(save_dir).resolve()
    trainer = getattr(train_result, "trainer", None)
    trainer_save_dir = getattr(trainer, "save_dir", None)
    if trainer_save_dir:
        return Path(trainer_save_dir).resolve()
    return expected_dir.resolve()


def copy_weight_if_exists(source: Path, destination: Path) -> str:
    if not source.exists():
        return ""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return str(destination.resolve())


def run_experiment(
    dataset_name: str,
    data_yaml: Path,
    epochs: int,
    args: argparse.Namespace,
    output_root: Path,
) -> ExperimentResult:
    run_name = f"{dataset_name}_e{epochs}"
    run_dir = output_root / "runs" / run_name
    summary_path = output_root / "summaries" / f"{run_name}.json"

    if not args.force:
        cached = load_completed(summary_path)
        if cached is not None:
            print(f"[SKIP] 完了済み: {run_name}")
            return cached

    if args.force and run_dir.exists():
        shutil.rmtree(run_dir)

    result = ExperimentResult(
        dataset=dataset_name,
        data_yaml=str(data_yaml),
        epochs=epochs,
        status="running",
        run_dir=str(run_dir.resolve()),
    )
    save_json(summary_path, asdict(result))

    print("\n" + "=" * 80)
    if epochs == 0:
        print(f"[EVAL PRETRAINED] dataset={dataset_name}, epochs=0 (学習なし)")
    else:
        print(f"[TRAIN] dataset={dataset_name}, epochs={epochs}")
    print("=" * 80)

    try:
        base_model_path = Path(args.model).expanduser().resolve()
        model_dir = output_root / "models" / dataset_name / f"epochs_{epochs}"

        if epochs == 0:
            # 学習をスキップし、事前学習済みモデルをそのまま配置して評価対象とする
            result.train_seconds = 0.0
            copied_pretrained = copy_weight_if_exists(base_model_path, model_dir / "pretrained.pt")
            result.best_model = copied_pretrained
            result.last_model = copied_pretrained
            eval_weight = copied_pretrained
        else:
            # 各epoch条件を同一初期重みから独立学習するため、毎回YOLOを作り直す。
            model = YOLO(str(base_model_path))

            train_start = time.perf_counter()
            train_result = model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=args.imgsz,
                batch=normalize_batch(args.batch),
                device=args.device,
                workers=args.workers,
                seed=args.seed,
                deterministic=args.deterministic,
                patience=args.patience,
                cache=args.cache,
                amp=args.amp,
                plots=args.plots,
                project=str((output_root / "runs").resolve()),
                name=run_name,
                exist_ok=True,
                pretrained=True,
                resume=False,
                val=True,
                save=True,
                verbose=True,
            )
            result.train_seconds = time.perf_counter() - train_start

            actual_run_dir = find_run_dir(train_result, run_dir)
            result.run_dir = str(actual_run_dir)
            source_best = actual_run_dir / "weights" / "best.pt"
            source_last = actual_run_dir / "weights" / "last.pt"

            # 比較で参照しやすいよう、モデルを集約フォルダにも保存。
            result.best_model = copy_weight_if_exists(source_best, model_dir / "best.pt")
            result.last_model = copy_weight_if_exists(source_last, model_dir / "last.pt")

            # 通常はbest.ptを評価。bestがなければlast.ptにフォールバック。
            eval_weight = result.best_model or result.last_model
            if not eval_weight:
                raise FileNotFoundError(
                    f"学習後の重みが見つかりません: {actual_run_dir / 'weights'}"
                )

        result.evaluated_model = eval_weight

        print(f"[VAL] {eval_weight}")
        eval_model = YOLO(eval_weight)
        val_start = time.perf_counter()
        metrics = eval_model.val(
            data=str(data_yaml),
            split="val",
            imgsz=args.imgsz,
            batch=normalize_batch(args.batch),
            device=args.device,
            workers=args.workers,
            plots=args.plots,
            project=str((output_root / "validation").resolve()),
            name=run_name,
            exist_ok=True,
            verbose=True,
        )
        result.val_seconds = time.perf_counter() - val_start

        extracted = extract_metrics(metrics)
        result.precision = extracted["precision"]
        result.recall = extracted["recall"]
        result.map50 = extracted["map50"]
        result.map50_95 = extracted["map50_95"]
        result.fitness = extracted["fitness"]
        result.status = "completed"

        print(
            f"[DONE] {run_name}: P={result.precision:.4f}, "
            f"R={result.recall:.4f}, mAP50={result.map50:.4f}, "
            f"mAP50-95={result.map50_95:.4f}"
        )

    except Exception as exc:
        result.status = "failed"
        result.error = f"{type(exc).__name__}: {exc}"
        print(f"[ERROR] {run_name}: {result.error}", file=sys.stderr)
        traceback.print_exc()
    finally:
        save_json(summary_path, asdict(result))
        try:
            del model
        except UnboundLocalError:
            pass
        try:
            del eval_model
        except UnboundLocalError:
            pass
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return result


def make_graphs(df: pd.DataFrame, graph_dir: Path) -> None:
    graph_dir.mkdir(parents=True, exist_ok=True)
    completed = df[df["status"] == "completed"].copy()
    if completed.empty:
        print("[WARN] 完了した実験がないため、グラフを作成できません。")
        return

    completed = completed.sort_values(["dataset", "epochs"])
    all_epochs = sorted(completed["epochs"].dropna().unique().tolist())

    metric_specs = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("map50", "mAP@0.5"),
        ("map50_95", "mAP@0.5:0.95"),
    ]

    # 指標ごとの比較グラフ
    for column, label in metric_specs:
        fig, ax = plt.subplots(figsize=(11, 6))
        for dataset, group in completed.groupby("dataset", sort=False):
            valid = group.dropna(subset=[column])
            ax.plot(valid["epochs"], valid[column], marker="o", linewidth=2, label=dataset)
        ax.set_title(f"Validation {label} by Epochs")
        ax.set_xlabel("Epochs")
        ax.set_ylabel(label)
        ax.set_xticks(all_epochs)
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylim(0.6, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(graph_dir / f"{column}_by_epochs.png", dpi=200)
        plt.close(fig)

    # 4指標を1枚に集約
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
    for ax, (column, label) in zip(axes.flat, metric_specs):
        for dataset, group in completed.groupby("dataset", sort=False):
            valid = group.dropna(subset=[column])
            ax.plot(valid["epochs"], valid[column], marker="o", linewidth=2, label=dataset)
        ax.set_title(label)
        ax.set_xlabel("Epochs")
        ax.set_ylabel("Score")
        ax.set_xticks(all_epochs)
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylim(0.8, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("YOLO Validation Metrics: Dataset and Epoch Comparison", fontsize=16)
    fig.tight_layout()
    fig.savefig(graph_dir / "all_metrics_by_epochs.png", dpi=200)
    plt.close(fig)

    # データセット間の差分。v2_242526 - v2_2425
    datasets = list(completed["dataset"].drop_duplicates())
    if len(datasets) == 2:
        left_name, right_name = datasets[0], datasets[1]
        left = completed[completed["dataset"] == left_name].set_index("epochs")
        right = completed[completed["dataset"] == right_name].set_index("epochs")
        common_epochs = sorted(set(left.index) & set(right.index))
        if common_epochs:
            fig, ax = plt.subplots(figsize=(11, 6))
            for column, label in metric_specs:
                delta = right.loc[common_epochs, column] - left.loc[common_epochs, column]
                ax.plot(common_epochs, delta, marker="o", linewidth=2, label=label)
            ax.axhline(0, color="black", linewidth=1)
            ax.set_title(f"Metric Difference: {right_name} - {left_name}")
            ax.set_xlabel("Epochs")
            ax.set_ylabel("Score difference")
            ax.set_xticks(common_epochs)
            ax.tick_params(axis="x", rotation=45)
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(graph_dir / "dataset_metric_difference.png", dpi=200)
            plt.close(fig)


def main() -> int:
    args = parse_args()
    datasets = parse_datasets(args.datasets)
    epochs_list = sorted(set(args.epochs))
    output_root = Path(args.output).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if not Path(args.model).expanduser().exists():
        raise FileNotFoundError(f"初期モデルが見つかりません: {args.model}")
    for name, yaml_path in datasets.items():
        if not yaml_path.exists():
            raise FileNotFoundError(f"data.yamlが見つかりません ({name}): {yaml_path}")
    if any(epoch < 0 for epoch in epochs_list):
        raise ValueError("epoch数は0以上にしてください。")

    # 再現用に実行設定を保存。
    save_json(
        output_root / "experiment_config.json",
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model": str(Path(args.model).expanduser().resolve()),
            "datasets": {k: str(v) for k, v in datasets.items()},
            "epochs": epochs_list,
            "arguments": vars(args),
        },
    )

    all_results: List[ExperimentResult] = []
    total = len(datasets) * len(epochs_list)
    index = 0

    for dataset_name, data_yaml in datasets.items():
        for epochs in epochs_list:
            index += 1
            print(f"\n[PROGRESS] {index}/{total}")
            result = run_experiment(
                dataset_name=dataset_name,
                data_yaml=data_yaml,
                epochs=epochs,
                args=args,
                output_root=output_root,
            )
            all_results.append(result)

            # 途中停止しても、それまでの結果を失わないよう毎回更新。
            interim_df = pd.DataFrame([asdict(x) for x in all_results])
            interim_df.to_csv(output_root / "evaluation_results.csv", index=False, encoding="utf-8-sig")
            save_json(output_root / "evaluation_results.json", [asdict(x) for x in all_results])

            if result.status == "failed" and not args.continue_on_error:
                print("[STOP] エラーのため処理を中断しました。", file=sys.stderr)
                make_graphs(interim_df, output_root / "graphs")
                return 1

    df = pd.DataFrame([asdict(x) for x in all_results])
    df = df.sort_values(["dataset", "epochs"]).reset_index(drop=True)
    df.to_csv(output_root / "evaluation_results.csv", index=False, encoding="utf-8-sig")
    save_json(output_root / "evaluation_results.json", df.to_dict(orient="records"))
    make_graphs(df, output_root / "graphs")

    completed_count = int((df["status"] == "completed").sum())
    failed_count = int((df["status"] == "failed").sum())
    print("\n" + "=" * 80)
    print(f"全処理終了: completed={completed_count}, failed={failed_count}")
    print(f"結果CSV : {output_root / 'evaluation_results.csv'}")
    print(f"モデル  : {output_root / 'models'}")
    print(f"グラフ  : {output_root / 'graphs'}")
    print("=" * 80)
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())