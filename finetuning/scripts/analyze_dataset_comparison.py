from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


# ============================================================
# 設定
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

OUTPUT_ROOT = (
    SCRIPT_DIR
    / "../models/horizontal/classify/v5_dataset_comparison_bs64_1to4"
).resolve()

ANALYSIS_ROOT = OUTPUT_ROOT / "analysis"

DATASET_ORDER = ["x1", "x2", "x4", "x6", "x8", "x10"]
CNN_ORDER = ["last1", "last2", "last3"]
EPOCH_ORDER = [100, 200, 300]

LABELS = [
    "normal",
    "cluster_disconnection",
    "hotspot",
]

DISPLAY_LABELS = {
    "normal": "Normal",
    "cluster_disconnection": "Cluster disconnection",
    "hotspot": "Hotspot",
}

COLORS = {
    "last1": "#1f77b4",
    "last2": "#ff7f0e",
    "last3": "#2ca02c",
}

MARKERS = {
    "last1": "o",
    "last2": "s",
    "last3": "^",
}

ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 共通処理
# ============================================================

def dataset_multiplier(name: str) -> int:
    match = re.fullmatch(r"x(\d+)", str(name))
    if not match:
        raise ValueError(f"Invalid dataset name: {name}")
    return int(match.group(1))


def cnn_last_n(name: str) -> int:
    match = re.fullmatch(r"last(\d+)", str(name))
    if not match:
        raise ValueError(f"Invalid CNN condition: {name}")
    return int(match.group(1))


def save_figure(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)


def load_metrics() -> pd.DataFrame:
    """
    comparison_summary.csvがあれば読み込む。
    なければ各metrics.jsonを検索して再構築する。
    """
    summary_path = OUTPUT_ROOT / "comparison_summary.csv"

    if summary_path.is_file():
        df = pd.read_csv(summary_path)
    else:
        rows = []

        for path in OUTPUT_ROOT.rglob("metrics.json"):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                row["metrics_json_path"] = str(path)
                rows.append(row)
            except Exception as e:
                print(f"[WARNING] failed to read {path}: {e}")

        if not rows:
            raise FileNotFoundError(
                f"No comparison_summary.csv or metrics.json found in {OUTPUT_ROOT}"
            )

        df = pd.DataFrame(rows)

    required = {
        "dataset_name",
        "cnn_condition",
        "requested_epochs",
        "best_epoch",
        "best_val_macro_f1",
        "final_val_macro_f1",
        "final_val_balanced_accuracy",
        "final_val_loss",
        "samples_per_epoch",
        "steps_per_epoch",
        "total_optimizer_steps",
    }

    missing = required - set(df.columns)

    if missing:
        raise KeyError(f"Missing columns: {sorted(missing)}")

    df = df.copy()

    df["dataset_multiplier"] = (
        df["dataset_name"].astype(str).map(dataset_multiplier)
    )

    df["cnn_last_n"] = (
        df["cnn_condition"].astype(str).map(cnn_last_n)
    )

    numeric_columns = [
        "requested_epochs",
        "trained_epochs",
        "best_epoch",
        "best_val_macro_f1",
        "final_val_macro_f1",
        "final_val_balanced_accuracy",
        "final_val_loss",
        "samples_per_epoch",
        "steps_per_epoch",
        "total_optimizer_steps",
        "elapsed_minutes",
        "dataset_multiplier",
        "cnn_last_n",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = (
        df.sort_values(
            [
                "requested_epochs",
                "cnn_last_n",
                "dataset_multiplier",
            ]
        )
        .drop_duplicates(
            [
                "dataset_name",
                "cnn_condition",
                "requested_epochs",
            ],
            keep="last",
        )
        .reset_index(drop=True)
    )

    # 実際にはbest checkpointの値なので、分かりやすい別名を追加
    df["selected_val_macro_f1"] = df["final_val_macro_f1"]
    df["selected_val_balanced_accuracy"] = (
        df["final_val_balanced_accuracy"]
    )
    df["selected_val_loss"] = df["final_val_loss"]

    df["best_epoch_ratio"] = (
        df["best_epoch"] / df["requested_epochs"]
    )

    return df


# ============================================================
# 数値表
# ============================================================

def create_numeric_tables(df: pd.DataFrame):
    # 全結果
    df.to_csv(
        ANALYSIS_ROOT / "all_model_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # エポック数ごとのランキング
    ranking = df.copy()

    ranking["rank_macro_f1"] = (
        ranking.groupby("requested_epochs")[
            "selected_val_macro_f1"
        ]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )

    ranking["rank_balanced_accuracy"] = (
        ranking.groupby("requested_epochs")[
            "selected_val_balanced_accuracy"
        ]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )

    ranking = ranking.sort_values(
        [
            "requested_epochs",
            "rank_macro_f1",
            "rank_balanced_accuracy",
        ]
    )

    ranking.to_csv(
        ANALYSIS_ROOT / "model_ranking.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 各エポック上限における最高モデル
    best_rows = (
        ranking.sort_values(
            [
                "requested_epochs",
                "selected_val_macro_f1",
                "selected_val_balanced_accuracy",
            ],
            ascending=[True, False, False],
        )
        .groupby("requested_epochs", as_index=False)
        .first()
    )

    best_rows.to_csv(
        ANALYSIS_ROOT / "best_model_per_epoch_budget.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Macro-F1 ピボット表
    macro_pivot = df.pivot_table(
        index=[
            "dataset_name",
            "dataset_multiplier",
        ],
        columns=[
            "cnn_condition",
            "requested_epochs",
        ],
        values="selected_val_macro_f1",
    )

    macro_pivot.to_csv(
        ANALYSIS_ROOT / "macro_f1_pivot.csv",
        encoding="utf-8-sig",
    )

    # Balanced Accuracy ピボット表
    ba_pivot = df.pivot_table(
        index=[
            "dataset_name",
            "dataset_multiplier",
        ],
        columns=[
            "cnn_condition",
            "requested_epochs",
        ],
        values="selected_val_balanced_accuracy",
    )

    ba_pivot.to_csv(
        ANALYSIS_ROOT / "balanced_accuracy_pivot.csv",
        encoding="utf-8-sig",
    )

    # x1との差分
    baseline = (
        df[df["dataset_name"] == "x1"][
            [
                "cnn_condition",
                "requested_epochs",
                "selected_val_macro_f1",
                "selected_val_balanced_accuracy",
            ]
        ]
        .rename(
            columns={
                "selected_val_macro_f1":
                    "x1_selected_val_macro_f1",
                "selected_val_balanced_accuracy":
                    "x1_selected_val_balanced_accuracy",
            }
        )
    )

    delta = df.merge(
        baseline,
        on=["cnn_condition", "requested_epochs"],
        how="left",
        validate="many_to_one",
    )

    delta["macro_f1_delta_vs_x1"] = (
        delta["selected_val_macro_f1"]
        - delta["x1_selected_val_macro_f1"]
    )

    delta["balanced_accuracy_delta_vs_x1"] = (
        delta["selected_val_balanced_accuracy"]
        - delta["x1_selected_val_balanced_accuracy"]
    )

    delta.to_csv(
        ANALYSIS_ROOT / "delta_vs_x1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # クラス別指標だけを抜いた表
    per_class_columns = [
        "dataset_name",
        "dataset_multiplier",
        "cnn_condition",
        "requested_epochs",
        "best_epoch",
        "selected_val_macro_f1",
        "selected_val_balanced_accuracy",
    ]

    for label in LABELS:
        for metric in ["precision", "recall", "f1"]:
            column = f"{label}_{metric}"
            if column in df.columns:
                per_class_columns.append(column)

    df[per_class_columns].to_csv(
        ANALYSIS_ROOT / "per_class_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nBest model per epoch budget:")
    print(
        best_rows[
            [
                "requested_epochs",
                "dataset_name",
                "cnn_condition",
                "best_epoch",
                "selected_val_macro_f1",
                "selected_val_balanced_accuracy",
                "total_optimizer_steps",
            ]
        ].to_string(index=False)
    )


# ============================================================
# 倍率別折れ線グラフ
# ============================================================

def plot_metric_by_multiplier(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    filename_prefix: str,
):
    for epochs in EPOCH_ORDER:
        part = df[df["requested_epochs"] == epochs].copy()

        if part.empty:
            continue

        fig, ax = plt.subplots(figsize=(9, 6))

        for condition in CNN_ORDER:
            line = (
                part[part["cnn_condition"] == condition]
                .sort_values("dataset_multiplier")
            )

            if line.empty:
                continue

            ax.plot(
                line["dataset_multiplier"],
                line[metric],
                marker=MARKERS[condition],
                color=COLORS[condition],
                linewidth=2,
                markersize=7,
                label=condition,
            )

            for _, row in line.iterrows():
                ax.annotate(
                    f"{row[metric]:.4f}",
                    (row["dataset_multiplier"], row[metric]),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )

        ax.set_title(f"{ylabel} by duplication multiplier ({epochs} epochs)")
        ax.set_xlabel("Anomaly duplication multiplier")
        ax.set_ylabel(ylabel)
        ax.set_xticks(
            [dataset_multiplier(x) for x in DATASET_ORDER],
            DATASET_ORDER,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(title="Trainable YOLO blocks")
        fig.tight_layout()

        save_figure(
            fig,
            ANALYSIS_ROOT
            / "plots"
            / f"{filename_prefix}_epochs{epochs}.png",
        )


# ============================================================
# クラス別結果
# ============================================================

def plot_per_class_metrics(df: pd.DataFrame):
    for epochs in EPOCH_ORDER:
        for condition in CNN_ORDER:
            part = df[
                (df["requested_epochs"] == epochs)
                & (df["cnn_condition"] == condition)
            ].sort_values("dataset_multiplier")

            if part.empty:
                continue

            for metric in ["precision", "recall", "f1"]:
                fig, ax = plt.subplots(figsize=(9, 6))
                plotted = False

                for label in LABELS:
                    column = f"{label}_{metric}"

                    if column not in part.columns:
                        continue

                    ax.plot(
                        part["dataset_multiplier"],
                        part[column],
                        marker="o",
                        linewidth=2,
                        label=DISPLAY_LABELS[label],
                    )

                    plotted = True

                if not plotted:
                    plt.close(fig)
                    continue

                ax.set_title(
                    f"Per-class {metric}: {condition}, "
                    f"{epochs} epochs"
                )
                ax.set_xlabel("Anomaly duplication multiplier")
                ax.set_ylabel(metric.capitalize())
                ax.set_xticks(
                    [dataset_multiplier(x) for x in DATASET_ORDER],
                    DATASET_ORDER,
                )
                ax.set_ylim(0.0, 1.05)
                ax.grid(True, alpha=0.3)
                ax.legend()
                fig.tight_layout()

                save_figure(
                    fig,
                    ANALYSIS_ROOT
                    / "plots"
                    / "per_class"
                    / f"{metric}_{condition}_epochs{epochs}.png",
                )


# ============================================================
# 更新回数と性能の関係
# ============================================================

def plot_optimizer_steps(df: pd.DataFrame):
    for condition in CNN_ORDER:
        part = df[df["cnn_condition"] == condition].copy()

        if part.empty:
            continue

        fig, ax = plt.subplots(figsize=(10, 7))

        for epochs in EPOCH_ORDER:
            line = (
                part[part["requested_epochs"] == epochs]
                .sort_values("total_optimizer_steps")
            )

            if line.empty:
                continue

            ax.plot(
                line["total_optimizer_steps"],
                line["selected_val_macro_f1"],
                marker="o",
                linewidth=1.8,
                label=f"{epochs} epochs",
            )

            for _, row in line.iterrows():
                ax.annotate(
                    row["dataset_name"],
                    (
                        row["total_optimizer_steps"],
                        row["selected_val_macro_f1"],
                    ),
                    xytext=(4, 5),
                    textcoords="offset points",
                    fontsize=8,
                )

        ax.set_title(
            f"Macro-F1 vs total optimizer steps ({condition})"
        )
        ax.set_xlabel("Total optimizer steps")
        ax.set_ylabel("Selected validation Macro-F1")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        save_figure(
            fig,
            ANALYSIS_ROOT
            / "plots"
            / f"macro_f1_vs_optimizer_steps_{condition}.png",
        )


# ============================================================
# ヒートマップ
# ============================================================

def draw_heatmap(
    matrix: pd.DataFrame,
    title: str,
    output_path: Path,
):
    values = matrix.to_numpy(dtype=float)

    fig, ax = plt.subplots(
        figsize=(8, max(4, len(matrix.index) * 0.7))
    )

    image = ax.imshow(
        values,
        cmap="YlGnBu",
        aspect="auto",
        vmin=np.nanmin(values),
        vmax=np.nanmax(values),
    )

    ax.set_xticks(
        np.arange(len(matrix.columns)),
        [str(x) for x in matrix.columns],
    )

    ax.set_yticks(
        np.arange(len(matrix.index)),
        [str(x) for x in matrix.index],
    )

    ax.set_xlabel("CNN condition")
    ax.set_ylabel("Dataset")
    ax.set_title(title)

    threshold = (
        np.nanmin(values) + np.nanmax(values)
    ) / 2

    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]

            if np.isnan(value):
                text = "NA"
                color = "black"
            else:
                text = f"{value:.4f}"
                color = "white" if value > threshold else "black"

            ax.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                color=color,
                fontsize=9,
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_heatmaps(df: pd.DataFrame):
    for epochs in EPOCH_ORDER:
        part = df[df["requested_epochs"] == epochs]

        if part.empty:
            continue

        matrix = part.pivot_table(
            index="dataset_name",
            columns="cnn_condition",
            values="selected_val_macro_f1",
        )

        matrix = matrix.reindex(
            index=[
                x for x in DATASET_ORDER
                if x in matrix.index
            ],
            columns=[
                x for x in CNN_ORDER
                if x in matrix.columns
            ],
        )

        draw_heatmap(
            matrix,
            title=f"Validation Macro-F1 ({epochs} epochs)",
            output_path=(
                ANALYSIS_ROOT
                / "plots"
                / f"macro_f1_heatmap_epochs{epochs}.png"
            ),
        )


# ============================================================
# 混同行列
# ============================================================

def find_prediction_file(row: pd.Series) -> Path | None:
    dataset = str(row["dataset_name"])
    condition = str(row["cnn_condition"])
    epochs = int(row["requested_epochs"])

    direct_candidates = list(
        (OUTPUT_ROOT / dataset).glob(
            f"{dataset}_{condition}_maxepochs*_ratio*/"
            f"epochs{epochs}/validation_predictions.csv"
        )
    )

    if direct_candidates:
        return direct_candidates[0]

    candidates = list(
        OUTPUT_ROOT.rglob(
            f"epochs{epochs}/validation_predictions.csv"
        )
    )

    for path in candidates:
        path_text = str(path)

        if dataset in path_text and condition in path_text:
            return path

    return None


def plot_confusion_matrix_for_row(row: pd.Series):
    prediction_path = find_prediction_file(row)

    if prediction_path is None:
        print(
            "[WARNING] prediction file not found:",
            row["dataset_name"],
            row["cnn_condition"],
            row["requested_epochs"],
        )
        return

    pred = pd.read_csv(prediction_path)

    true_column = "validation_true_label"
    predicted_column = "validation_predicted_label"

    if true_column not in pred.columns:
        raise KeyError(f"{prediction_path}: {true_column} missing")

    if predicted_column not in pred.columns:
        raise KeyError(
            f"{prediction_path}: {predicted_column} missing"
        )

    cm = confusion_matrix(
        pred[true_column],
        pred[predicted_column],
        labels=LABELS,
    )

    row_sums = cm.sum(axis=1, keepdims=True)

    normalized = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )

    dataset = str(row["dataset_name"])
    condition = str(row["cnn_condition"])
    epochs = int(row["requested_epochs"])

    # 数字データも保存
    pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS,
    ).to_csv(
        ANALYSIS_ROOT
        / "confusion_matrices"
        / f"confusion_{dataset}_{condition}_epochs{epochs}_raw.csv",
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        normalized,
        index=LABELS,
        columns=LABELS,
    ).to_csv(
        ANALYSIS_ROOT
        / "confusion_matrices"
        / f"confusion_{dataset}_{condition}_epochs{epochs}_normalized.csv",
        encoding="utf-8-sig",
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, values, title, fmt in [
        (axes[0], cm, "Raw confusion matrix", "d"),
        (
            axes[1],
            normalized,
            "Row-normalized confusion matrix",
            ".3f",
        ),
    ]:
        image = ax.imshow(
            values,
            cmap="Blues",
            aspect="equal",
        )

        ax.set_xticks(
            np.arange(len(LABELS)),
            [DISPLAY_LABELS[x] for x in LABELS],
            rotation=25,
            ha="right",
        )

        ax.set_yticks(
            np.arange(len(LABELS)),
            [DISPLAY_LABELS[x] for x in LABELS],
        )

        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(title)

        threshold = values.max() / 2 if values.size else 0

        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = values[i, j]

                text = (
                    format(int(value), fmt)
                    if fmt == "d"
                    else format(float(value), fmt)
                )

                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if value > threshold
                        else "black"
                    ),
                )

        fig.colorbar(image, ax=ax, fraction=0.046)

    fig.suptitle(
        f"{dataset} / {condition} / "
        f"{epochs} epochs / best epoch={int(row['best_epoch'])}",
        fontsize=13,
    )

    fig.tight_layout()

    save_figure(
        fig,
        ANALYSIS_ROOT
        / "plots"
        / "confusion_matrices"
        / f"confusion_{dataset}_{condition}_epochs{epochs}.png",
    )


def create_all_confusion_matrices(df: pd.DataFrame):
    output_dir = ANALYSIS_ROOT / "confusion_matrices"
    output_dir.mkdir(parents=True, exist_ok=True)

    for _, row in df.iterrows():
        plot_confusion_matrix_for_row(row)


# ============================================================
# 実行
# ============================================================

def main():
    print("OUTPUT_ROOT:", OUTPUT_ROOT)
    print("ANALYSIS_ROOT:", ANALYSIS_ROOT)

    df = load_metrics()

    print("Loaded models:", len(df))
    print(
        df.groupby(
            [
                "dataset_name",
                "cnn_condition",
                "requested_epochs",
            ]
        ).size()
    )

    create_numeric_tables(df)

    plot_metric_by_multiplier(
        df=df,
        metric="selected_val_macro_f1",
        ylabel="Validation Macro-F1",
        filename_prefix="macro_f1_by_multiplier",
    )

    plot_metric_by_multiplier(
        df=df,
        metric="selected_val_balanced_accuracy",
        ylabel="Validation Balanced Accuracy",
        filename_prefix="balanced_accuracy_by_multiplier",
    )

    plot_metric_by_multiplier(
        df=df,
        metric="selected_val_loss",
        ylabel="Validation loss",
        filename_prefix="validation_loss_by_multiplier",
    )

    plot_per_class_metrics(df)
    plot_optimizer_steps(df)
    plot_heatmaps(df)
    create_all_confusion_matrices(df)

    print("\nAnalysis complete.")
    print("Results:", ANALYSIS_ROOT)


if __name__ == "__main__":
    main()