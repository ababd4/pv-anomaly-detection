from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_VALUE_COLUMNS = (
    "max_neighbor_similarity",
    "mean_neighbor_similarity",
    "min_neighbor_similarity",
)
VALUE_FOLDER_NAMES = {
    "max_neighbor_similarity": "max",
    "mean_neighbor_similarity": "mean",
    "min_neighbor_similarity": "min",
}
RESOURCE_PATTERN = re.compile(r"(resource_\d+)", re.IGNORECASE)
PANEL_PATTERN = re.compile(r"_panel_(\d+)", re.IGNORECASE)
INVALID_FILENAME_PATTERN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
MAPPING_WIDTH = 720
MAPPING_HEIGHT = 480


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "pixel方式とYOLO方式の類似度CSVから、max・mean・minのグラフを"
            "方式別および比較用として作成します。"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pixel-csv", type=Path, required=True, help="pixel方式の類似度CSV")
    parser.add_argument("--yolo-csv", type=Path, required=True, help="YOLO方式の類似度CSV")
    parser.add_argument(
        "--resources", "--resource", nargs="+", required=True, dest="resources",
        help="対象resource。例: resource_00020 resource_00026。数字のみも可",
    )
    parser.add_argument(
        "--labels", nargs="+", default=None,
        help="resource表示名。--resourcesと同じ個数。例: Normal Anomaly",
    )
    parser.add_argument(
        "--value-columns", nargs="+", choices=DEFAULT_VALUE_COLUMNS,
        default=list(DEFAULT_VALUE_COLUMNS),
        help="作成対象。未指定時はmax、mean、minの3種類すべて",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="出力ルート。未指定時はpixel CSVと同じ階層のsimilarity_graphs",
    )
    parser.add_argument("--source-column", default="source_image", help="元画像列")
    parser.add_argument("--panel-id-column", default="panel_id", help="パネルID列")
    parser.add_argument("--x-column", default="center_x", help="位置マップのX座標列")
    parser.add_argument("--y-column", default="center_y", help="位置マップのY座標列")
    parser.add_argument("--bins", type=int, default=25, help="ヒストグラムのビン数")
    parser.add_argument("--dpi", type=int, default=300, help="保存DPI")
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument("--y-min", type=float, default=None, help="通常グラフの類似度軸最小値")
    parser.add_argument("--y-max", type=float, default=None, help="通常グラフの類似度軸最大値")
    parser.add_argument(
        "--color-min", type=float, default=0.0,
        help="位置マップの固定色尺度最小値。全resource、全方式、max・mean・minで共通",
    )
    parser.add_argument(
        "--color-max", type=float, default=1.0,
        help="位置マップの固定色尺度最大値。全resource、全方式、max・mean・minで共通",
    )
    parser.add_argument(
        "--strict-panel-match", action="store_true",
        help="pixelとYOLOの有効パネル集合が一致しない場合にエラー終了",
    )
    parser.add_argument("--show", action="store_true", help="作成後に横並びマップを表示")
    return parser.parse_args()


def sanitize_filename(name: str) -> str:
    sanitized = INVALID_FILENAME_PATTERN.sub("_", str(name)).rstrip(" .")
    return sanitized or "output"


def normalize_resource_id(value: str) -> str:
    value = str(value).strip()
    match = RESOURCE_PATTERN.search(value)
    if match:
        return match.group(1).lower()
    if value.isdigit():
        return f"resource_{int(value):05d}"
    raise ValueError(f"resource IDを解釈できません: {value!r}")


def extract_resource_id(value: object) -> str | None:
    match = RESOURCE_PATTERN.search(str(value))
    return match.group(1).lower() if match else None


def extract_panel_number(value: object) -> float:
    match = PANEL_PATTERN.search(str(value))
    return float(match.group(1)) if match else np.nan


def validate_args(args: argparse.Namespace) -> None:
    if args.labels is not None and len(args.labels) != len(args.resources):
        raise ValueError("--labelsは--resourcesと同じ個数を指定してください")
    if args.bins <= 0 or args.dpi <= 0:
        raise ValueError("--binsと--dpiは1以上にしてください")
    if args.y_min is not None and args.y_max is not None and args.y_min >= args.y_max:
        raise ValueError("--y-minは--y-maxより小さくしてください")
    if args.color_min >= args.color_max:
        raise ValueError("--color-minは--color-maxより小さくしてください")
    if len(set(args.value_columns)) != len(args.value_columns):
        raise ValueError("--value-columnsに重複があります")


def load_method_csv(
    csv_path: Path,
    method: str,
    resources: list[str],
    labels: list[str],
    source_column: str,
    panel_id_column: str,
    value_columns: list[str],
) -> tuple[pd.DataFrame, str]:
    csv_path = csv_path.resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"{method} CSVが見つかりません: {csv_path}")

    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError(f"{method} CSVにデータがありません")

    required = {panel_id_column, *value_columns}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{method} CSVに必要な列がありません: {sorted(missing)}")

    extraction_column = source_column if source_column in frame.columns else panel_id_column
    extracted = frame[extraction_column].map(extract_resource_id)
    if extracted.notna().sum() == 0 and extraction_column != panel_id_column:
        extraction_column = panel_id_column
        extracted = frame[panel_id_column].map(extract_resource_id)

    frame = frame.copy()
    frame[panel_id_column] = frame[panel_id_column].astype(str)
    frame["resource_id_extracted"] = extracted
    frame["panel_number"] = frame[panel_id_column].map(extract_panel_number)
    frame["method"] = method
    frame["group_label"] = frame["resource_id_extracted"].map(dict(zip(resources, labels)))
    for value_column in value_columns:
        frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")

    selected = frame.loc[frame["resource_id_extracted"].isin(resources)].copy()
    found = set(selected["resource_id_extracted"].dropna())
    missing_resources = [resource for resource in resources if resource not in found]
    if missing_resources:
        available = sorted(frame["resource_id_extracted"].dropna().unique())
        raise ValueError(
            f"{method} CSVに指定resourceがありません: {missing_resources}\n"
            f"CSV内のresource例: {', '.join(available[:20]) or 'なし'}"
        )

    duplicated = selected[panel_id_column].duplicated(keep=False)
    if duplicated.any():
        examples = selected.loc[duplicated, panel_id_column].head(10).tolist()
        raise ValueError(f"{method} CSVでpanel_idが重複しています: {examples}")

    for value_column in value_columns:
        invalid_count = int(selected[value_column].isna().sum())
        if invalid_count:
            print(f"[警告] {method}: {value_column}が欠損の{invalid_count}行があります")
        if selected[value_column].notna().sum() == 0:
            raise ValueError(f"{method}: {value_column}に有効な値がありません")

    return selected, extraction_column


def select_valid_rows(frame: pd.DataFrame, value_column: str, method: str) -> pd.DataFrame:
    result = frame.dropna(subset=[value_column]).copy()
    removed = len(frame) - len(result)
    if removed:
        print(f"[情報] {method}: {value_column}が欠損の{removed}行を除外します")
    if result.empty:
        raise ValueError(f"{method}: {value_column}に有効なデータがありません")
    return result


def compare_panel_sets(
    pixel: pd.DataFrame,
    yolo: pd.DataFrame,
    resources: list[str],
    panel_id_column: str,
    strict: bool,
) -> pd.DataFrame:
    rows = []
    mismatch = False
    for resource in resources:
        pixel_ids = set(pixel.loc[pixel["resource_id_extracted"] == resource, panel_id_column])
        yolo_ids = set(yolo.loc[yolo["resource_id_extracted"] == resource, panel_id_column])
        pixel_only = sorted(pixel_ids - yolo_ids)
        yolo_only = sorted(yolo_ids - pixel_ids)
        common = pixel_ids & yolo_ids
        rows.append({
            "resource_id": resource,
            "pixel_count": len(pixel_ids),
            "yolo_count": len(yolo_ids),
            "common_count": len(common),
            "pixel_only_count": len(pixel_only),
            "yolo_only_count": len(yolo_only),
        })
        print(
            f"[パネル照合] {resource}: pixel={len(pixel_ids)}, yolo={len(yolo_ids)}, "
            f"共通={len(common)}, pixelのみ={len(pixel_only)}, yoloのみ={len(yolo_only)}"
        )
        mismatch = mismatch or bool(pixel_only or yolo_only)
    if strict and mismatch:
        raise ValueError("pixelとYOLOのパネル集合が一致しません")
    return pd.DataFrame(rows)


def apply_limits(ax, values: pd.Series, y_min: float | None, y_max: float | None) -> None:
    if y_min is not None or y_max is not None:
        current_min, current_max = ax.get_ylim()
        ax.set_ylim(y_min if y_min is not None else current_min,
                    y_max if y_max is not None else current_max)
        return
    low, high = float(values.min()), float(values.max())
    margin = max((high - low) * 0.08, 0.002)
    ax.set_ylim(low - margin, high + margin)


def save_figure(fig, output_dir: Path, name: str, fmt: str, dpi: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{sanitize_filename(name)}.{fmt}"
    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"保存先と同名のフォルダがあります: {path}")
    fig.savefig(path, format=fmt, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path


def plot_method_graphs(
    frame: pd.DataFrame,
    method: str,
    resources: list[str],
    labels: list[str],
    value_column: str,
    bins: int,
    output_dir: Path,
    fmt: str,
    dpi: int,
    y_min: float | None,
    y_max: float | None,
) -> list[Path]:
    paths: list[Path] = []
    all_values = frame[value_column]

    fig, ax = plt.subplots(figsize=(10, 6))
    low, high = float(all_values.min()), float(all_values.max())
    if np.isclose(low, high):
        low, high = low - 0.005, high + 0.005
    edges = np.linspace(low, high, bins + 1)
    for resource, label in zip(resources, labels):
        values = frame.loc[frame["resource_id_extracted"] == resource, value_column]
        ax.hist(values, bins=edges, alpha=0.50, label=f"{label} (n={len(values)})")
    ax.set(xlabel=value_column, ylabel="Panel count", title=f"{method}: distribution")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    paths.append(save_figure(fig, output_dir, "01_similarity_histogram", fmt, dpi))
    plt.close(fig)

    arrays = [frame.loc[frame["resource_id_extracted"] == r, value_column].to_numpy() for r in resources]
    fig, ax = plt.subplots(figsize=(max(8, len(resources) * 2), 6))
    ax.boxplot(arrays, tick_labels=labels, showmeans=True)
    rng = np.random.default_rng(0)
    for position, values in enumerate(arrays, 1):
        ax.scatter(np.full(len(values), position) + rng.uniform(-0.08, 0.08, len(values)),
                   values, s=16, alpha=0.45)
    ax.set(ylabel=value_column, title=f"{method}: similarity comparison")
    ax.grid(axis="y", alpha=0.3)
    apply_limits(ax, all_values, y_min, y_max)
    paths.append(save_figure(fig, output_dir, "02_similarity_boxplot", fmt, dpi))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    for resource, label in zip(resources, labels):
        values = np.sort(frame.loc[frame["resource_id_extracted"] == resource, value_column].to_numpy())
        percentile = np.linspace(0, 100, len(values)) if len(values) > 1 else np.array([50.0])
        ax.plot(percentile, values, marker="o", markersize=3, linewidth=1.5, label=label)
    ax.set(xlabel="Panel percentile after sorting [%]", ylabel=value_column,
           title=f"{method}: sorted similarity profile")
    ax.grid(alpha=0.3)
    ax.legend()
    apply_limits(ax, all_values, y_min, y_max)
    paths.append(save_figure(fig, output_dir, "03_similarity_sorted_rank", fmt, dpi))
    plt.close(fig)

    if not frame["panel_number"].isna().all():
        fig, axes = plt.subplots(
            len(resources), 1, figsize=(12, max(4, 3.5 * len(resources))),
            sharey=True, squeeze=False,
        )
        for ax, resource, label in zip(axes[:, 0], resources, labels):
            group = frame.loc[frame["resource_id_extracted"] == resource].dropna(
                subset=["panel_number"]).sort_values("panel_number")
            ax.plot(group["panel_number"], group[value_column], marker="o", markersize=3, linewidth=1)
            ax.set(title=f"{label} ({resource}, n={len(group)})",
                   xlabel="Panel number in panel_id", ylabel=value_column)
            ax.grid(alpha=0.3)
            apply_limits(ax, all_values, y_min, y_max)
        fig.suptitle(f"{method}: similarity by panel ID order")
        paths.append(save_figure(fig, output_dir, "04_similarity_panel_sequence", fmt, dpi))
        plt.close(fig)

    summary_rows = []
    for resource, label in zip(resources, labels):
        values = frame.loc[frame["resource_id_extracted"] == resource, value_column]
        summary_rows.append({
            "method": method,
            "value_column": value_column,
            "resource_id": resource,
            "label": label,
            "panel_count": int(values.count()),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "q1": float(values.quantile(0.25)),
            "median": float(values.median()),
            "q3": float(values.quantile(0.75)),
            "max": float(values.max()),
        })
    summary_path = output_dir / "similarity_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    paths.append(summary_path)
    return paths


def plot_cross_method_comparison(
    combined: pd.DataFrame,
    resources: list[str],
    labels: list[str],
    value_column: str,
    output_dir: Path,
    fmt: str,
    dpi: int,
    y_min: float | None,
    y_max: float | None,
) -> list[Path]:
    paths: list[Path] = []
    fig, axes = plt.subplots(1, len(resources), figsize=(7 * len(resources), 6), squeeze=False, sharey=True)
    rng = np.random.default_rng(1)
    for ax, resource, label in zip(axes[0], resources, labels):
        arrays = [
            combined.loc[
                (combined["resource_id_extracted"] == resource) & (combined["method"] == method),
                value_column,
            ].to_numpy()
            for method in ("pixel", "yolo")
        ]
        ax.boxplot(arrays, tick_labels=["Pixel", "YOLO"], showmeans=True)
        for position, values in enumerate(arrays, 1):
            ax.scatter(np.full(len(values), position) + rng.uniform(-0.07, 0.07, len(values)),
                       values, s=14, alpha=0.35)
        ax.set(title=f"{label} ({resource})", ylabel=value_column)
        ax.grid(axis="y", alpha=0.3)
        apply_limits(ax, combined[value_column], y_min, y_max)
    fig.suptitle("Pixel and YOLO similarity comparison")
    paths.append(save_figure(fig, output_dir, "01_pixel_vs_yolo_boxplot", fmt, dpi))
    plt.close(fig)

    fig, axes = plt.subplots(len(resources), 1, figsize=(11, max(4, 4 * len(resources))), squeeze=False)
    for ax, resource, label in zip(axes[:, 0], resources, labels):
        for method in ("pixel", "yolo"):
            values = np.sort(combined.loc[
                (combined["resource_id_extracted"] == resource) & (combined["method"] == method),
                value_column,
            ].to_numpy())
            percentile = np.linspace(0, 100, len(values)) if len(values) > 1 else np.array([50.0])
            ax.plot(percentile, values, marker="o", markersize=2.5, linewidth=1.3, label=method)
        ax.set(title=f"{label} ({resource})", xlabel="Panel percentile after sorting [%]", ylabel=value_column)
        ax.grid(alpha=0.3)
        ax.legend()
        apply_limits(ax, combined[value_column], y_min, y_max)
    fig.suptitle("Pixel and YOLO sorted similarity profiles")
    paths.append(save_figure(fig, output_dir, "02_pixel_vs_yolo_sorted_rank", fmt, dpi))
    plt.close(fig)
    return paths


def create_mapping_coordinates(group: pd.DataFrame, x_column: str, y_column: str) -> pd.DataFrame:
    result = group.copy()
    if {"x_norm", "y_norm"}.issubset(result.columns):
        result["x_norm"] = pd.to_numeric(result["x_norm"], errors="coerce")
        result["y_norm"] = pd.to_numeric(result["y_norm"], errors="coerce")
        result = result.dropna(subset=["x_norm", "y_norm"]).copy()
        result["map_x"] = result["x_norm"] * MAPPING_WIDTH
        result["map_y"] = result["y_norm"] * MAPPING_HEIGHT
        return result

    required = {x_column, y_column, "image_width", "image_height"}
    missing = required - set(result.columns)
    if missing:
        raise ValueError(f"位置マップ用の列がありません: {sorted(missing)}")

    for column in required:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.dropna(subset=list(required)).copy()
    result = result.loc[(result["image_width"] > 0) & (result["image_height"] > 0)].copy()
    result["map_x"] = result[x_column] / result["image_width"] * MAPPING_WIDTH
    result["map_y"] = result[y_column] / result["image_height"] * MAPPING_HEIGHT
    return result


def plot_pixel_yolo_spatial_comparison(
    pixel: pd.DataFrame,
    yolo: pd.DataFrame,
    resources: list[str],
    panel_id_column: str,
    value_column: str,
    x_column: str,
    y_column: str,
    output_dir: Path,
    fmt: str,
    dpi: int,
    color_min: float,
    color_max: float,
    show: bool,
) -> list[Path]:
    paths: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for resource in resources:
        pixel_group = pixel.loc[pixel["resource_id_extracted"] == resource].copy()
        yolo_group = yolo.loc[yolo["resource_id_extracted"] == resource].copy()
        pixel_group = create_mapping_coordinates(pixel_group, x_column, y_column)
        yolo_group = create_mapping_coordinates(yolo_group, x_column, y_column)

        common_ids = set(pixel_group[panel_id_column]) & set(yolo_group[panel_id_column])
        if not common_ids:
            print(f"[警告] {resource}: PixelとYOLOで共通パネルがありません")
            continue
        pixel_group = pixel_group.loc[pixel_group[panel_id_column].isin(common_ids)].copy()
        yolo_group = yolo_group.loc[yolo_group[panel_id_column].isin(common_ids)].copy()

        fig = plt.figure(figsize=(14, 5.8), constrained_layout=True)
        grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.045], wspace=0.08)
        pixel_axis = fig.add_subplot(grid[0, 0])
        yolo_axis = fig.add_subplot(grid[0, 1])
        colorbar_axis = fig.add_subplot(grid[0, 2])

        scatter = pixel_axis.scatter(
            pixel_group["map_x"], pixel_group["map_y"], c=pixel_group[value_column],
            cmap="viridis", vmin=color_min, vmax=color_max,
            s=50, edgecolors="black", linewidths=0.25,
        )
        yolo_axis.scatter(
            yolo_group["map_x"], yolo_group["map_y"], c=yolo_group[value_column],
            cmap="viridis", vmin=color_min, vmax=color_max,
            s=50, edgecolors="black", linewidths=0.25,
        )

        pixel_axis.set_title("Pixel", fontsize=16, fontweight="bold", pad=10)
        yolo_axis.set_title("YOLO", fontsize=16, fontweight="bold", pad=10)
        for axis in (pixel_axis, yolo_axis):
            axis.set_xlim(0, MAPPING_WIDTH)
            axis.set_ylim(MAPPING_HEIGHT, 0)
            axis.set_aspect("equal", adjustable="box")
            axis.set_xticks(np.arange(0, MAPPING_WIDTH + 1, 120))
            axis.set_yticks(np.arange(0, MAPPING_HEIGHT + 1, 80))
            axis.set_xlabel("X")
            axis.set_ylabel("Y")
            axis.grid(alpha=0.2)

        colorbar = fig.colorbar(scatter, cax=colorbar_axis, extend="min")
        colorbar.set_label(value_column, labelpad=12)
        colorbar.ax.tick_params(pad=5)

        path = save_figure(
            fig, output_dir,
            f"03_{resource}_pixel_yolo_spatial_comparison",
            fmt, dpi,
        )
        paths.append(path)
        print(
            f"[横並びマップ] {resource}: 共通={len(common_ids)}, "
            f"座標={MAPPING_WIDTH}x{MAPPING_HEIGHT}, 色尺度={color_min:.3f}～{color_max:.3f}"
        )
        if show:
            plt.show()
        plt.close(fig)
    return paths


def main() -> None:
    args = parse_args()
    validate_args(args)

    resources = [normalize_resource_id(value) for value in args.resources]
    if len(set(resources)) != len(resources):
        raise ValueError("--resourcesに重複があります")
    labels = args.labels if args.labels is not None else resources

    pixel_all, pixel_source = load_method_csv(
        args.pixel_csv, "pixel", resources, labels, args.source_column,
        args.panel_id_column, args.value_columns,
    )
    yolo_all, yolo_source = load_method_csv(
        args.yolo_csv, "yolo", resources, labels, args.source_column,
        args.panel_id_column, args.value_columns,
    )

    base_output = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else args.pixel_csv.resolve().parent / "similarity_graphs"
    )
    resource_folder = sanitize_filename("_vs_".join(resources))
    root = base_output / "pixel_yolo" / resource_folder
    root.mkdir(parents=True, exist_ok=True)

    print(f"pixel CSV: {args.pixel_csv.resolve()}")
    print(f"YOLO CSV: {args.yolo_csv.resolve()}")
    print(f"pixelのresource抽出列: {pixel_source}")
    print(f"YOLOのresource抽出列: {yolo_source}")
    print(f"保存先: {root}")

    initial_check = compare_panel_sets(
        pixel_all, yolo_all, resources, args.panel_id_column, False,
    )
    initial_check.to_csv(root / "panel_set_check_all_rows.csv", index=False, encoding="utf-8-sig")

    saved: list[Path] = []
    for value_column in args.value_columns:
        folder_name = VALUE_FOLDER_NAMES[value_column]
        value_root = root / folder_name
        pixel_dir = value_root / "pixel"
        yolo_dir = value_root / "yolo"
        comparison_dir = value_root / "comparison"
        for directory in (pixel_dir, yolo_dir, comparison_dir):
            directory.mkdir(parents=True, exist_ok=True)

        print(f"\n=== {value_column} ===")
        pixel = select_valid_rows(pixel_all, value_column, "pixel")
        yolo = select_valid_rows(yolo_all, value_column, "yolo")

        check = compare_panel_sets(
            pixel, yolo, resources, args.panel_id_column, args.strict_panel_match,
        )
        check.to_csv(comparison_dir / "panel_set_check.csv", index=False, encoding="utf-8-sig")
        pixel.to_csv(pixel_dir / "selected_panel_data.csv", index=False, encoding="utf-8-sig")
        yolo.to_csv(yolo_dir / "selected_panel_data.csv", index=False, encoding="utf-8-sig")

        saved += plot_method_graphs(
            pixel, "pixel", resources, labels, value_column, args.bins,
            pixel_dir, args.format, args.dpi, args.y_min, args.y_max,
        )
        saved += plot_method_graphs(
            yolo, "yolo", resources, labels, value_column, args.bins,
            yolo_dir, args.format, args.dpi, args.y_min, args.y_max,
        )

        combined = pd.concat([pixel, yolo], ignore_index=True)
        saved += plot_cross_method_comparison(
            combined, resources, labels, value_column, comparison_dir,
            args.format, args.dpi, args.y_min, args.y_max,
        )
        saved += plot_pixel_yolo_spatial_comparison(
            pixel, yolo, resources, args.panel_id_column, value_column,
            args.x_column, args.y_column, comparison_dir,
            args.format, args.dpi, args.color_min, args.color_max, args.show,
        )

        summary = combined.groupby(
            ["method", "resource_id_extracted"]
        )[value_column].agg(
            panel_count="count", mean="mean", std="std",
            min="min", median="median", max="max",
        ).reset_index()
        summary.insert(0, "value_column", value_column)
        summary.to_csv(comparison_dir / "combined_summary.csv", index=False, encoding="utf-8-sig")

    print("\n作成完了")
    print(f"出力ルート: {root}")
    print(f"作成ファイル数: {len(saved)}")


if __name__ == "__main__":
    main()
