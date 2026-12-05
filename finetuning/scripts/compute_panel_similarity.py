from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
import cv2

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm
from torchvision import transforms
from ultralytics import YOLO


NEIGHBOR_SLOTS = ("left2", "left1", "right1", "right2")
REQUIRED_COLUMNS = {
    "panel_id",
    "source_image",
    "panel_image",
    "center_x",
    "center_y",
    "height",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "panels.csvから同じ行の左右2枚ずつを判定し、"
            "画像特徴のコサイン類似度を計算します。"
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="入力panels.csvのパス",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "出力CSVのパス。未指定時は入力CSVと同じフォルダの"
            "panels_similarity.csv"
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help=(
            "panel_imageが相対パスの場合の基準フォルダ。"
            "未指定時は現在位置やCSV周辺から自動探索"
        ),
    )
    parser.add_argument(
        "--row-y-tolerance-ratio",
        type=float,
        default=0.75,
        help=(
            "同じ行とみなすY方向許容幅を代表パネル高さに掛ける割合。"
            "デフォルト: 0.75"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="特徴抽出のバッチサイズ。デフォルト: 128",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoaderのワーカー数。Windowsでは0を推奨。デフォルト: 0",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda, cuda:0, cpuなど。未指定時は自動選択",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help=(
            "ResNet18の事前学習済み重みを使わない。"
            "通常は指定しないでください"
        ),
    )
    parser.add_argument(
        "--visualize-neighbors",
        action="store_true",
        help=(
            "対象パネルと左右2枚ずつを元画像上へ表示し、"
            "確認画像として保存します"
        ),
    )

    parser.add_argument(
        "--visualize-only",
        action="store_true",
        help=(
            "左右パネルの可視化だけを実行し、"
            "特徴抽出と類似度計算を行いません"
        ),
    )

    parser.add_argument(
        "--visualize-dir",
        type=Path,
        default=None,
        help=(
            "左右近傍の確認画像の保存先。未指定時は"
            "出力CSVと同じ階層のvisualize_neighbors"
        ),
    )

    parser.add_argument(
        "--similarity-method",
        type=str,
        choices=[
            "pixel",
            "resnet18",
            "yolo",
        ],
        default="pixel",
        help=(
            "類似度計算に使う特徴抽出方式。"
            "pixel: 画素値を直接比較、"
            "resnet18: ImageNet事前学習済みResNet18、"
            "yolo: 学習済みYOLO画像分類モデル。"
            "デフォルト: pixel"
        ),
    )

    parser.add_argument(
        "--classify-model",
        type=Path,
        default=None,
        help=(
            "--similarity-method yoloで使用する"
            "学習済みYOLO画像分類モデルのパス"
        ),
    )

    parser.add_argument(
        "--visualize-rows",
        action="store_true",
        help=(
            "パネルの行グループを元画像上に色分けして表示し、"
            "確認画像として保存します"
        ),
    )

    parser.add_argument(
        "--visualize-rows-dir",
        type=Path,
        default=None,
        help=(
            "行グループ確認画像の保存先。未指定時は"
            "データセット直下のvisualize/visualize_rows"
        ),
    )

    return parser.parse_args()

TARGET_SIZE = (224, 224)


def create_row_colors(
    row_count: int,
) -> dict[int, tuple[int, int, int]]:
    """
    row_idごとの描画色を生成する。

    戻り値:
        {
            0: (B, G, R),
            1: (B, G, R),
            ...
        }
    """
    if row_count <= 0:
        return {}

    colors: dict[
        int,
        tuple[int, int, int],
    ] = {}

    for row_id in range(row_count):
        hue = int(
            179 * row_id / max(row_count, 1)
        )

        hsv_color = np.uint8([
            [
                [
                    hue,
                    220,
                    255,
                ]
            ]
        ])

        bgr_color = cv2.cvtColor(
            hsv_color,
            cv2.COLOR_HSV2BGR,
        )[0, 0]

        colors[row_id] = (
            int(bgr_color[0]),
            int(bgr_color[1]),
            int(bgr_color[2]),
        )

    return colors

def draw_row_label(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    row_id: int,
    color: tuple[int, int, int],
    panel_width: float | None = None,
    panel_height: float | None = None,
) -> None:
    """
    パネル上に行番号を描画する。

    表示例:
        R0
        R1
        R2
    """
    image_height, image_width = image.shape[:2]

    x = int(round(center_x))
    y = int(round(center_y))

    x = max(
        0,
        min(x, image_width - 1),
    )

    y = max(
        0,
        min(y, image_height - 1),
    )

    # パネル矩形を描画
    if (
        panel_width is not None
        and panel_height is not None
        and not pd.isna(panel_width)
        and not pd.isna(panel_height)
    ):
        half_width = max(
            1,
            int(round(float(panel_width) / 2)),
        )

        half_height = max(
            1,
            int(round(float(panel_height) / 2)),
        )

        x1 = max(
            0,
            x - half_width,
        )

        y1 = max(
            0,
            y - half_height,
        )

        x2 = min(
            image_width - 1,
            x + half_width,
        )

        y2 = min(
            image_height - 1,
            y + half_height,
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2,
            cv2.LINE_AA,
        )

    # 中心点
    cv2.circle(
        image,
        (x, y),
        3,
        color,
        -1,
        cv2.LINE_AA,
    )

    label = f"R{row_id}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1

    text_size, baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness,
    )

    text_width, text_height = text_size

    text_x = x - text_width // 2
    text_y = y - 8

    text_x = max(
        0,
        min(
            text_x,
            image_width - text_width - 1,
        ),
    )

    text_y = max(
        text_height + baseline + 2,
        min(
            text_y,
            image_height - baseline - 1,
        ),
    )

    # ラベルの黒背景
    # cv2.rectangle(
    #     image,
    #     (
    #         max(0, text_x - 3),
    #         max(
    #             0,
    #             text_y - text_height - 3,
    #         ),
    #     ),
    #     (
    #         min(
    #             image_width - 1,
    #             text_x + text_width + 3,
    #         ),
    #         min(
    #             image_height - 1,
    #             text_y + baseline + 3,
    #         ),
    #     ),
    #     (0, 0, 0),
    #     -1,
    # )

    # cv2.putText(
    #     image,
    #     label,
    #     (text_x, text_y),
    #     font,
    #     font_scale,
    #     color,
    #     thickness,
    #     cv2.LINE_AA,
    # )

def visualize_panel_rows(
    frame: pd.DataFrame,
    csv_path: Path,
    output_dir: Path,
    dataset_root: Path | None,
) -> None:
    """
    row_idごとに色を変え、
    元画像上でパネル行を可視化する。

    元画像1枚につき、確認画像を1枚保存する。
    """
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    saved_count = 0
    failed_count = 0

    source_groups = frame.groupby(
        "source_image",
        sort=False,
    )

    for source_index, (
        source_image,
        source_group,
    ) in enumerate(
        tqdm(
            source_groups,
            desc="行グループ可視化",
            total=frame[
                "source_image"
            ].nunique(),
        ),
        start=1,
    ):
        source_path = resolve_source_image_path(
            source_image,
            csv_path,
            dataset_root,
        )

        image = imread_unicode(
            source_path
        )

        if image is None:
            print(
                f"[警告] 元画像を読み込めません: "
                f"{source_path}"
            )

            failed_count += 1
            continue

        row_ids = sorted(
            source_group[
                "row_id"
            ]
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )

        colors = create_row_colors(
            len(row_ids)
        )

        # row_idが必ず0始まりとは限らない場合にも対応
        row_color_map = {
            row_id: colors[color_index]
            for color_index, row_id
            in enumerate(row_ids)
        }

        # 行ごとにX座標順で描画
        for row_id, row_group in (
            source_group.groupby(
                "row_id",
                sort=True,
            )
        ):
            row_id = int(row_id)
            color = row_color_map[row_id]

            ordered_group = row_group.sort_values(
                "center_x"
            )

            previous_point: tuple[
                int,
                int,
            ] | None = None

            for panel_order, (
                _,
                panel_row,
            ) in enumerate(
                ordered_group.iterrows()
            ):
                center_x = float(
                    panel_row["center_x"]
                )

                center_y = float(
                    panel_row["center_y"]
                )

                panel_width = (
                    panel_row.get("width")
                    if "width" in frame.columns
                    else None
                )

                panel_height = (
                    panel_row.get("height")
                    if "height" in frame.columns
                    else None
                )

                draw_row_label(
                    image=image,
                    center_x=center_x,
                    center_y=center_y,
                    row_id=row_id,
                    color=color,
                    panel_width=panel_width,
                    panel_height=panel_height,
                )

                current_point = (
                    int(round(center_x)),
                    int(round(center_y)),
                )

                # 同じ行の中心点同士を線でつなぐ
                if previous_point is not None:
                    cv2.line(
                        image,
                        previous_point,
                        current_point,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

                previous_point = current_point

        # 左上へ概要を表示
        information_lines = [
            f"Source: {source_path.name}",
            f"Panels: {len(source_group)}",
            f"Rows: {len(row_ids)}",
        ]

        for line_index, text in enumerate(
            information_lines
        ):
            text_y = (
                25
                + line_index * 22
            )

            # 黒い縁取り
            cv2.putText(
                image,
                text,
                (10, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )

            cv2.putText(
                image,
                text,
                (10, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # 行ごとの凡例
        legend_x = 10
        legend_start_y = (
            25
            + len(information_lines) * 22
            + 10
        )

        for legend_index, row_id in enumerate(
            row_ids
        ):
            legend_y = (
                legend_start_y
                + legend_index * 22
            )

            # 凡例が画像からはみ出す場合は終了
            if legend_y >= image.shape[0] - 5:
                break

            color = row_color_map[row_id]

            panel_count = int(
                (
                    source_group["row_id"]
                    == row_id
                ).sum()
            )

            cv2.rectangle(
                image,
                (
                    legend_x,
                    legend_y - 12,
                ),
                (
                    legend_x + 16,
                    legend_y + 2,
                ),
                color,
                -1,
            )

            legend_text = (
                f"R{row_id}: "
                f"{panel_count} panels"
            )

            cv2.putText(
                image,
                legend_text,
                (
                    legend_x + 23,
                    legend_y,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )

            cv2.putText(
                image,
                legend_text,
                (
                    legend_x + 23,
                    legend_y,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        save_path = (
            output_dir
            / (
                f"{source_path.stem}_"
                f"{source_index:04d}_rows.jpg"
            )
        )

        success = imwrite_unicode(
            save_path,
            image,
            jpeg_quality=95,
        )

        if success:
            saved_count += 1
        else:
            print(
                f"[警告] 行確認画像を保存できません: "
                f"{save_path}"
            )

            failed_count += 1

    print()
    print("行グループの可視化が完了しました")
    print(f"保存数: {saved_count}")
    print(f"失敗数: {failed_count}")
    print(f"保存先: {output_dir}")

def load_resized_panel_image(
    image_path: Path,
) -> np.ndarray | None:
    """
    パネル画像を読み込み、
    分類データ作成時と同じ方法で
    224x224へ直接引き伸ばす。

    戻り値はOpenCVのBGR画像。
    shape: (224, 224, 3)
    """
    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        return None

    image = cv2.resize(
        image,
        TARGET_SIZE,
        interpolation=cv2.INTER_LINEAR,
    )

    return image

def extract_pixel_features(
    frame: pd.DataFrame,
    device: torch.device,
    batch_size: int,
) -> tuple[
    dict[str, torch.Tensor],
    list[str],
]:
    """
    画像の画素値を直接特徴として使用する。

    224 x 224 x 3
        ↓
    150528次元
        ↓
    PyTorchでL2正規化

    L2正規化はdevice上で実行する。
    正規化後の特徴量はVRAM節約のためCPUへ戻して保存する。
    """
    records = (
        frame[
            [
                "panel_id",
                "panel_path_resolved",
            ]
        ]
        .drop_duplicates("panel_id")
        .to_dict("records")
    )

    features: dict[
        str,
        torch.Tensor,
    ] = {}

    failed_panel_ids: list[str] = []

    for start_index in tqdm(
        range(
            0,
            len(records),
            batch_size,
        ),
        desc="画素特徴抽出",
    ):
        batch_records = records[
            start_index:
            start_index + batch_size
        ]

        batch_panel_ids: list[str] = []
        batch_feature_arrays: list[
            np.ndarray
        ] = []

        for record in batch_records:
            panel_id = str(
                record["panel_id"]
            )

            image_path = Path(
                record["panel_path_resolved"]
            )

            image = load_resized_panel_image(
                image_path
            )

            if image is None:
                failed_panel_ids.append(
                    panel_id
                )

                continue

            # 0～255を0～1へ変換
            image = (
                image.astype(
                    np.float32
                )
                / 255.0
            )

            # 224x224x3から150528次元へ平坦化
            feature_array = image.reshape(
                -1
            )

            batch_panel_ids.append(
                panel_id
            )

            batch_feature_arrays.append(
                feature_array
            )

        if not batch_feature_arrays:
            continue

        # 複数画像を1つの配列へまとめる
        stacked_features = np.stack(
            batch_feature_arrays,
            axis=0,
        )

        # NumPyからPyTorch Tensorへ変換
        feature_tensor = torch.from_numpy(
            stacked_features
        )

        # GPUまたはCPUへ転送
        feature_tensor = feature_tensor.to(
            device,
            non_blocking=(
                device.type == "cuda"
            ),
        )

        # 各画像の150528次元特徴をL2正規化
        feature_tensor = (
            torch.nn.functional.normalize(
                feature_tensor,
                p=2,
                dim=1,
                eps=1e-12,
            )
        )

        # VRAMへすべて保持するとメモリを使うため、
        # 正規化後はCPUへ戻す
        feature_tensor = (
            feature_tensor
            .detach()
            .cpu()
        )

        for panel_id, feature in zip(
            batch_panel_ids,
            feature_tensor,
        ):
            features[panel_id] = (
                feature.clone()
            )

    return features, failed_panel_ids

def resolve_source_image_path(
    value: str,
    csv_path: Path,
    dataset_root: Path | None,
) -> Path:
    """
    CSVのsource_imageから元画像の実ファイルを探す。
    """
    path = Path(str(value))

    if path.is_absolute():
        return path

    candidates: list[Path] = [
        Path.cwd() / path,
    ]

    if dataset_root is not None:
        candidates.append(
            dataset_root / path
        )

    candidates.extend([
        csv_path.parent / path,
        csv_path.parent.parent / path,
        csv_path.parent.parent.parent / path,
    ])

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    return candidates[0]

def imread_unicode(
    image_path: Path,
) -> np.ndarray | None:
    """
    日本語を含むWindowsパスにも対応した画像読み込み。
    """
    try:
        data = np.fromfile(
            str(image_path),
            dtype=np.uint8,
        )

        return cv2.imdecode(
            data,
            cv2.IMREAD_COLOR,
        )

    except Exception:
        return None


def imwrite_unicode(
    image_path: Path,
    image: np.ndarray,
    jpeg_quality: int = 95,
) -> bool:
    """
    日本語を含むWindowsパスにも対応した画像保存。
    """
    try:
        extension = image_path.suffix.lower()

        if extension in (".jpg", ".jpeg"):
            parameters = [
                cv2.IMWRITE_JPEG_QUALITY,
                jpeg_quality,
            ]
        else:
            parameters = []

        success, encoded = cv2.imencode(
            extension,
            image,
            parameters,
        )

        if not success:
            return False

        encoded.tofile(
            str(image_path)
        )

        return True

    except Exception:
        return False

def draw_neighbor_label(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    label: str,
    color: tuple[int, int, int],
    panel_width: float | None = None,
    panel_height: float | None = None,
) -> None:
    """
    パネル中心へT、L1、L2、R1、R2を描画する。
    widthとheightがあれば矩形も表示する。
    """
    image_height, image_width = image.shape[:2]

    x = int(round(center_x))
    y = int(round(center_y))

    x = max(
        0,
        min(x, image_width - 1),
    )

    y = max(
        0,
        min(y, image_height - 1),
    )

    # widthとheightが存在する場合は検出矩形を描く
    if (
        panel_width is not None
        and panel_height is not None
        and not pd.isna(panel_width)
        and not pd.isna(panel_height)
    ):
        half_width = int(
            round(float(panel_width) / 2)
        )

        half_height = int(
            round(float(panel_height) / 2)
        )

        x1 = max(
            0,
            x - half_width,
        )

        y1 = max(
            0,
            y - half_height,
        )

        x2 = min(
            image_width - 1,
            x + half_width,
        )

        y2 = min(
            image_height - 1,
            y + half_height,
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

    # 中心点
    cv2.circle(
        image,
        (x, y),
        4,
        color,
        -1,
        cv2.LINE_AA,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2

    text_size, baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness,
    )

    text_width, text_height = text_size

    text_x = x - text_width // 2
    text_y = y - 10

    text_x = max(
        0,
        min(
            text_x,
            image_width - text_width - 1,
        ),
    )

    text_y = max(
        text_height + baseline + 2,
        min(
            text_y,
            image_height - baseline - 1,
        ),
    )

    # ラベル背景
    background_x1 = max(
        0,
        text_x - 3,
    )

    background_y1 = max(
        0,
        text_y - text_height - 3,
    )

    background_x2 = min(
        image_width - 1,
        text_x + text_width + 3,
    )

    background_y2 = min(
        image_height - 1,
        text_y + baseline + 3,
    )

    cv2.rectangle(
        image,
        (background_x1, background_y1),
        (background_x2, background_y2),
        (0, 0, 0),
        -1,
    )

    cv2.putText(
        image,
        label,
        (text_x, text_y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )

def visualize_horizontal_neighbors(
    frame: pd.DataFrame,
    csv_path: Path,
    output_dir: Path,
    dataset_root: Path | None,
) -> None:
    """
    対象パネルごとに、左右2枚ずつを元画像上へ表示する。

    T  : 対象
    L1 : 左隣
    L2 : 左から2枚目
    R1 : 右隣
    R2 : 右から2枚目
    """
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # panel_idから行情報を取得するための辞書
    panel_rows = {
        str(row["panel_id"]): row
        for _, row in frame.iterrows()
    }

    color_map = {
        "T": (0, 0, 255),       # 赤
        "L1": (255, 128, 0),    # 青系
        "L2": (255, 255, 0),    # 水色
        "R1": (0, 255, 0),      # 緑
        "R2": (0, 255, 255),    # 黄色
    }

    saved_count = 0
    failed_count = 0

    source_groups = frame.groupby(
        "source_image",
        sort=False,
    )

    for source_index, (
        source_image,
        source_group,
    ) in enumerate(
        tqdm(
            source_groups,
            desc="左右近傍可視化",
            total=frame["source_image"].nunique(),
        ),
        start=1,
    ):
        source_path = resolve_source_image_path(
            source_image,
            csv_path,
            dataset_root,
        )

        original_image = imread_unicode(
            source_path
        )

        if original_image is None:
            print(
                f"[警告] 元画像を読み込めません: "
                f"{source_path}"
            )

            failed_count += len(
                source_group
            )

            continue

        # 元画像単位の保存フォルダ
        source_output_dir = (
            output_dir
            / f"{source_path.stem}_{source_index:04d}"
        )

        source_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for _, target_row in source_group.iterrows():
            visualization = (
                original_image.copy()
            )

            target_id = str(
                target_row["panel_id"]
            )

            # 描画対象を登録
            draw_targets = [
                (
                    "T",
                    target_id,
                ),
                (
                    "L2",
                    target_row[
                        "left2_panel_id"
                    ],
                ),
                (
                    "L1",
                    target_row[
                        "left1_panel_id"
                    ],
                ),
                (
                    "R1",
                    target_row[
                        "right1_panel_id"
                    ],
                ),
                (
                    "R2",
                    target_row[
                        "right2_panel_id"
                    ],
                ),
            ]

            for label, panel_id in draw_targets:
                if pd.isna(panel_id):
                    continue

                panel_id = str(
                    panel_id
                )

                panel_row = panel_rows.get(
                    panel_id
                )

                if panel_row is None:
                    continue

                panel_width = (
                    panel_row.get("width")
                    if "width" in frame.columns
                    else None
                )

                panel_height = (
                    panel_row.get("height")
                    if "height" in frame.columns
                    else None
                )

                draw_neighbor_label(
                    image=visualization,
                    center_x=float(
                        panel_row["center_x"]
                    ),
                    center_y=float(
                        panel_row["center_y"]
                    ),
                    label=label,
                    color=color_map[label],
                    panel_width=panel_width,
                    panel_height=panel_height,
                )

            # 左上に対象情報を表示
            information_lines = [
                f"Target: {target_id}",
                f"Row: {int(target_row['row_id'])}",
                (
                    "L2="
                    f"{target_row['left2_panel_id']}"
                ),
                (
                    "L1="
                    f"{target_row['left1_panel_id']}"
                ),
                (
                    "R1="
                    f"{target_row['right1_panel_id']}"
                ),
                (
                    "R2="
                    f"{target_row['right2_panel_id']}"
                ),
            ]

            for line_index, text in enumerate(
                information_lines
            ):
                text_y = 25 + line_index * 20

                cv2.putText(
                    visualization,
                    text,
                    (10, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    visualization,
                    text,
                    (10, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            save_path = (
                source_output_dir
                / f"{target_id}_neighbors.jpg"
            )

            success = imwrite_unicode(
                save_path,
                visualization,
                jpeg_quality=95,
            )

            if success:
                saved_count += 1
            else:
                print(
                    f"[警告] 確認画像を保存できません: "
                    f"{save_path}"
                )

                failed_count += 1

    print()
    print("左右近傍の可視化が完了しました")
    print(f"保存数: {saved_count}")
    print(f"失敗数: {failed_count}")
    print(f"保存先: {output_dir}")


def resolve_device(device_option: str | None) -> torch.device:
    if device_option is not None:
        device = torch.device(device_option)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDAが利用できません。--device cpuを指定してください")

    return device

def format_elapsed_time(
    elapsed_seconds: float,
) -> str:
    hours = int(
        elapsed_seconds // 3600
    )

    minutes = int(
        (elapsed_seconds % 3600) // 60
    )

    seconds = (
        elapsed_seconds % 60
    )

    if hours > 0:
        return (
            f"{hours}時間"
            f"{minutes}分"
            f"{seconds:.2f}秒"
        )

    if minutes > 0:
        return (
            f"{minutes}分"
            f"{seconds:.2f}秒"
        )

    return f"{seconds:.3f}秒"

def resolve_panel_path(
    value: str,
    csv_path: Path,
    dataset_root: Path | None,
) -> Path:
    path = Path(str(value))

    if path.is_absolute():
        return path

    candidates: list[Path] = [Path.cwd() / path]

    if dataset_root is not None:
        candidates.append(dataset_root / path)

    candidates.extend(
        [
            csv_path.parent / path,
            csv_path.parent.parent / path,
            csv_path.parent.parent.parent / path,
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    return candidates[0]


def load_metadata(
    csv_path: Path,
    dataset_root: Path | None,
) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSVが見つかりません: {csv_path}")

    frame = pd.read_csv(csv_path)
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"CSVに必要な列がありません: {sorted(missing_columns)}"
        )

    if frame.empty:
        raise ValueError("CSVにパネル情報がありません")

    for column in ("center_x", "center_y", "height"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    invalid_coordinates = frame[["center_x", "center_y"]].isna().any(axis=1)
    if invalid_coordinates.any():
        print(
            f"[警告] 座標が不正な{int(invalid_coordinates.sum())}行を除外します"
        )
        frame = frame.loc[~invalid_coordinates].copy()

    frame["panel_path_resolved"] = frame["panel_image"].map(
        lambda value: resolve_panel_path(value, csv_path, dataset_root)
    )

    missing_images = ~frame["panel_path_resolved"].map(Path.exists)
    if missing_images.any():
        print(
            f"[警告] 見つからないパネル画像: {int(missing_images.sum())}枚"
        )
        for path in frame.loc[missing_images, "panel_path_resolved"].head(10):
            print(f"  {path}")

    return frame


def assign_rows_in_source(
    source_group: pd.DataFrame,
    tolerance_ratio: float,
) -> pd.DataFrame:
    """center_yが近いパネルを同じ水平行へまとめる。"""
    group = source_group.copy()

    valid_heights = group.loc[group["height"] > 0, "height"].dropna()
    representative_height = (
        float(valid_heights.median()) if not valid_heights.empty else 1.0
    )
    y_tolerance = max(1.0, representative_height * tolerance_ratio)

    row_members: list[list[int]] = []

    for index in group.sort_values("center_y").index:
        center_y = float(group.at[index, "center_y"])

        if not row_members:
            row_members.append([index])
            continue

        row_center_values = np.asarray(
            [
                float(group.loc[members, "center_y"].median())
                for members in row_members
            ],
            dtype=np.float64,
        )
        distances = np.abs(row_center_values - center_y)
        nearest_row = int(np.argmin(distances))

        if float(distances[nearest_row]) <= y_tolerance:
            row_members[nearest_row].append(index)
        else:
            row_members.append([index])

    row_members.sort(
        key=lambda members: float(group.loc[members, "center_y"].median())
    )

    group["row_id"] = -1
    group["row_center_y"] = np.nan
    group["row_y_tolerance"] = y_tolerance

    for row_id, members in enumerate(row_members):
        row_center_y = float(group.loc[members, "center_y"].median())
        group.loc[members, "row_id"] = row_id
        group.loc[members, "row_center_y"] = row_center_y

    group["row_id"] = group["row_id"].astype(int)
    return group


def assign_all_rows(
    frame: pd.DataFrame,
    tolerance_ratio: float,
) -> pd.DataFrame:
    groups = [
        assign_rows_in_source(group, tolerance_ratio)
        for _, group in frame.groupby("source_image", sort=False)
    ]
    if not groups:
        return frame.copy()
    return pd.concat(groups).sort_index()


def add_horizontal_neighbors(frame: pd.DataFrame) -> pd.DataFrame:
    """同じ元画像かつ同じ行の中で、左右2枚ずつを選ぶ。"""
    result = frame.copy()

    for slot in NEIGHBOR_SLOTS:
        result[f"{slot}_panel_id"] = None
        result[f"{slot}_panel_image"] = None

    for _, row_group in result.groupby(
        ["source_image", "row_id"],
        sort=False,
    ):
        ordered_indices = row_group.sort_values("center_x").index.to_list()

        for position, current_index in enumerate(ordered_indices):
            neighbor_positions = {
                "left2": position - 2,
                "left1": position - 1,
                "right1": position + 1,
                "right2": position + 2,
            }

            for slot, neighbor_position in neighbor_positions.items():
                if not 0 <= neighbor_position < len(ordered_indices):
                    continue

                neighbor_index = ordered_indices[neighbor_position]
                result.at[current_index, f"{slot}_panel_id"] = result.at[
                    neighbor_index, "panel_id"
                ]
                result.at[current_index, f"{slot}_panel_image"] = result.at[
                    neighbor_index, "panel_image"
                ]

    return result


class PanelDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        transform,
    ) -> None:
        self.records = (
            frame[
                [
                    "panel_id",
                    "panel_path_resolved",
                ]
            ]
            .drop_duplicates("panel_id")
            .to_dict("records")
        )

        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]

        panel_id = str(
            record["panel_id"]
        )

        image_path = Path(
            record["panel_path_resolved"]
        )

        image = load_resized_panel_image(
            image_path
        )

        if image is None:
            dummy = Image.new(
                "RGB",
                TARGET_SIZE,
                color=(0, 0, 0),
            )

            return (
                panel_id,
                self.transform(dummy),
                False,
            )

        # OpenCVのBGRからRGBへ変更
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        image = Image.fromarray(image)

        tensor = self.transform(image)

        return panel_id, tensor, True


def create_feature_extractor(
    device: torch.device,
    no_pretrained: bool,
):
    weights = (
        None
        if no_pretrained
        else ResNet18_Weights.DEFAULT
    )

    model = resnet18(
        weights=weights
    )

    transform = transforms.Compose([
        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ])

    model.fc = torch.nn.Identity()
    model = model.to(device)
    model.eval()

    return model, transform

def extract_yolo_features(
    frame: pd.DataFrame,
    model_path: Path,
    device_option: str | None,
    batch_size: int,
) -> tuple[
    dict[str, np.ndarray],
    list[str],
]:
    """
    学習済みYOLO画像分類モデルから
    分類ヘッド直前の埋め込み特徴を取得する。
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"YOLO分類モデルが見つかりません: "
            f"{model_path}"
        )

    model = YOLO(
        str(model_path)
    )

    if model.task != "classify":
        raise ValueError(
            "指定されたYOLOモデルは"
            "画像分類モデルではありません。"
            f" task={model.task}"
        )

    print(f"YOLO分類モデル: {model_path}")
    print(f"YOLO task: {model.task}")
    print(f"YOLO classes: {model.names}")

    records = (
        frame[
            [
                "panel_id",
                "panel_path_resolved",
            ]
        ]
        .drop_duplicates("panel_id")
        .to_dict("records")
    )

    features: dict[str, np.ndarray] = {}
    failed_panel_ids: list[str] = []

    for start_index in tqdm(
        range(
            0,
            len(records),
            batch_size,
        ),
        desc="YOLO分類特徴抽出",
    ):
        batch_records = records[
            start_index:
            start_index + batch_size
        ]

        batch_images: list[np.ndarray] = []
        valid_records: list[dict] = []

        for record in batch_records:
            panel_id = str(
                record["panel_id"]
            )

            image_path = Path(
                record["panel_path_resolved"]
            )

            image = load_resized_panel_image(
                image_path
            )

            if image is None:
                failed_panel_ids.append(
                    panel_id
                )
                continue

            # Ultralyticsへ渡すNumPy画像は
            # OpenCVのBGR画像のままでよい
            batch_images.append(image)
            valid_records.append(record)

        if not batch_images:
            continue

        embed_options = {
            "source": batch_images,
            "imgsz": 224,
            "verbose": False,
        }

        if device_option is not None:
            embed_options["device"] = (
                device_option
            )

        try:
            embeddings = model.embed(
                **embed_options
            )
        except Exception as error:
            raise RuntimeError(
                "YOLO分類モデルから特徴を"
                "取得できませんでした。\n"
                "Ultralyticsのバージョンが古い場合は、"
                "pip install -U ultralyticsで"
                "更新してください。"
            ) from error

        embeddings = list(embeddings)

        if len(embeddings) != len(valid_records):
            raise RuntimeError(
                "YOLO特徴数と入力画像数が"
                "一致しません。\n"
                f"入力画像数: {len(valid_records)}\n"
                f"特徴数: {len(embeddings)}"
            )

        for record, embedding in zip(
            valid_records,
            embeddings,
        ):
            panel_id = str(
                record["panel_id"]
            )

            if isinstance(
                embedding,
                torch.Tensor,
            ):
                feature = (
                    embedding
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )
            else:
                feature = np.asarray(
                    embedding,
                    dtype=np.float32,
                )

            # どのようなshapeでも1次元へ統一
            feature = feature.reshape(-1)

            norm = float(
                np.linalg.norm(feature)
            )

            if norm <= 1e-12:
                failed_panel_ids.append(
                    panel_id
                )
                continue

            feature = (
                feature / norm
            ).astype(np.float32)

            features[panel_id] = feature

    if features:
        first_feature = next(
            iter(features.values())
        )

        print(
            "YOLO特徴次元:",
            first_feature.shape[0],
        )

    return features, failed_panel_ids


def extract_resnet18_features(
    frame: pd.DataFrame,
    device: torch.device,
    batch_size: int,
    workers: int,
    no_pretrained: bool,
) -> tuple[dict[str, np.ndarray], list[str]]:
    model, transform = create_feature_extractor(device, no_pretrained)
    dataset = PanelDataset(frame, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    features: dict[str, np.ndarray] = {}
    failed_panel_ids: list[str] = []

    with torch.inference_mode():
        for panel_ids, images, valid_flags in tqdm(
            loader,
            desc="特徴抽出",
        ):
            images = images.to(device, non_blocking=True)
            batch_features = model(images)
            batch_features = torch.nn.functional.normalize(
                batch_features,
                p=2,
                dim=1,
            )
            batch_features_np = batch_features.cpu().numpy()

            for panel_id, feature, is_valid in zip(
                panel_ids,
                batch_features_np,
                valid_flags,
            ):
                if bool(is_valid):
                    features[str(panel_id)] = feature
                else:
                    failed_panel_ids.append(str(panel_id))

    return features, failed_panel_ids


def cosine_similarity_normalized(
    feature_a: np.ndarray,
    feature_b: np.ndarray,
) -> float:
    """L2正規化済み特徴同士なので、内積がコサイン類似度になる。"""
    return float(np.clip(np.dot(feature_a, feature_b), -1.0, 1.0))


def add_similarities(
    frame: pd.DataFrame,
    features: dict[str, np.ndarray],
) -> pd.DataFrame:
    result = frame.copy()

    # 左右4枚との類似度を計算
    for slot in NEIGHBOR_SLOTS:
        similarities: list[float] = []

        for _, row in result.iterrows():
            current_id = str(row["panel_id"])
            neighbor_id = row[f"{slot}_panel_id"]

            # その位置に近傍パネルがない
            if pd.isna(neighbor_id):
                similarities.append(np.nan)
                continue

            current_feature = features.get(current_id)
            neighbor_feature = features.get(str(neighbor_id))

            # 対象または近傍の画像特徴がない
            if (
                current_feature is None
                or neighbor_feature is None
            ):
                similarities.append(np.nan)
                continue

            similarity = cosine_similarity_normalized(
                current_feature,
                neighbor_feature,
            )

            similarities.append(similarity)

        result[f"{slot}_similarity"] = similarities

    similarity_columns = [
        f"{slot}_similarity"
        for slot in NEIGHBOR_SLOTS
    ]

    # 念のため数値型に統一
    result[similarity_columns] = result[
        similarity_columns
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # 有効な近傍数
    result["valid_neighbor_count"] = (
        result[similarity_columns]
        .notna()
        .sum(axis=1)
    )

    # 最大、平均、最小類似度
    result["max_neighbor_similarity"] = (
        result[similarity_columns]
        .max(
            axis=1,
            skipna=True,
        )
    )

    result["mean_neighbor_similarity"] = (
        result[similarity_columns]
        .mean(
            axis=1,
            skipna=True,
        )
    )

    result["min_neighbor_similarity"] = (
        result[similarity_columns]
        .min(
            axis=1,
            skipna=True,
        )
    )

    # 近傍がない行を除外してidxmaxを実行
    result["max_similarity_slot"] = None

    valid_mask = (
        result["valid_neighbor_count"] > 0
    )

    result.loc[
        valid_mask,
        "max_similarity_slot",
    ] = (
        result.loc[
            valid_mask,
            similarity_columns,
        ]
        .idxmax(axis=1)
        .str.replace(
            "_similarity",
            "",
            regex=False,
        )
    )

    all_na_mask = (
        result[similarity_columns]
        .isna()
        .all(axis=1)
    )

    print(
        "[情報] 左右類似度がすべて欠損のパネル:",
        int(all_na_mask.sum()),
    )

    if all_na_mask.any():
        print(
            result.loc[
                all_na_mask,
                [
                    "panel_id",
                    "source_image",
                    "row_id",
                    "center_x",
                    "center_y",
                    "left2_panel_id",
                    "left1_panel_id",
                    "right1_panel_id",
                    "right2_panel_id",
                ],
            ].head(20).to_string(index=False)
        )

    # 最大類似度になったパネルID
    def get_max_panel_id(row: pd.Series):
        slot = row["max_similarity_slot"]

        if not isinstance(slot, str):
            return None

        return row.get(
            f"{slot}_panel_id"
        )

    result["max_similarity_panel_id"] = (
        result.apply(
            get_max_panel_id,
            axis=1,
        )
    )

    return result


def main() -> None:
    args = parse_args()

    if (
        args.visualize_only
        and not args.visualize_neighbors
        and not args.visualize_rows
    ):
        raise ValueError(
            "--visualize-onlyを使用する場合は、"
            "--visualize-neighborsまたは"
            "--visualize-rowsも指定してください"
        )

    if args.row_y_tolerance_ratio <= 0:
        raise ValueError("--row-y-tolerance-ratioは0より大きくしてください")
    if args.batch_size <= 0:
        raise ValueError("--batch-sizeは1以上にしてください")
    if args.workers < 0:
        raise ValueError("--workersは0以上にしてください")

    csv_path = args.csv.resolve()
    output_path = (
        args.output.resolve()
        if args.output is not None
        else csv_path.with_name("panels_similarity.csv")
    )
    dataset_root = (
        args.dataset_root.resolve()
        if args.dataset_root is not None
        else None
    )
    device: torch.device | None = None

    if args.similarity_method in (
        "pixel",
        "resnet18",
    ):
        device = resolve_device(
            args.device
        )

    print(f"入力CSV: {csv_path}")
    print(f"出力CSV: {output_path}")
    print(f"類似度方式: {args.similarity_method}")

    if args.similarity_method == "resnet18":
        print(f"PyTorchデバイス: {device}")

    elif args.similarity_method == "yolo":
        print(
            "YOLOデバイス: "
            f"{args.device if args.device is not None else '自動選択'}"
        )

    elif args.similarity_method == "pixel":
        print(
            f"Pixelデバイス: {device}"
        )

    frame = load_metadata(csv_path, dataset_root)
    print(f"パネル数: {len(frame)}")
    print(f"元画像数: {frame['source_image'].nunique()}")

    print("パネル行と左右近傍を判定しています...")

    frame = assign_all_rows(
        frame,
        args.row_y_tolerance_ratio,
    )

    frame = add_horizontal_neighbors(
        frame
    )

    # ---------------------------------
    # 行グループの可視化
    # ---------------------------------
    if args.visualize_rows:
        visualize_rows_dir = (
            args.visualize_rows_dir.resolve()
            if args.visualize_rows_dir is not None
            else (
                output_path.parent.parent
                / "visualize"
                / "visualize_rows"
            )
        )

        visualize_panel_rows(
            frame=frame,
            csv_path=csv_path,
            output_dir=visualize_rows_dir,
            dataset_root=dataset_root,
        )


    # ---------------------------------
    # 左右近傍の可視化
    # ---------------------------------
    if args.visualize_neighbors:
        visualize_neighbors_dir = (
            args.visualize_dir.resolve()
            if args.visualize_dir is not None
            else (
                output_path.parent.parent
                / "visualize"
                / "visualize_neighbors"
            )
        )

        visualize_horizontal_neighbors(
            frame=frame,
            csv_path=csv_path,
            output_dir=visualize_neighbors_dir,
            dataset_root=dataset_root,
        )


    # ---------------------------------
    # 可視化のみならここで終了
    # ---------------------------------
    if args.visualize_only:
        print()
        print("可視化のみの処理が完了しました")
        print("特徴抽出と類似度計算は行いません")
        return

    print(
        f"類似度計算方式: "
        f"{args.similarity_method}"
    )

    feature_start_time = time.perf_counter()

    if args.similarity_method == "pixel":
        features, failed_panel_ids = (
            extract_pixel_features(
                frame
            )
        )

    elif args.similarity_method == "resnet18":
        if device is None:
            raise RuntimeError(
                "ResNet18用デバイスが初期化されていません"
            )

        features, failed_panel_ids = (
            extract_resnet18_features(
                frame=frame,
                device=device,
                batch_size=args.batch_size,
                workers=args.workers,
                no_pretrained=args.no_pretrained,
            )
        )

    elif args.similarity_method == "yolo":
        if args.classify_model is None:
            raise ValueError(
                "--similarity-method yoloを"
                "使用する場合は、"
                "--classify-modelを指定してください"
            )

        features, failed_panel_ids = (
            extract_yolo_features(
                frame=frame,
                model_path=args.classify_model.resolve(),
                device_option=args.device,
                batch_size=args.batch_size,
            )
        )

    else:
        raise ValueError(
            "未対応の類似度計算方式です: "
            f"{args.similarity_method}"
        )

    feature_elapsed_time = (
        time.perf_counter()
        - feature_start_time
    )

    print(
        "特徴抽出時間: "
        f"{format_elapsed_time(feature_elapsed_time)}"
    )

    if features:
        first_panel_id = next(iter(features))
        first_feature = features[first_panel_id]

        print(
            f"最初のパネルID: {first_panel_id}"
        )
        print(
            f"特徴量shape: {first_feature.shape}"
        )
        print(
            f"特徴量先頭10要素: "
            f"{first_feature[:10]}"
        )
        print(
            f"特徴量L2ノルム: "
            f"{np.linalg.norm(first_feature):.6f}"
        )
    
    print(f"特徴抽出成功: {len(features)}枚")
    print(f"特徴抽出失敗: {len(failed_panel_ids)}枚")

    print("左右近傍とのコサイン類似度を計算しています...")

    similarity_start_time = time.perf_counter()

    result = add_similarities(
        frame,
        features,
    )

    similarity_elapsed_time = (
        time.perf_counter()
        - similarity_start_time
    )

    print(
        "類似度計算時間: "
        f"{format_elapsed_time(similarity_elapsed_time)}"
    )

    result["similarity_method"] = (
        args.similarity_method
    )

    result["feature_dimension"] = (
        len(next(iter(features.values())))
        if features
        else 0
    )

    result = result.drop(
        columns=["panel_path_resolved"]
    )


    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    valid_count = int(result["max_neighbor_similarity"].notna().sum())
    print()
    print("処理が完了しました")
    print(f"出力件数: {len(result)}")
    print(f"類似度計算済み: {valid_count}")
    print(f"近傍なし・画像読込失敗: {len(result) - valid_count}")
    print(f"保存先: {output_path}")


if __name__ == "__main__":
    main()
