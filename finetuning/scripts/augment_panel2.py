#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""増幅済みCSVからcluster_disconnectionの元画像に対して上下反転画像と追加行を作成する。

対象規則:
- final_label == "cluster_disconnection" かつ 元画像行（original）のみ:
    上下反転（vertical_flip）を生成して追加する
    （元スクリプトで左右反転済みの場合は、元画像 + 左右反転 + 上下反転 = 合計3倍になる）
- すでに増幅された行（is_augmented == True / augmentation_type != "original"）:
    二重反転を防ぐため処理対象外とする
- hotspot / normal:
    追加しない

追加行では、画像パスと増幅管理列以外の値を元行からそのまま引き継ぐ。
元CSVと元画像は変更しない。
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image, ImageOps


CLUSTER_LABEL = "cluster_disconnection"
HOTSPOT_LABEL = "hotspot"
TARGET_OPERATION = "vertical_flip"
TARGET_SUFFIX = "vflip"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "増幅済みCSVを読み込み、cluster_disconnectionの元画像に対して"
            "上下反転（vertical_flip）の画像と行を追加します"
        )
    )
    parser.add_argument("--csv", required=True, type=Path, help="入力CSV（増幅済みCSV）")
    parser.add_argument("--output-csv", required=True, type=Path, help="出力CSV")
    parser.add_argument(
        "--output-image-dir",
        required=True,
        type=Path,
        help="生成した上下反転画像の保存先",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("."),
        help="入力CSV内の相対画像パスを解決する基準フォルダ",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "出力CSVへ相対画像パスを記録するときの基準フォルダ。"
            "省略時はdataset-root"
        ),
    )
    parser.add_argument(
        "--image-col",
        default="panel_image",
        help="パネル画像パス列",
    )
    parser.add_argument(
        "--label-col",
        default="final_label",
        help="増幅対象の判定に使用するラベル列",
    )
    parser.add_argument(
        "--path-mode",
        choices=["relative", "absolute"],
        default="relative",
        help="追加行の画像パスを相対パスまたは絶対パスで保存",
    )
    parser.add_argument(
        "--overwrite-images",
        action="store_true",
        help="同名の生成画像が存在する場合に上書きする",
    )
    parser.add_argument(
        "--replace-output-csv",
        action="store_true",
        help="出力CSVが存在する場合に上書きする",
    )
    parser.add_argument(
        "--verify-all-images",
        action="store_true",
        help="増幅対象以外を含む全行の画像存在も確認する",
    )
    return parser.parse_args()


def safe_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def resolve_path(value, root: Path) -> Path:
    path = Path(safe_text(value))
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def atomic_save_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    df.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def is_original_mask(df: pd.DataFrame) -> pd.Series:
    """元画像行（未増幅行）のみTrueとなるマスクを返す。"""
    if "augmentation_type" in df.columns:
        return df["augmentation_type"].map(safe_text) == "original"
    if "is_augmented" in df.columns:
        return ~df["is_augmented"].map(
            lambda v: safe_text(v).lower() in {"true", "1", "yes"}
        )
    return pd.Series(True, index=df.index)


def apply_vertical_flip(image: Image.Image) -> Image.Image:
    return ImageOps.flip(image)


def stable_source_key(source_path: Path) -> str:
    """同名画像の衝突を避ける短い識別子（元スクリプトと同一仕様）。"""
    return hashlib.sha1(
        str(source_path).encode("utf-8")
    ).hexdigest()[:12]


def output_extension(source_path: Path) -> str:
    suffix = source_path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
        return suffix
    return ".png"


def make_augmented_path(
    source_path: Path,
    output_dir: Path,
) -> Path:
    key = stable_source_key(source_path)
    extension = output_extension(source_path)
    filename = f"{source_path.stem}__{key}__{TARGET_SUFFIX}{extension}"
    return output_dir / filename


def save_image(image: Image.Image, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix in {".jpg", ".jpeg"}:
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(path, quality=95, subsampling=0)
    else:
        image.save(path)


def path_for_csv(
    generated_path: Path,
    path_mode: str,
    output_root: Path,
) -> str:
    generated_path = generated_path.resolve()
    if path_mode == "absolute":
        return str(generated_path)

    try:
        return str(generated_path.relative_to(output_root.resolve()))
    except ValueError as error:
        raise ValueError(
            "生成画像がoutput-rootの外側にあるため相対パスを作れません。\n"
            f"generated={generated_path}\n"
            f"output_root={output_root.resolve()}\n"
            "--output-rootを変更するか、--path-mode absoluteを指定してください。"
        ) from error


def validate_input(df: pd.DataFrame, args) -> pd.Series:
    missing_columns = {
        args.image_col,
        args.label_col,
    } - set(df.columns)

    if missing_columns:
        raise KeyError(
            f"CSVに必要な列がありません: {sorted(missing_columns)}\n"
            f"CSV列一覧: {df.columns.tolist()}"
        )

    labels = df[args.label_col].map(safe_text)
    orig_mask = is_original_mask(df)

    # すでにcluster_disconnectionのvertical_flipが存在する場合は二重追加を防止
    if "augmentation_type" in df.columns:
        already_vflipped = (
            (labels == CLUSTER_LABEL)
            & (df["augmentation_type"].map(safe_text) == TARGET_OPERATION)
        ).sum()
        if already_vflipped > 0:
            raise ValueError(
                f"入力CSVにはすでに {CLUSTER_LABEL} の {TARGET_OPERATION} 行が"
                f"{int(already_vflipped):,}件含まれています。二重追加を防ぐため中断しました。"
            )

    target_mask = (labels == CLUSTER_LABEL) & orig_mask
    if int(target_mask.sum()) == 0:
        raise ValueError(
            f"増幅対象の元画像行（{args.label_col} == {CLUSTER_LABEL!r} かつ original）がありません。\n"
            f"ラベル内訳: {labels.value_counts().head(20).to_dict()}"
        )

    return target_mask


def main():
    args = parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(f"入力CSVが見つかりません: {args.csv}")

    if args.output_csv.exists() and not args.replace_output_csv:
        raise FileExistsError(
            f"出力CSVがすでに存在します: {args.output_csv}\n"
            "上書きする場合は--replace-output-csvを指定してください。"
        )

    output_root = args.output_root or args.dataset_root
    df = pd.read_csv(args.csv, low_memory=False)
    target_mask = validate_input(df, args)

    labels = df[args.label_col].map(safe_text)

    if args.verify_all_images:
        paths_to_check = df.index
    else:
        paths_to_check = df.index[target_mask]

    missing_images = []
    for index in paths_to_check:
        image_value = df.at[index, args.image_col]
        if not safe_text(image_value):
            missing_images.append(f"row={index}: 画像パスが空欄")
            continue
        source_path = resolve_path(image_value, args.dataset_root)
        if not source_path.is_file():
            missing_images.append(f"row={index}: {source_path}")

    if missing_images:
        preview = "\n".join(missing_images[:10])
        raise FileNotFoundError(
            f"画像が{len(missing_images)}件見つかりません。\n{preview}"
        )

    args.output_image_dir.mkdir(parents=True, exist_ok=True)

    result_df = df.copy()
    management_defaults = {
        "is_augmented": False,
        "augmentation_type": "original",
        "augmentation_source_index": "",
        "augmentation_source_image": "",
    }
    for column, default in management_defaults.items():
        if column not in result_df.columns:
            result_df[column] = default

    augmented_rows = []
    created_images = 0
    reused_images = 0
    counts = CounterLike()

    target_indices = df.index[target_mask].tolist()
    total_targets = len(target_indices)

    for number, index in enumerate(target_indices, start=1):
        source_row = df.loc[index]
        label = safe_text(source_row[args.label_col])
        source_path = resolve_path(source_row[args.image_col], args.dataset_root)

        with Image.open(source_path) as opened:
            source_image = opened.copy()

        generated_path = make_augmented_path(
            source_path,
            args.output_image_dir,
        )

        if generated_path.exists() and not args.overwrite_images:
            reused_images += 1
        else:
            augmented_image = apply_vertical_flip(source_image)
            save_image(augmented_image, generated_path)
            created_images += 1

        new_row = source_row.copy()
        new_row[args.image_col] = path_for_csv(
            generated_path,
            args.path_mode,
            output_root,
        )
        new_row["is_augmented"] = True
        new_row["augmentation_type"] = TARGET_OPERATION
        new_row["augmentation_source_index"] = int(index)
        new_row["augmentation_source_image"] = safe_text(
            source_row[args.image_col]
        )

        augmented_rows.append(new_row)
        counts.add(label, TARGET_OPERATION)

        print(
            f"\r上下反転中: {number:,} / {total_targets:,}",
            end="",
            flush=True,
        )

    print()

    if augmented_rows:
        augmented_df = pd.DataFrame(augmented_rows)
        result_df = pd.concat(
            [result_df, augmented_df[result_df.columns]],
            ignore_index=True,
        )

    atomic_save_csv(result_df, args.output_csv)

    original_counts = labels.value_counts()
    output_labels = result_df[args.label_col].map(safe_text)
    output_counts = output_labels.value_counts()

    print("\n完了")
    print(f"入力CSV: {args.csv}")
    print(f"出力CSV: {args.output_csv}")
    print(f"生成画像フォルダ: {args.output_image_dir}")
    print(f"元行数: {len(df):,}")
    print(f"追加行数: {len(augmented_rows):,}")
    print(f"出力行数: {len(result_df):,}")
    print(f"新規生成画像数: {created_images:,}")
    print(f"既存画像再利用数: {reused_images:,}")

    print("\nクラス別件数:")
    for label in ["normal", CLUSTER_LABEL, HOTSPOT_LABEL]:
        before = int(original_counts.get(label, 0))
        after = int(output_counts.get(label, 0))
        print(f"  {label}: {before:,} -> {after:,}")

    print("\n増幅内訳:")
    for key, value in counts.sorted_items():
        label, operation = key
        print(f"  {label} / {operation}: {value:,}")


class CounterLike:
    """collections.Counter相当の最小実装。依存を明示的に保つ。"""

    def __init__(self):
        self.values = {}

    def add(self, label: str, operation: str):
        key = (label, operation)
        self.values[key] = self.values.get(key, 0) + 1

    def sorted_items(self) -> Iterable:
        return sorted(self.values.items(), key=lambda item: item[0])


if __name__ == "__main__":
    main()