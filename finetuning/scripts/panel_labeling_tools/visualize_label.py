#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ラベル付きCSVを読み込み、元画像上に分類結果の枠を描画する。

原則としてfinal_labelを使用する。
final_labelが空欄の場合は、指定に応じてpredicted_labelへフォールバックする。
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


LABEL_COLORS = {
    "normal": (0, 255, 0),
    "cluster_disconnection": (255, 215, 0),
    "hotspot": (255, 0, 0),
}

LABEL_NAMES = {
    "normal": "normal",
    "cluster_disconnection": "cluster",
    "hotspot": "hotspot",
}

VALID_LABELS = set(LABEL_COLORS)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "アノテーション済みCSVを読み込み、"
            "元画像上にラベル別の枠を描画します"
        )
    )

    parser.add_argument(
        "--csv",
        required=True,
        type=Path,
        help="アノテーション済みCSV",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="可視化画像の保存先",
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("."),
        help="CSV内の相対画像パスの基準フォルダ",
    )

    parser.add_argument(
        "--source-col",
        default="source_image",
        help="元画像のパスが格納されている列",
    )

    parser.add_argument(
        "--label-col",
        default="final_label",
        help="描画色の決定に使うラベル列",
    )

    parser.add_argument(
        "--fallback-label-col",
        default="predicted_label",
        help="label-colが空欄の場合に使用する列",
    )

    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="final_labelが空欄の行を描画しない",
    )

    parser.add_argument("--x1-col", default="x1")
    parser.add_argument("--y1-col", default="y1")
    parser.add_argument("--x2-col", default="x2")
    parser.add_argument("--y2-col", default="y2")

    parser.add_argument(
        "--line-width",
        type=int,
        default=4,
        help="枠線の太さ",
    )

    parser.add_argument(
        "--show-label",
        action="store_true",
        help="枠の上にラベル名を表示する",
    )

    parser.add_argument(
        "--show-confidence",
        action="store_true",
        help="ラベル名と一緒に予測信頼度を表示する",
    )

    parser.add_argument(
        "--only-reviewed",
        action="store_true",
        help="人手確認済みの行だけを描画する",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="既存の可視化画像を上書きする",
    )

    parser.add_argument(
        "--image-format",
        choices=["original", "png", "jpg"],
        default="original",
        help="出力形式。originalは元画像と同じ拡張子",
    )

    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG出力時の品質",
    )

    return parser.parse_args()


def resolve_path(value, root: Path) -> Path:
    """CSV内の画像パスを解決する。"""
    path = Path(str(value))

    if not path.is_absolute():
        path = root / path

    return path.resolve()


def safe_float(value):
    """値をfloatへ変換する。変換できない場合はNone。"""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if pd.isna(value):
        return None

    return value


def safe_text(value) -> str:
    """NaNを空文字列へ変換する。"""
    if pd.isna(value):
        return ""

    return str(value).strip()


def as_bool(value) -> bool:
    """CSVから読み込まれた真偽値をboolへ変換する。"""
    return safe_text(value).lower() in {
        "1",
        "true",
        "yes",
        "y",
    }


def select_label(
    row: pd.Series,
    label_col: str,
    fallback_label_col: str,
    use_fallback: bool,
):
    """描画に使用するラベルと、そのラベルの取得元を返す。"""
    label = safe_text(row.get(label_col, ""))

    if label in VALID_LABELS:
        return label, label_col

    if use_fallback:
        fallback = safe_text(row.get(fallback_label_col, ""))

        if fallback in VALID_LABELS:
            return fallback, fallback_label_col

    return None, None


def get_output_extension(
    source_path: Path,
    image_format: str,
) -> str:
    if image_format == "png":
        return ".png"

    if image_format == "jpg":
        return ".jpg"

    suffix = source_path.suffix.lower()

    if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        return suffix

    return ".png"


def make_output_path(
    source_path: Path,
    output_dir: Path,
    image_format: str,
) -> Path:
    """同名画像の衝突を避けた出力パスを作成する。"""
    extension = get_output_extension(source_path, image_format)

    path_hash = hashlib.sha1(
        str(source_path).encode("utf-8")
    ).hexdigest()[:10]

    filename = f"{source_path.stem}_{path_hash}{extension}"

    return output_dir / filename


def load_font(size: int):
    """利用可能ならWindowsのフォントを使用する。"""
    candidates = [
        Path("C:/Windows/Fonts/meiryo.ttc"),
        Path("C:/Windows/Fonts/YuGothM.ttc"),
        Path("C:/Windows/Fonts/msgothic.ttc"),
    ]

    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                pass

    return ImageFont.load_default()


def draw_text_box(
    draw: ImageDraw.ImageDraw,
    position,
    text: str,
    color,
    font,
):
    """読みやすい背景付きテキストを描画する。"""
    x, y = position

    bbox = draw.textbbox(
        (x, y),
        text,
        font=font,
        stroke_width=1,
    )

    padding = 3

    background = (
        bbox[0] - padding,
        bbox[1] - padding,
        bbox[2] + padding,
        bbox[3] + padding,
    )

    draw.rectangle(
        background,
        fill=(0, 0, 0),
    )

    draw.text(
        (x, y),
        text,
        fill=color,
        font=font,
        stroke_width=1,
        stroke_fill=(0, 0, 0),
    )


def validate_columns(df: pd.DataFrame, args):
    required = {
        args.source_col,
        args.x1_col,
        args.y1_col,
        args.x2_col,
        args.y2_col,
        args.label_col,
    }

    if not args.no_fallback:
        required.add(args.fallback_label_col)

    missing = required - set(df.columns)

    if missing:
        raise KeyError(
            "CSVに必要な列がありません: "
            f"{sorted(missing)}\n"
            f"CSV列一覧: {df.columns.tolist()}"
        )


def save_image(
    image: Image.Image,
    output_path: Path,
    jpeg_quality: int,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = output_path.suffix.lower()

    if suffix in {".jpg", ".jpeg"}:
        image.save(
            output_path,
            quality=jpeg_quality,
            subsampling=0,
        )
    else:
        image.save(output_path)


def visualize(args):
    if not args.csv.is_file():
        raise FileNotFoundError(
            f"CSVが見つかりません: {args.csv}"
        )

    if args.line_width < 1:
        raise ValueError("--line-width は1以上で指定してください")

    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError(
            "--jpeg-quality は1から100で指定してください"
        )

    df = pd.read_csv(
        args.csv,
        low_memory=False,
    )

    validate_columns(df, args)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_values = df[args.source_col].map(safe_text)
    valid_source = source_values.ne("")

    print("\n入力CSV確認:")
    print(f"  全行数: {len(df):,}")
    print(f"  source_imageあり: {int(valid_source.sum()):,}")
    print(f"  source_image空欄: {int((~valid_source).sum()):,}")

    final_labels = df[args.label_col].map(safe_text)
    print(f"  {args.label_col}の値:")
    print(final_labels.value_counts(dropna=False).head(20).to_string())

    if args.fallback_label_col in df.columns:
        predicted_labels = df[args.fallback_label_col].map(safe_text)
        print(f"\n  {args.fallback_label_col}の値:")
        print(predicted_labels.value_counts(dropna=False).head(20).to_string())

    if args.only_reviewed:
        if "manual_label" not in df.columns:
            raise KeyError(
                "--only-reviewedにはmanual_label列が必要です"
            )

        reviewed = (
            df["manual_label"]
            .map(safe_text)
            .isin(VALID_LABELS)
        )

        valid_source &= reviewed
        print(f"  人手確認済み: {int(reviewed.sum()):,}")

    target_df = df.loc[valid_source].copy()

    if target_df.empty:
        raise RuntimeError(
            f"描画対象がありません。"
            f"{args.source_col!r}列の値を確認してください"
        )

    grouped = target_df.groupby(
        args.source_col,
        sort=False,
        dropna=True,
    )

    resolved_labels = []

    for _, row in target_df.iterrows():
        label, source = select_label(
            row=row,
            label_col=args.label_col,
            fallback_label_col=args.fallback_label_col,
            use_fallback=not args.no_fallback,
        )
        resolved_labels.append(label or "")

    resolved_label_series = pd.Series(
        resolved_labels,
        index=target_df.index,
        dtype=object,
    )

    print("\n可視化に使用されるラベル:")
    print(
        resolved_label_series.value_counts(
            dropna=False
        ).to_string()
    )

    valid_label_count = resolved_label_series.isin(
        VALID_LABELS
    ).sum()

    print(f"有効ラベル数: {int(valid_label_count):,}")

    if valid_label_count == 0:
        raise RuntimeError(
            "normal、cluster_disconnection、hotspotの"
            "いずれのラベルも見つかりません。\n"
            f"{args.label_col!r}列と"
            f"{args.fallback_label_col!r}列を確認してください。"
        )

    coordinate_columns = [
        args.x1_col,
        args.y1_col,
        args.x2_col,
        args.y2_col,
    ]

    numeric_coordinates = target_df[
        coordinate_columns
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    valid_coordinates = numeric_coordinates.notna().all(axis=1)

    print("\n座標確認:")
    print(f"  有効座標: {int(valid_coordinates.sum()):,}")
    print(f"  無効座標: {int((~valid_coordinates).sum()):,}")

    if not valid_coordinates.any():
        print("\n座標データの先頭:")
        print(
            target_df[coordinate_columns]
            .head(10)
            .to_string(index=False)
        )

        raise RuntimeError(
            "有効な矩形座標がありません。"
            "x1、y1、x2、y2列を確認してください。"
        )

    print("\n元画像パス確認:")

    for value in (
        target_df[args.source_col]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .head(5)
    ):
        resolved = resolve_path(
            value,
            args.dataset_root,
        )

        print(f"  CSV値: {value}")
        print(f"  実パス: {resolved}")
        print(f"  存在: {resolved.is_file()}")

    total_images = grouped.ngroups
    saved_images = 0
    skipped_images = 0
    missing_images = 0
    drawn_panels = 0
    invalid_rows = 0
    label_counts = Counter()

    print(f"対象元画像数: {total_images:,}")
    print(f"出力先: {args.output_dir.resolve()}")

    for image_number, (image_value, group) in enumerate(
        grouped,
        start=1,
    ):
        source_path = resolve_path(
            image_value,
            args.dataset_root,
        )

        if not source_path.is_file():
            print(
                f"\nwarning: 元画像が見つかりません: "
                f"{source_path}"
            )
            missing_images += 1
            continue

        output_path = make_output_path(
            source_path,
            args.output_dir,
            args.image_format,
        )

        if output_path.exists() and not args.overwrite:
            skipped_images += 1
            continue

        try:
            with Image.open(source_path) as opened:
                image = opened.convert("RGB")
        except Exception as error:
            print(
                f"\nwarning: 画像を開けません: "
                f"{source_path}: {error}"
            )
            missing_images += 1
            continue

        draw = ImageDraw.Draw(image)

        line_width = 2

        font_size = max(
            12,
            round(min(image.size) / 80),
        )
        font = load_font(font_size)

        image_drawn_count = 0

        for _, row in group.iterrows():
            label, label_source = select_label(
                row=row,
                label_col=args.label_col,
                fallback_label_col=args.fallback_label_col,
                use_fallback=not args.no_fallback,
            )

            if label is None:
                invalid_rows += 1
                continue

            coordinates = [
                safe_float(row.get(args.x1_col)),
                safe_float(row.get(args.y1_col)),
                safe_float(row.get(args.x2_col)),
                safe_float(row.get(args.y2_col)),
            ]

            if any(value is None for value in coordinates):
                invalid_rows += 1
                continue

            x1, y1, x2, y2 = coordinates

            # 座標の大小が逆でも描画できるようにする
            left = min(x1, x2)
            top = min(y1, y2)
            right = max(x1, x2)
            bottom = max(y1, y2)

            # 元画像の範囲内へ収める
            left = max(0, min(left, image.width - 1))
            top = max(0, min(top, image.height - 1))
            right = max(0, min(right, image.width - 1))
            bottom = max(0, min(bottom, image.height - 1))

            if right <= left or bottom <= top:
                invalid_rows += 1
                continue

            color = LABEL_COLORS[label]

            draw.rectangle(
                (
                    round(left),
                    round(top),
                    round(right),
                    round(bottom),
                ),
                outline=color,
                width=line_width,
            )

            if args.show_label:
                text = LABEL_NAMES[label]

                if args.show_confidence:
                    confidence = safe_float(
                        row.get("predicted_confidence")
                    )

                    if confidence is not None:
                        text += f" {confidence:.3f}"

                # final_labelが空欄で予測値を使用した場合はPを付ける
                if label_source == args.fallback_label_col:
                    text += " [P]"

                text_y = max(
                    0,
                    round(top) - font_size - 8,
                )

                draw_text_box(
                    draw=draw,
                    position=(round(left), text_y),
                    text=text,
                    color=color,
                    font=font,
                )

            drawn_panels += 1
            image_drawn_count += 1
            label_counts[label] += 1

        # 有効な枠が1件もなかった元画像は保存しない
        if image_drawn_count == 0:
            continue

        save_image(
            image=image,
            output_path=output_path,
            jpeg_quality=args.jpeg_quality,
        )

        saved_images += 1

        print(
            f"\r可視化中: {image_number:,} / {total_images:,}"
            f"  保存: {saved_images:,}"
            f"  枠: {drawn_panels:,}",
            end="",
            flush=True,
        )

    print()
    print(f"保存画像数: {saved_images:,}")
    print(f"描画パネル数: {drawn_panels:,}")
    print(f"既存のためスキップ: {skipped_images:,}")
    print(f"元画像なし・読込失敗: {missing_images:,}")
    print(f"ラベルまたは座標不正: {invalid_rows:,}")

    print("\nラベル別の描画数:")
    for label in (
        "normal",
        "cluster_disconnection",
        "hotspot",
    ):
        print(f"  {label}: {label_counts,}")


def main():
    args = parse_args()
    visualize(args)


if __name__ == "__main__":
    main()
