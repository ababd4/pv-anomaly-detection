#!/usr/bin/env python3
"""CSV内の左右近傍パネル画像パスを修正するスクリプト。

変換内容:
  1. パス中のディレクトリ要素 v4 を v5 に変更
  2. 連続するディレクトリ要素 test/images を images に変更

対象列:
  left2_panel_image, left1_panel_image,
  right1_panel_image, right2_panel_image
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path

TARGET_COLUMNS = (
    "left2_panel_image",
    "left1_panel_image",
    "right1_panel_image",
    "right2_panel_image",
)


def fix_panel_path(value: str) -> str:
    """区切り文字を保ちながら、指定されたパス部分だけを置換する。"""
    if not value:
        return value

    # Windows形式のバックスラッシュにも対応する。
    value = re.sub(r"(?<=[/\\])v4(?=[/\\])", "v5", value)
    value = re.sub(r"(?<=[/\\])test[/\\]images(?=([/\\]|$))", "images", value)
    return value


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_paths_fixed{input_path.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="左右近傍パネル画像パスの v4→v5、test/images→images を一括置換します。"
    )
    parser.add_argument("input_csv", type=Path, help="入力CSVファイル")
    parser.add_argument(
        "-o", "--output", type=Path,
        help="出力CSVファイル。省略時は <入力名>_paths_fixed.csv"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="入力CSV自体を安全に上書きする"
    )
    args = parser.parse_args()

    input_path = args.input_csv
    if not input_path.is_file():
        parser.error(f"入力CSVが見つかりません: {input_path}")

    if args.overwrite and args.output:
        parser.error("--overwrite と --output は同時に指定できません")

    output_path = input_path if args.overwrite else (args.output or default_output_path(input_path))
    temp_path = output_path.with_name(output_path.name + ".tmp")

    changed_by_column = {column: 0 for column in TARGET_COLUMNS}
    row_count = 0

    try:
        with input_path.open("r", encoding="utf-8-sig", newline="") as src:
            reader = csv.DictReader(src)
            if reader.fieldnames is None:
                raise ValueError("CSVのヘッダーを読み取れませんでした")

            missing = [column for column in TARGET_COLUMNS if column not in reader.fieldnames]
            if missing:
                raise ValueError("必要な列がありません: " + ", ".join(missing))

            temp_path.parent.mkdir(parents=True, exist_ok=True)
            with temp_path.open("w", encoding="utf-8-sig", newline="") as dst:
                writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
                writer.writeheader()

                for row in reader:
                    row_count += 1
                    for column in TARGET_COLUMNS:
                        old_value = row.get(column, "")
                        new_value = fix_panel_path(old_value)
                        if new_value != old_value:
                            changed_by_column[column] += 1
                            row[column] = new_value
                    writer.writerow(row)

        # 完成した一時ファイルを最後に置換するため、上書き時も破損しにくい。
        os.replace(temp_path, output_path)

    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    print(f"処理行数: {row_count:,}")
    for column, count in changed_by_column.items():
        print(f"{column}: {count:,}件変更")
    print(f"変更合計: {sum(changed_by_column.values()):,}件")
    print(f"出力先: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        raise SystemExit(1)
