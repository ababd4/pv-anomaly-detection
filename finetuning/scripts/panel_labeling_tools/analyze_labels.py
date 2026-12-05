#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分類・アノテーション済みCSVのデータ数や信頼度を集計する。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


LABEL_ORDER = [
    "normal",
    "cluster_disconnection",
    "hotspot",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="分類済みCSVのクラス数や信頼度を集計します"
    )

    parser.add_argument(
        "--csv",
        required=True,
        type=Path,
        help="解析するCSV",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="集計結果を保存するCSV。省略時は保存しない",
    )

    return parser.parse_args()


def safe_text(series: pd.Series) -> pd.Series:
    return (
        series
        .where(series.notna(), "")
        .astype(str)
        .str.strip()
    )


def print_counts(
    df: pd.DataFrame,
    column: str,
    title: str,
):
    if column not in df.columns:
        print(f"\n{title}: {column!r}列がありません")
        return

    values = safe_text(df[column])

    counts = (
        values.replace("", "未設定")
        .value_counts(dropna=False)
    )

    percentages = (
        counts / len(df) * 100
        if len(df) > 0
        else counts.astype(float)
    )

    result = pd.DataFrame(
        {
            "件数": counts,
            "割合_percent": percentages.round(2),
        }
    )

    print(f"\n{title}:")
    print(result.to_string())


def build_class_summary(df: pd.DataFrame) -> pd.DataFrame:
    """最終ラベル別の件数と割合を作る。"""
    if "final_label" not in df.columns:
        raise KeyError("final_label列がありません")

    labels = safe_text(df["final_label"])

    rows = []

    for label in LABEL_ORDER:
        count = int(labels.eq(label).sum())

        percentage = (
            count / len(df) * 100
            if len(df) > 0
            else 0.0
        )

        row = {
            "label": label,
            "count": count,
            "percentage": round(percentage, 2),
        }

        if "predicted_confidence" in df.columns:
            confidence = pd.to_numeric(
                df.loc[
                    labels.eq(label),
                    "predicted_confidence",
                ],
                errors="coerce",
            )

            row["confidence_mean"] = confidence.mean()
            row["confidence_min"] = confidence.min()
            row["confidence_max"] = confidence.max()
            row["confidence_median"] = confidence.median()

        rows.append(row)

    unset_count = int(labels.eq("").sum())

    unset_percentage = (
        unset_count / len(df) * 100
        if len(df) > 0
        else 0.0
    )

    rows.append(
        {
            "label": "未設定",
            "count": unset_count,
            "percentage": round(unset_percentage, 2),
        }
    )

    return pd.DataFrame(rows)


def show_manual_changes(df: pd.DataFrame):
    required = {
        "predicted_label",
        "final_label",
        "manual_label",
    }

    if not required.issubset(df.columns):
        print(
            "\n手動修正分析には次の列が必要です:",
            sorted(required),
        )
        return

    predicted = safe_text(df["predicted_label"])
    final = safe_text(df["final_label"])
    manual = safe_text(df["manual_label"])

    manually_reviewed = manual.isin(LABEL_ORDER)
    changed = (
        manually_reviewed
        & predicted.isin(LABEL_ORDER)
        & final.isin(LABEL_ORDER)
        & predicted.ne(final)
    )

    unchanged = (
        manually_reviewed
        & predicted.isin(LABEL_ORDER)
        & final.eq(predicted)
    )

    print("\n人手確認結果:")
    print(f"  人手確認済み: {int(manually_reviewed.sum()):,}")
    print(f"  予測から変更: {int(changed.sum()):,}")
    print(f"  予測と同じ:   {int(unchanged.sum()):,}")

    if manually_reviewed.any():
        correction_rate = (
            changed.sum()
            / manually_reviewed.sum()
            * 100
        )

        print(f"  修正率:       {correction_rate:.2f}%")

    if changed.any():
        print("\n手動修正の内訳:")

        correction_table = pd.crosstab(
            predicted[changed],
            final[changed],
            rownames=["モデル予測"],
            colnames=["手動修正後"],
            margins=True,
        )

        print(correction_table.to_string())


def show_review_status(df: pd.DataFrame):
    if "needs_review" not in df.columns:
        return

    needs_review = (
        df["needs_review"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "true", "yes", "y"})
    )

    print("\n要確認データ:")
    print(f"  要確認:     {int(needs_review.sum()):,}")
    print(f"  確認不要:   {int((~needs_review).sum()):,}")

    if "manual_label" in df.columns:
        manual = safe_text(df["manual_label"])
        reviewed = manual.isin(LABEL_ORDER)

        remaining = needs_review & ~reviewed

        print(
            f"  要確認のうち確認済み: "
            f"{int((needs_review & reviewed).sum()):,}"
        )
        print(
            f"  要確認のうち未確認:   "
            f"{int(remaining.sum()):,}"
        )


def show_confidence_summary(df: pd.DataFrame):
    required = {
        "predicted_label",
        "predicted_confidence",
    }

    if not required.issubset(df.columns):
        return

    temporary = pd.DataFrame(
        {
            "label": safe_text(
                df["predicted_label"]
            ),
            "confidence": pd.to_numeric(
                df["predicted_confidence"],
                errors="coerce",
            ),
        }
    )

    temporary = temporary[
        temporary["label"].isin(LABEL_ORDER)
    ]

    summary = (
        temporary
        .groupby("label")["confidence"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            min="min",
            max="max",
            std="std",
        )
        .reindex(LABEL_ORDER)
    )

    print("\nモデル予測信頼度:")
    print(summary.round(4).to_string())


def main():
    args = parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(
            f"CSVが見つかりません: {args.csv}"
        )

    df = pd.read_csv(
        args.csv,
        low_memory=False,
    )

    print("=" * 60)
    print("分類データ解析")
    print("=" * 60)

    print(f"CSV: {args.csv}")
    print(f"総データ数: {len(df):,}")
    print(f"列数: {len(df.columns):,}")

    print_counts(
        df,
        "final_label",
        "最終ラベル別データ数",
    )

    print_counts(
        df,
        "predicted_label",
        "モデル予測別データ数",
    )

    print_counts(
        df,
        "manual_label",
        "手動ラベル別データ数",
    )

    print_counts(
        df,
        "label_source",
        "ラベル決定元",
    )

    show_review_status(df)
    show_manual_changes(df)
    show_confidence_summary(df)

    summary = build_class_summary(df)

    print("\n最終クラス集計:")
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    if args.output is not None:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary.to_csv(
            args.output,
            index=False,
            encoding="utf-8-sig",
        )

        print(f"\n集計結果を保存しました: {args.output}")


if __name__ == "__main__":
    main()