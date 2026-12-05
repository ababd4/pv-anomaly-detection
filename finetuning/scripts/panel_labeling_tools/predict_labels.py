#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""既存のUltralytics YOLO ClassificationモデルでCSVへ仮ラベルを書き込む。

横長のパネル画像を中央クロップで欠落させないため、既定では画像全体を
imgsz x imgszへ引き伸ばしてから推論する。
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
from typing import Dict


import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

CANONICAL = {"normal", "cluster_disconnection", "hotspot"}
ALIASES = {
    "normal": {"normal", "正常", "ok", "healthy"},
    "cluster_disconnection": {
        "cluster_disconnection", "cluster-disconnection", "cluster",
        "クラスター断線", "クラスタ断線", "断線",
    },
    "hotspot": {"hotspot", "hot_spot", "hot-spot", "ホットスポット"},
}
TEXT_COLUMNS = [
    "model_class_name",
    "predicted_label",
    "review_reason",
    "manual_label",
    "label_source",
    "final_label",
]

def parse_args():
    p = argparse.ArgumentParser(
        description="YOLO分類モデルでCSVへ仮ラベルと要確認フラグを書き込みます"
    )
    p.add_argument("--csv", required=True, type=Path, help="入力CSV")
    p.add_argument("--model", required=True, type=Path, help="学習済み *-cls.pt")
    p.add_argument("--output", required=True, type=Path, help="出力CSV")
    p.add_argument(
        "--dataset-root", type=Path, default=Path("."),
        help="CSV内の相対画像パスの基準。既定値は現在の作業フォルダ",
    )
    p.add_argument("--image-col", default="panel_image")
    p.add_argument(
        "--threshold", type=float, default=0.80,
        help="予測信頼度がこの値未満なら要確認",
    )
    p.add_argument(
        "--class-map", default="",
        help='例: "0=normal,1=cluster_disconnection,2=hotspot"',
    )
    p.add_argument(
        "--batch", type=int, default=8,
        help="1回にGPUへ渡す画像数。8GB GPUでは8から開始を推奨",
    )
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--device", default=None, help='例: "0" または "cpu"')
    p.add_argument(
        "--resize-mode", choices=["stretch", "ultralytics"], default="stretch",
        help=(
            "stretch: 画像全体をimgsz x imgszへ引き伸ばす。"
            "ultralytics: 標準の縦横比維持+中央クロップ"
        ),
    )
    p.add_argument(
        "--interpolation", choices=["nearest", "bilinear", "bicubic", "lanczos"],
        default="bilinear",
    )
    p.add_argument(
        "--overwrite-manual", action="store_true",
        help="既存の人手ラベルも初期化する。通常は指定しない",
    )

    return p.parse_args()


def parse_class_map(text: str) -> Dict[int, str]:
    out: Dict[int, str] = {}
    if not text.strip():
        return out

    for item in text.split(","):
        if "=" not in item:
            raise ValueError(f"class-mapの形式が不正です: {item!r}")
        key, value = item.split("=", 1)
        value = value.strip()
        if value not in CANONICAL:
            raise ValueError(
                f"不正なラベル {value!r}; {sorted(CANONICAL)} から選択してください"
            )
        out[int(key.strip())] = value
    return out


def normalize_name(name: str):
    value = str(name).strip().lower().replace(" ", "_")
    for canonical, aliases in ALIASES.items():
        if value in {alias.lower() for alias in aliases}:
            return canonical
    return None


def resolve_mapping(names, explicit: Dict[int, str]) -> Dict[int, str]:
    names = dict(names)
    mapping: Dict[int, str] = {}

    for raw_idx, raw_name in names.items():
        idx = int(raw_idx)
        mapping[idx] = explicit.get(idx) or normalize_name(raw_name)

    unresolved = {
        int(idx): raw_name
        for idx, raw_name in names.items()
        if mapping[int(idx)] is None
    }
    if unresolved:
        raise ValueError(
            "モデルのクラス名を3分類へ対応付けできません: "
            + repr(unresolved)
            + "\n"
            + ' --class-map "0=normal,1=cluster_disconnection,2=hotspot" '
              "のように指定してください。"
        )

    if set(mapping.values()) != CANONICAL or len(mapping) != 3:
        raise ValueError(
            "対応表は3クラスをちょうど1回ずつ含めてください。"
            f"現在: {mapping}"
        )
    return mapping


def resolve_path(value, root: Path) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def get_resample(name: str):
    return {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
    }[name]


def load_stretched_image(path: Path, size: int, interpolation: str) -> Image.Image:
    """画像全体を、縦横比を維持せずsize x sizeへ引き伸ばす。"""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        resized = rgb.resize(
            (size, size),
            resample=get_resample(interpolation),
        )
        # withを抜けた後も利用できる独立した画像を返す
        return resized.copy()


def atomic_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    df.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def ensure_text_column(df: pd.DataFrame, column: str, default=""):
    """空欄だけの列がfloat64になる問題を避け、object型へ統一する。"""
    if column not in df.columns:
        df[column] = pd.Series(
            [default] * len(df), index=df.index, dtype=object
        )
        return

    values = df[column].where(df[column].notna(), default).astype(str)
    df[column] = pd.Series(values.tolist(), index=df.index, dtype=object)


def main():
    args = parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold は0から1で指定してください")
    if args.batch < 1:
        raise ValueError("--batch は1以上で指定してください")
    if args.imgsz < 1:
        raise ValueError("--imgsz は1以上で指定してください")
    if not args.csv.is_file():
        raise FileNotFoundError(f"CSVが見つかりません: {args.csv}")
    if not args.model.is_file():
        raise FileNotFoundError(f"モデルが見つかりません: {args.model}")

    df = pd.read_csv(args.csv, low_memory=False)
    if args.image_col not in df.columns:
        raise KeyError(f"画像列 {args.image_col!r} がありません")

    paths = [
        resolve_path(value, args.dataset_root)
        for value in df[args.image_col]
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"画像が {len(missing)} 件見つかりません。"
            f"--dataset-root を確認してください。例: {missing[:3]}"
        )

    model = YOLO(str(args.model))
    mapping = resolve_mapping(model.names, parse_class_map(args.class_map))

    print("モデルのクラス対応:", mapping)
    print("リサイズ方式:", args.resize_mode)
    if args.resize_mode == "stretch":
        print(
            f"各パネル画像の全体を {args.imgsz}x{args.imgsz} へ"
            "縦横比を維持せず引き伸ばします。"
        )

    class_ids = []
    raw_names = []
    labels = []
    confidences = []
    probability_rows = []
    total = len(paths)

    for start in range(0, total, args.batch):
        end = min(start + args.batch, total)
        batch_paths = paths[start:end]

        if args.resize_mode == "stretch":
            # すでに正方形にしてからYOLOへ渡すため、YOLO側の中央クロップで
            # 横長画像の左右が失われない。
            sources = [
                load_stretched_image(path, args.imgsz, args.interpolation)
                for path in batch_paths
            ]
        else:
            sources = [str(path) for path in batch_paths]

        results = model.predict(
            source=sources,
            imgsz=args.imgsz,
            device=args.device,
            stream=True,
            verbose=False,
        )

        batch_result_count = 0
        for result in results:
            if result.probs is None:
                raise RuntimeError(
                    "分類結果probsがありません。"
                    "Classificationモデル（*-cls.pt）を指定してください"
                )

            idx = int(result.probs.top1)
            confidence = float(result.probs.top1conf.cpu().item())
            probabilities = (
                result.probs.data.cpu().numpy().astype(np.float64, copy=True)
            )

            if probabilities.size != len(mapping):
                raise RuntimeError(
                    "モデル出力クラス数とclass-mapが一致しません。"
                    f"model={probabilities.size}, map={len(mapping)}"
                )

            class_ids.append(idx)
            raw_names.append(str(result.names[idx]))
            labels.append(mapping[idx])
            confidences.append(confidence)
            probability_rows.append(probabilities)
            batch_result_count += 1

        if batch_result_count != len(batch_paths):
            raise RuntimeError(
                "バッチ内の推論件数が一致しません。"
                f"input={len(batch_paths)}, result={batch_result_count}"
            )

        del results
        del sources
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(
            f"\r推論中: {end:,} / {total:,} ({end / total * 100:.1f}%)",
            end="",
            flush=True,
        )

    print()

    if len(labels) != len(df):
        raise RuntimeError(
            f"推論件数不一致: results={len(labels)}, csv={len(df)}"
        )

    df["model_class_id"] = class_ids
    df["model_class_name"] = raw_names
    df["predicted_label"] = labels
    df["predicted_confidence"] = confidences

    for canonical in sorted(CANONICAL):
        model_idx = next(
            idx for idx, label in mapping.items() if label == canonical
        )
        df[f"prob_{canonical}"] = [
            row[model_idx] for row in probability_rows
        ]

    low_confidence = df["predicted_confidence"] < args.threshold
    cluster_prediction = df["predicted_label"].eq(
        "cluster_disconnection"
    )
    df["needs_review"] = low_confidence | cluster_prediction
    df["review_reason"] = np.select(
        [
            low_confidence & cluster_prediction,
            cluster_prediction,
            low_confidence,
        ],
        [
            "cluster_and_low_confidence",
            "cluster_prediction",
            "low_confidence",
        ],
        default="",
    )

    # 推論方法を記録し、後から前処理を確認できるようにする
    df["inference_resize_mode"] = args.resize_mode
    df["inference_image_size"] = args.imgsz

    if "manual_label" not in df.columns or args.overwrite_manual:
        df["manual_label"] = pd.Series(
            [""] * len(df), index=df.index, dtype=object
        )
    else:
        ensure_text_column(df, "manual_label")

    if "label_source" not in df.columns or args.overwrite_manual:
        df["label_source"] = np.where(
            df["needs_review"],
            "unreviewed",
            "model_high_confidence",
        ).astype(object)
    else:
        ensure_text_column(df, "label_source")

    if "final_label" not in df.columns or args.overwrite_manual:
        df["final_label"] = np.where(
            df["needs_review"],
            "",
            df["predicted_label"],
        ).astype(object)
    else:
        ensure_text_column(df, "final_label")

    # CSV再読込後に文字列列がfloat64と推定されにくいよう、保存前もobject化する
    for column in TEXT_COLUMNS:
        if column in df.columns:
            ensure_text_column(df, column)

    atomic_csv(df, args.output)

    print(f"保存: {args.output}")
    print("\n予測件数:")
    print(df["predicted_label"].value_counts().to_string())
    print(f"\n要確認: {int(df['needs_review'].sum())} / {len(df)}")


if __name__ == "__main__":
    main()
