#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1クラス（panel）学習済みモデル群と、既存の2クラス（正常・異常）モデルを
「1クラス（panel）統合評価」で公平に比較し、性能順の棒グラフを作成するスクリプト。

重要:
2クラスモデルの予測結果（class 0, class 1）をすべて class 0 (panel) に変換した上で、
Ultralytics標準の DetMetrics を用いて Precision / Recall / mAP50 / mAP50-95 を厳密に算出します。

実行例:
    python compare_all_models.py \
        --eval-yaml datasets/vertical/detect/v2_242526/data.yaml \
        --prev-csv runs/epoch_comparison/evaluation_results.csv \
        --two-class-models "Prev_2cls_v1=path/to/old_best.pt" "Prev_2cls_v2=path/to/old_best2.pt"
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="1クラスモデルと2クラス統合モデルを同一条件で評価し、性能順の棒グラフを作成します。"
    )
    parser.add_argument(
        "--eval-yaml",
        required=True,
        help="評価基準とする1クラス(panel)用 data.yaml のパス",
    )
    parser.add_argument(
        "--prev-csv",
        default="runs/epoch_comparison/evaluation_results.csv",
        help="既存スクリプトが出力した evaluation_results.csv のパス",
    )
    parser.add_argument(
        "--re-eval-1cls",
        action="store_true",
        help="指定すると、prev-csvの数値を使わず全1クラスモデルも --eval-yaml で再評価する（eval-yamlを変えた場合に推奨）",
    )
    parser.add_argument(
        "--two-class-models",
        nargs="+",
        required=True,
        metavar="LABEL=WEIGHT_PATH",
        help="2クラスモデルの指定。例: Prev_2cls=weights/old_best.pt",
    )
    parser.add_argument(
        "--output",
        default="runs/model_ranking_comparison",
        help="結果CSVと棒グラフの出力先ディレクトリ",
    )
    parser.add_argument("--device", default="0", help="0 / cpu / mps")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="mAP算出用の信頼度閾値（Ultralytics val標準の 0.001 を推奨）",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="NMSのIoU閾値（Ultralytics val標準の 0.7 を推奨）",
    )
    return parser.parse_args()


def parse_named_paths(items: List[str]) -> Dict[str, Path]:
    parsed: Dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"LABEL=PATH 形式で指定してください: {item}")
        label, path_str = item.split("=", 1)
        label, path_str = label.strip(), path_str.strip()
        p = Path(path_str).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"モデルファイルが見つかりません ({label}): {p}")
        parsed[label] = p
    return parsed


def resolve_val_images_and_labels(data_yaml_path: Path) -> List[Tuple[Path, Path]]:
    """data.yaml から val の画像パスと対応する YOLOラベル(.txt) のペア一覧を取得する。"""
    yaml_dir = data_yaml_path.parent.resolve()
    with data_yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root_path = Path(cfg["path"]) if "path" in cfg and cfg["path"] else yaml_dir
    if not root_path.is_absolute():
        root_path = (yaml_dir / root_path).resolve()

    val_entry = cfg.get("val")
    if not val_entry:
        raise ValueError(f"data.yaml に 'val' の記載がありません: {data_yaml_path}")

    val_entries = val_entry if isinstance(val_entry, list) else [val_entry]
    image_paths: List[Path] = []

    for entry in val_entries:
        p = Path(entry)
        if not p.is_absolute():
            p = (root_path / p).resolve()

        if p.is_dir():
            for ext in IMAGE_EXTS:
                image_paths.extend(p.rglob(f"*{ext}"))
        elif p.is_file() and p.suffix.lower() == ".txt":
            # 画像パスリスト形式のtxtに対応
            lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
            for line in lines:
                img_p = Path(line)
                if not img_p.is_absolute():
                    img_p = (p.parent / img_p).resolve()
                image_paths.append(img_p)
        elif p.is_file():
            image_paths.append(p)

    image_paths = sorted(set(image_paths))
    if not image_paths:
        raise FileNotFoundError(f"val画像が見つかりませんでした: {data_yaml_path}")

    pairs: List[Tuple[Path, Path]] = []
    for img_p in image_paths:
        # YOLO標準規約: .../images/... -> .../labels/...
        parts = list(img_p.parts)
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            parts[idx] = "labels"
            lbl_p = Path(*parts).with_suffix(".txt")
        else:
            lbl_p = img_p.with_suffix(".txt")
        pairs.append((img_p, lbl_p))

    return pairs


def load_gt_xyxy(label_path: Path, img_w: int, img_h: int) -> torch.Tensor:
    """YOLO正規化ラベルを読み込み、すべてクラス0のピクセル座標 [N, 5] (cls, x1, y1, x2, y2) に変換。"""
    if not label_path.exists():
        return torch.zeros((0, 5), dtype=torch.float32)

    lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return torch.zeros((0, 5), dtype=torch.float32)

    rows = []
    for ln in lines:
        vals = [float(x) for x in ln.split()]
        if len(vals) < 5:
            continue
        _, xc, yc, w, h = vals[:5]
        x1 = (xc - w / 2.0) * img_w
        y1 = (yc - h / 2.0) * img_h
        x2 = (xc + w / 2.0) * img_w
        y2 = (yc + h / 2.0) * img_h
        # GT側も強制的に class 0 (panel) として扱う
        rows.append([0.0, x1, y1, x2, y2])

    if not rows:
        return torch.zeros((0, 5), dtype=torch.float32)
    return torch.tensor(rows, dtype=torch.float32)


def match_predictions(
    pred_boxes: torch.Tensor,
    pred_classes: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_classes: torch.Tensor,
    iouv: torch.Tensor,
) -> torch.Tensor:
    """Ultralyticsの process_batch と同等の IoU 閾値マッチング (0.50〜0.95) を実行。"""
    correct = torch.zeros((pred_boxes.shape[0], iouv.shape[0]), dtype=torch.bool)
    if gt_boxes.shape[0] == 0 or pred_boxes.shape[0] == 0:
        return correct

    iou = box_iou(gt_boxes, pred_boxes)
    correct_class = gt_classes[:, None] == pred_classes

    for i, threshold in enumerate(iouv):
        matches = torch.where((iou >= threshold) & correct_class)
        if matches[0].shape[0]:
            matched_pairs = torch.cat(
                (torch.stack(matches, 1), iou[matches[0], matches[1]][:, None]), dim=1
            ).cpu().numpy()
            if matches[0].shape[0] > 1:
                matched_pairs = matched_pairs[matched_pairs[:, 2].argsort()[::-1]]
                matched_pairs = matched_pairs[np.unique(matched_pairs[:, 1], return_index=True)[1]]
                matched_pairs = matched_pairs[np.unique(matched_pairs[:, 0], return_index=True)[1]]
            correct[matched_pairs[:, 1].astype(int), i] = True

    return correct


def evaluate_as_single_panel_class(
    model_path: Path,
    val_pairs: List[Tuple[Path, Path]],
    imgsz: int,
    batch: int,
    device: str,
    conf: float,
    iou: float,
    save_dir: Path,
) -> Dict[str, float]:
    """
    2クラス（または多クラス）モデルの全予測を class=0 (panel) に変換し、
    Ultralytics標準の DetMetrics で Precision / Recall / mAP50 / mAP50-95 を算出する。
    """
    model = YOLO(str(model_path))
    iouv = torch.linspace(0.5, 0.95, 10)  # IoU 0.50:0.05:0.95

    # metrics = DetMetrics(names={0: "panel"})  ← この行を削除
    stats = []

    image_paths = [str(p[0]) for p in val_pairs]

    # stream=True でメモリを圧迫せずに推論
    results_gen = model.predict(
        source=image_paths,
        imgsz=imgsz,
        batch=batch,
        device=device,
        conf=conf,
        iou=iou,
        agnostic_nms=True,  # 正常・異常の重複枠を1つのpanelとしてNMS統合
        verbose=False,
        stream=True,
    )

    for (_, label_path), res in zip(val_pairs, results_gen):
        img_h, img_w = res.orig_shape
        gt = load_gt_xyxy(label_path, img_w, img_h)
        gt_cls = gt[:, 0] if len(gt) else torch.zeros((0,), dtype=torch.float32)
        gt_box = gt[:, 1:5] if len(gt) else torch.zeros((0, 4), dtype=torch.float32)

        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            if len(gt_cls):
                stats.append(
                    (
                        torch.zeros((0, len(iouv)), dtype=torch.bool),
                        torch.zeros((0,), dtype=torch.float32),
                        torch.zeros((0,), dtype=torch.float32),
                        gt_cls,
                    )
                )
            continue

        pred_box = boxes.xyxy.detach().cpu()
        pred_conf = boxes.conf.detach().cpu()
        # ★ ここが核心：正常(0)・異常(1)の予測クラスをすべて 0 (panel) に変換
        pred_cls = torch.zeros_like(boxes.cls.detach().cpu())

        tp = match_predictions(pred_box, pred_cls, gt_box, gt_cls, iouv)
        stats.append((tp, pred_conf, pred_cls, gt_cls))

    if not stats:
        return {"precision": math.nan, "recall": math.nan, "map50": math.nan, "map50_95": math.nan}

    concat_stats = [torch.cat(x, 0).cpu().numpy() for x in zip(*stats)]
    if len(concat_stats) and concat_stats[0].any():
        tp_arr, conf_arr, pred_cls_arr, target_cls_arr = concat_stats
        results = ap_per_class(tp_arr, conf_arr, pred_cls_arr, target_cls_arr, plot=False, names={0: "panel"})
        # Ultralytics のバージョンにより返り値のタプル長が異なるため位置で取得
        # results = (tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values)
        p = results[2]
        r = results[3]
        ap = results[5]  # shape: [num_classes, 10] (IoU 0.50:0.95)
        return {
            "precision": float(np.mean(p)),
            "recall": float(np.mean(r)),
            "map50": float(np.mean(ap[:, 0])),
            "map50_95": float(np.mean(ap)),
        }

    return {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}


def plot_ranked_bars(df: pd.DataFrame, out_dir: Path) -> None:
    """各指標（mAP50-95, mAP50, Precision, Recall）ごとに性能順（降順）の棒グラフを出力。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_specs = [
        ("map50_95", "mAP@0.5:0.95"),
        ("map50", "mAP@0.5"),
        ("precision", "Precision"),
        ("recall", "Recall"),
    ]

    # モデル種別ごとの色分け（2クラス統合モデルを強調表示）
    palette = {
        "2cls_merged": "#E64B35",  # 赤系：2クラス統合モデル
        "1cls": "#4DBBD5",         # 青系：1クラス学習モデル
    }

    for col, title_label in metric_specs:
        ranked = df.dropna(subset=[col]).sort_values(col, ascending=True).reset_index(drop=True)
        if ranked.empty:
            continue

        fig_height = max(6.0, len(ranked) * 0.42)
        fig, ax = plt.subplots(figsize=(12, fig_height))

        colors = [palette.get(t, "#7E6148") for t in ranked["model_type"]]
        bars = ax.barh(ranked["label"], ranked[col], color=colors, edgecolor="black", height=0.72)

        # 横軸を 0.6 〜 1.0 に固定
        x_left, x_right = 0.6, 1.0
        ax.set_xlim(x_left, x_right)

        for bar, val in zip(bars, ranked[col]):
            y_center = bar.get_y() + bar.get_height() / 2.0
            if val >= 0.965:
                # 右端(1.0)に近く外側に出すとはみ出るため、バーの内側右端に配置
                ax.text(
                    min(val, x_right) - 0.004,
                    y_center,
                    f"{val:.4f}",
                    va="center",
                    ha="right",
                    fontsize=9,
                    fontweight="bold",
                    color="white",
                )
            elif val < x_left:
                # 0.6未満のモデルがあった場合でも左端に数値を表示
                ax.text(
                    x_left + 0.004,
                    y_center,
                    f"{val:.4f}",
                    va="center",
                    ha="left",
                    fontsize=9,
                    fontweight="bold",
                    color="black",
                )
            else:
                # 通常はバーのすぐ右側に配置
                ax.text(
                    val + 0.004,
                    y_center,
                    f"{val:.4f}",
                    va="center",
                    ha="left",
                    fontsize=9,
                    fontweight="bold",
                    color="black",
                )

        # 凡例
        from matplotlib.patches import Patch
        legend_handles = [
            Patch(facecolor=palette["1cls"], edgecolor="black", label="1-Class Trained (panel)"),
            Patch(facecolor=palette["2cls_merged"], edgecolor="black", label="2-Class Merged -> panel"),
        ]
        ax.legend(handles=legend_handles, loc="lower right")

        ax.set_title(f"Model Ranking by {title_label} (Sorted High to Low)", fontsize=14, fontweight="bold")
        ax.set_xlabel(title_label, fontsize=11)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / f"ranking_{col}.png", dpi=200)
        plt.close(fig)


def main() -> int:
    args = parse_args()
    eval_yaml = Path(args.eval_yaml).expanduser().resolve()
    if not eval_yaml.exists():
        raise FileNotFoundError(f"評価用 data.yaml が見つかりません: {eval_yaml}")

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    two_class_models = parse_named_paths(args.two_class_models)
    val_pairs = resolve_val_images_and_labels(eval_yaml)
    print(f"[INFO] 評価対象画像数: {len(val_pairs)} 枚 ({eval_yaml})")

    records: List[Dict] = []

    # 1. 既存の1クラスモデル結果の読み込み（または再評価）
    prev_csv = Path(args.prev_csv).expanduser().resolve()
    if prev_csv.exists():
        df_prev = pd.read_csv(prev_csv)
        df_prev = df_prev[df_prev["status"] == "completed"].copy()
        for _, row in df_prev.iterrows():
            label = f"{row['dataset']}_e{int(row['epochs'])}"
            if args.re_eval_1cls and pd.notna(row.get("evaluated_model")) and Path(row["evaluated_model"]).exists():
                print(f"[EVAL 1-CLS] {label}")
                m = evaluate_as_single_panel_class(
                    model_path=Path(row["evaluated_model"]),
                    val_pairs=val_pairs,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=args.device,
                    conf=args.conf,
                    iou=args.iou,
                    save_dir=output_dir / "metrics_tmp" / label,
                )
            else:
                m = {
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "map50": float(row["map50"]),
                    "map50_95": float(row["map50_95"]),
                }

            records.append(
                {
                    "label": label,
                    "model_type": "1cls",
                    "dataset": row["dataset"],
                    "epochs": int(row["epochs"]),
                    "weight_path": row.get("evaluated_model", ""),
                    **m,
                }
            )
    else:
        print(f"[WARN] 既存CSVが見つからないためスキップします: {prev_csv}")

    # 2. 2クラスモデルのクラス統合評価
    for label, weight_path in two_class_models.items():
        print(f"[EVAL 2-CLS -> PANEL] {label} ({weight_path})")
        m = evaluate_as_single_panel_class(
            model_path=weight_path,
            val_pairs=val_pairs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            conf=args.conf,
            iou=args.iou,
            save_dir=output_dir / "metrics_tmp" / label,
        )
        records.append(
            {
                "label": label,
                "model_type": "2cls_merged",
                "dataset": "2cls_merged",
                "epochs": -1,
                "weight_path": str(weight_path),
                **m,
            }
        )

    result_df = pd.DataFrame(records)
    result_df = result_df.sort_values("map50_95", ascending=False).reset_index(drop=True)

    csv_out = output_dir / "unified_comparison_ranking.csv"
    result_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    plot_ranked_bars(result_df, output_dir / "graphs")

    print("\n" + "=" * 80)
    print("評価・ランキング作成完了 (mAP50-95 降順)")
    print(result_df[["label", "model_type", "precision", "recall", "map50", "map50_95"]].to_string(index=False))
    print(f"\nCSV出力先   : {csv_out}")
    print(f"グラフ出力先: {output_dir / 'graphs'}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())