from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


NEIGHBOR_SLOTS = ("left2", "left1", "right1", "right2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "1枚の画像からパネルを物体検知し、同じ行の左右2枚ずつとの"
            "コサイン類似度を計算して、結果を画像へ描画します。"
        )
    )
    parser.add_argument("--image", type=Path, required=True, help="入力画像")
    parser.add_argument(
        "--detect-model", type=Path, required=True,
        help="学習済みYOLO物体検知モデル(.pt)"
    )
    parser.add_argument(
        "--classify-model", type=Path, required=True,
        help="学習済みYOLO画像分類モデル(.pt)"
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="出力画像。未指定時は入力画像と同じ場所へ*_similarity.jpgを保存"
    )
    parser.add_argument(
        "--csv-output", type=Path, default=None,
        help="パネルごとの計算結果CSV。未指定時は出力画像と同じ場所へ保存"
    )
    parser.add_argument("--device", type=str, default=None, help="cuda:0, cpuなど")
    parser.add_argument("--conf", type=float, default=0.25, help="検出信頼度")
    parser.add_argument("--iou", type=float, default=0.7, help="NMSのIoUしきい値")
    parser.add_argument("--imgsz", type=int, default=640, help="物体検知時の画像サイズ")
    parser.add_argument(
        "--classify-imgsz", type=int, default=224,
        help="分類モデルへ入力する切り出し画像サイズ"
    )
    parser.add_argument(
        "--row-y-tolerance-ratio", type=float, default=0.75,
        help="同じ行とみなすY許容幅 = 高さ中央値 × この値"
    )
    parser.add_argument(
        "--display-value", choices=("max", "mean", "min"), default="max",
        help="枠の色とラベルに使用する類似度"
    )
    parser.add_argument(
        "--display-mode",
        choices=("point", "frame"),
        default="point",
        help=(
            "類似度の表示形式。point: パネル中心の色付き点、"
            "frame: パネル外周の色付き枠。デフォルト: point"
        ),
    )
    parser.add_argument(
        "--point-radius", type=int, default=10,
        help="point表示時の点の半径。デフォルト: 10"
    )
    parser.add_argument(
        "--line-thickness", type=int, default=2,
        help="frame表示時の枠線の太さ。デフォルト: 2"
    )
    return parser.parse_args()


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: Path, image: np.ndarray, quality: int = 95) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower() or ".jpg"
        params = [cv2.IMWRITE_JPEG_QUALITY, quality] if suffix in (".jpg", ".jpeg") else []
        ok, encoded = cv2.imencode(suffix, image, params)
        if not ok:
            return False
        encoded.tofile(str(path))
        return True
    except Exception:
        return False


def assign_rows(panels: list[dict], tolerance_ratio: float) -> None:
    """中心Yが近い検出パネルを同じ行にまとめる。"""
    if not panels:
        return

    heights = np.asarray([p["height"] for p in panels if p["height"] > 0], dtype=float)
    representative_height = float(np.median(heights)) if heights.size else 1.0
    tolerance = max(1.0, representative_height * tolerance_ratio)

    rows: list[list[int]] = []
    for index in sorted(range(len(panels)), key=lambda i: panels[i]["center_y"]):
        center_y = panels[index]["center_y"]
        if not rows:
            rows.append([index])
            continue

        row_centers = np.asarray([
            np.median([panels[i]["center_y"] for i in members])
            for members in rows
        ])
        distances = np.abs(row_centers - center_y)
        nearest = int(np.argmin(distances))
        if float(distances[nearest]) <= tolerance:
            rows[nearest].append(index)
        else:
            rows.append([index])

    rows.sort(key=lambda members: np.median([panels[i]["center_y"] for i in members]))
    for row_id, members in enumerate(rows):
        members.sort(key=lambda i: panels[i]["center_x"])
        for order, panel_index in enumerate(members):
            panels[panel_index]["row_id"] = row_id
            panels[panel_index]["row_order"] = order


def add_neighbors(panels: list[dict]) -> None:
    rows: dict[int, list[int]] = {}
    for index, panel in enumerate(panels):
        rows.setdefault(panel["row_id"], []).append(index)

    for members in rows.values():
        members.sort(key=lambda i: panels[i]["center_x"])
        for position, panel_index in enumerate(members):
            neighbor_positions = {
                "left2": position - 2,
                "left1": position - 1,
                "right1": position + 1,
                "right2": position + 2,
            }
            panels[panel_index]["neighbors"] = {
                slot: members[pos] if 0 <= pos < len(members) else None
                for slot, pos in neighbor_positions.items()
            }


def extract_embeddings(
    model: YOLO,
    crops: list[np.ndarray],
    imgsz: int,
    device: str | None,
) -> np.ndarray:
    options = {"source": crops, "imgsz": imgsz, "verbose": False}
    if device is not None:
        options["device"] = device

    embeddings = list(model.embed(**options))
    if len(embeddings) != len(crops):
        raise RuntimeError(
            f"分類モデルの特徴数({len(embeddings)})と切り出し数({len(crops)})が一致しません"
        )

    features = []
    for embedding in embeddings:
        if isinstance(embedding, torch.Tensor):
            feature = embedding.detach().float().cpu().numpy().reshape(-1)
        else:
            feature = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feature))
        if norm <= 1e-12:
            raise RuntimeError("L2ノルムが0の特徴量が出力されました")
        features.append((feature / norm).astype(np.float32))

    dimensions = {len(feature) for feature in features}
    if len(dimensions) != 1:
        raise RuntimeError(f"特徴次元が統一されていません: {sorted(dimensions)}")
    return np.stack(features)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def similarity_color(value: float) -> tuple[int, int, int]:
    """0.8～1.0を青→水色→緑→黄→赤へ変換するBGR色。"""
    normalized = float(np.clip((value - 0.8) / 0.2, 0.0, 1.0))
    # OpenCVのHSVでは、H=120付近が青、H=0が赤。
    hue = int(round(120 * (1.0 - normalized)))
    pixel = np.uint8([[[hue, 255, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])


def draw_text_with_outline(
    image: np.ndarray, text: str, origin: tuple[int, int],
    scale: float, color: tuple[int, int, int], thickness: int = 1,
) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_legend(
    image: np.ndarray,
    original_width: int,
) -> None:
    """元画像の右側へ、0.8～1.0の縦向き尺度と目盛りを描く。"""
    height, width = image.shape[:2]
    legend_area_width = width - original_width

    bar_width = 28
    bar_height = max(120, min(360, height - 100))
    x1 = original_width + max(22, legend_area_width // 4)
    x2 = x1 + bar_width
    y1 = max(58, (height - bar_height) // 2)
    y2 = y1 + bar_height

    # 尺度のラベル
    cv2.putText(
        image,
        "Cosine",
        (original_width + 16, max(24, y1 - 30)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "similarity",
        (original_width + 16, max(44, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    # 上が1.0、下が0.8のカラーバー
    for offset in range(bar_height):
        value = 1.0 - 0.2 * offset / max(bar_height - 1, 1)
        cv2.line(
            image,
            (x1, y1 + offset),
            (x2, y1 + offset),
            similarity_color(value),
            1,
        )

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    # 1.00～0.80を0.05間隔で表示
    for value in (1.00, 0.95, 0.90, 0.85, 0.80):
        ratio = (1.0 - value) / 0.2
        tick_y = int(round(y1 + ratio * bar_height))
        cv2.line(
            image,
            (x2 + 1, tick_y),
            (x2 + 8, tick_y),
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f"{value:.2f}",
            (x2 + 13, tick_y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )


def main() -> None:
    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(f"入力画像が見つかりません: {args.image}")
    if not args.detect_model.exists():
        raise FileNotFoundError(f"物体検知モデルが見つかりません: {args.detect_model}")
    if not args.classify_model.exists():
        raise FileNotFoundError(f"画像分類モデルが見つかりません: {args.classify_model}")
    if args.row_y_tolerance_ratio <= 0:
        raise ValueError("--row-y-tolerance-ratioは0より大きくしてください")
    if args.point_radius <= 0:
        raise ValueError("--point-radiusは1以上にしてください")
    if args.line_thickness <= 0:
        raise ValueError("--line-thicknessは1以上にしてください")

    image_path = args.image.resolve()
    output_path = (
        args.output.resolve() if args.output is not None
        else image_path.with_name(f"{image_path.stem}_similarity.jpg")
    )
    csv_path = (
        args.csv_output.resolve() if args.csv_output is not None
        else output_path.with_suffix(".csv")
    )

    image = imread_unicode(image_path)
    if image is None:
        raise RuntimeError(f"画像を読み込めません: {image_path}")
    image_height, image_width = image.shape[:2]

    detector = YOLO(str(args.detect_model))
    if detector.task != "detect":
        raise ValueError(f"物体検知モデルではありません: task={detector.task}")

    detect_options = {
        "source": image,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "verbose": False,
    }
    if args.device is not None:
        detect_options["device"] = args.device

    detection_result = detector.predict(**detect_options)[0]
    if detection_result.boxes is None or len(detection_result.boxes) == 0:
        raise RuntimeError("パネルが1枚も検出されませんでした")

    boxes = detection_result.boxes.xyxy.detach().cpu().numpy()
    confidences = detection_result.boxes.conf.detach().cpu().numpy()
    classes = detection_result.boxes.cls.detach().cpu().numpy().astype(int)

    panels: list[dict] = []
    crops: list[np.ndarray] = []
    for detection_index, (box, confidence, class_id) in enumerate(
        zip(boxes, confidences, classes)
    ):
        x1, y1, x2, y2 = box
        ix1 = max(0, min(int(np.floor(x1)), image_width - 1))
        iy1 = max(0, min(int(np.floor(y1)), image_height - 1))
        ix2 = max(ix1 + 1, min(int(np.ceil(x2)), image_width))
        iy2 = max(iy1 + 1, min(int(np.ceil(y2)), image_height))
        crop = image[iy1:iy2, ix1:ix2].copy()
        if crop.size == 0:
            continue

        panel_id = f"P{len(panels):04d}"
        panels.append({
            "panel_id": panel_id,
            "detection_index": detection_index,
            "class_id": int(class_id),
            "class_name": detector.names.get(int(class_id), str(class_id)),
            "confidence": float(confidence),
            "x1": ix1, "y1": iy1, "x2": ix2, "y2": iy2,
            "center_x": (ix1 + ix2) / 2.0,
            "center_y": (iy1 + iy2) / 2.0,
            "width": ix2 - ix1,
            "height": iy2 - iy1,
        })
        crops.append(crop)

    if not panels:
        raise RuntimeError("有効な切り出し画像を作成できませんでした")

    assign_rows(panels, args.row_y_tolerance_ratio)
    add_neighbors(panels)

    classifier = YOLO(str(args.classify_model))
    if classifier.task != "classify":
        raise ValueError(f"画像分類モデルではありません: task={classifier.task}")
    features = extract_embeddings(classifier, crops, args.classify_imgsz, args.device)

    for panel_index, panel in enumerate(panels):
        slot_similarities: dict[str, float | None] = {}
        for slot in NEIGHBOR_SLOTS:
            neighbor_index = panel["neighbors"][slot]
            slot_similarities[slot] = (
                None if neighbor_index is None
                else cosine(features[panel_index], features[neighbor_index])
            )
        panel["similarities"] = slot_similarities
        valid = [value for value in slot_similarities.values() if value is not None]
        panel["valid_neighbor_count"] = len(valid)
        panel["max_similarity"] = max(valid) if valid else None
        panel["mean_similarity"] = float(np.mean(valid)) if valid else None
        panel["min_similarity"] = min(valid) if valid else None
        if valid:
            panel["max_similarity_slot"] = max(
                (slot for slot, value in slot_similarities.items() if value is not None),
                key=lambda slot: slot_similarities[slot],
            )
            panel["max_similarity_panel_id"] = panels[
                panel["neighbors"][panel["max_similarity_slot"]]
            ]["panel_id"]
        else:
            panel["max_similarity_slot"] = None
            panel["max_similarity_panel_id"] = None

    visualization = image.copy()
    metric_key = f"{args.display_value}_similarity"
    for panel in panels:
        value = panel[metric_key]
        color = (128, 128, 128) if value is None else similarity_color(value)
        center = (
            int(round(panel["center_x"])),
            int(round(panel["center_y"])),
        )

        if args.display_mode == "point":
            # パネル中心に、類似度に応じた色で塗りつぶした点を描く。
            cv2.circle(
                visualization,
                center,
                args.point_radius,
                color,
                -1,
                cv2.LINE_AA,
            )
            # 背景上でも点の輪郭が見えるように白い外周を付ける。
            cv2.circle(
                visualization,
                center,
                args.point_radius,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            # フレーム版はパネル内部を塗りつぶさず、外周だけを描く。
            cv2.rectangle(
                visualization,
                (panel["x1"], panel["y1"]),
                (panel["x2"], panel["y2"]),
                color,
                args.line_thickness,
                cv2.LINE_AA,
            )

    # 元画像を変形せず、右側へ白い余白を追加して尺度を描画する。
    original_width = visualization.shape[1]
    legend_margin_width = 160
    visualization = cv2.copyMakeBorder(
        visualization,
        0,
        0,
        0,
        legend_margin_width,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    draw_legend(
        visualization,
        original_width=original_width,
    )

    if not imwrite_unicode(output_path, visualization):
        raise RuntimeError(f"結果画像を保存できません: {output_path}")

    import csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "panel_id", "class_id", "class_name", "confidence",
        "x1", "y1", "x2", "y2", "center_x", "center_y", "width", "height",
        "row_id", "row_order",
        "left2_panel_id", "left1_panel_id", "right1_panel_id", "right2_panel_id",
        "left2_similarity", "left1_similarity", "right1_similarity", "right2_similarity",
        "valid_neighbor_count", "max_similarity", "mean_similarity", "min_similarity",
        "max_similarity_slot", "max_similarity_panel_id",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for panel in panels:
            row = {key: panel.get(key) for key in fieldnames}
            for slot in NEIGHBOR_SLOTS:
                neighbor_index = panel["neighbors"][slot]
                row[f"{slot}_panel_id"] = (
                    None if neighbor_index is None else panels[neighbor_index]["panel_id"]
                )
                row[f"{slot}_similarity"] = panel["similarities"][slot]
            writer.writerow(row)

    print(f"入力画像: {image_path}")
    print(f"検出パネル数: {len(panels)}")
    print(f"行数: {len({panel['row_id'] for panel in panels})}")
    print(f"特徴次元: {features.shape[1]}")
    print(f"結果画像: {output_path}")
    print(f"結果CSV: {csv_path}")


if __name__ == "__main__":
    main()
