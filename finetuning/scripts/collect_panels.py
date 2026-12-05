from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np

import cv2
from ultralytics import YOLO


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


CSV_COLUMNS = [
    "panel_id",
    "source_image",
    "panel_image",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
    "width",
    "height",
    "x_norm",
    "y_norm",
    "width_norm",
    "height_norm",
    "image_width",
    "image_height",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "YOLOでパネルを検出し、パネル単体画像と座標情報を保存します。"
        )
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=False,
        help="学習済みYOLOモデルのパス。例: runs/detect/train/weights/best.pt",
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=False,
        help="入力画像、または入力画像フォルダ",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./panel_dataset"),
        help="出力先フォルダ。デフォルト: ./panel_dataset",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="YOLOの信頼度しきい値。デフォルト: 0.25",
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="NMSのIoUしきい値。デフォルト: 0.7",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO推論時の画像サイズ。デフォルト: 640",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="推論デバイス。例: 0, cpu。未指定時はUltralyticsに任せます",
    )

    parser.add_argument(
        "--panel-class-id",
        type=int,
        default=None,
        help=(
            "保存対象のクラスID。"
            "未指定の場合は検出されたすべてのクラスを保存します"
        ),
    )

    parser.add_argument(
        "--padding",
        type=float,
        default=0.0,
        help=(
            "検出枠に追加する余白の割合。"
            "0.05なら幅と高さの各5%%分を周囲に追加します"
        ),
    )

    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="出力JPEG品質。デフォルト: 95",
    )

    parser.add_argument(
        "--visualize-bbox",
        action="store_true",
        help="元画像にbboxと中心座標を描画",
    )

    parser.add_argument(
        "--visualize-layout",
        action="store_true",
        help="黒背景上にパネル画像を再配置",
    )

    parser.add_argument(
        "--visualize-grid",
        action="store_true",
        help="中心座標のみの配置図を生成",
    )

    parser.add_argument(
        "--auto-rotate",
        action="store_true",
        help="直線検出から画像を水平補正してから推論する",
    )

    return parser.parse_args()

def auto_rotate_image(image):
    """
    HoughLinesPで直線を検出し、
    支配的な角度へ画像を回転する
    """

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=100,
        maxLineGap=20,
    )

    if lines is None:
        return image, 0.0

    angles = []

    for line in lines:
        x1, y1, x2, y2 = line[0]

        length = np.hypot(
            x2 - x1,
            y2 - y1
        )

        if length < 100:
            continue

        angle = np.degrees(
            np.arctan2(
                y2 - y1,
                x2 - x1
            )
        )

        # -90～90へ正規化
        while angle > 90:
            angle -= 180

        while angle < -90:
            angle += 180

        # 垂直線を除外
        if abs(angle) > 45:
            continue

        angles.append(angle)

    if len(angles) < 5:
        return image, 0.0

    rotation_angle = np.median(
        angles
    )

    h, w = image.shape[:2]

    M = cv2.getRotationMatrix2D(
        (w / 2, h / 2),
        rotation_angle,
        1.0
    )

    rotated = cv2.warpAffine(
        image,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    return rotated, rotation_angle

def create_bbox_visualization(
    source_image: str,
    group,
    output_dir: Path,
):

    bbox_dir = output_dir / "visualize/visualize_bbox"
    bbox_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = cv2.imread(source_image)

    if image is None:
        print(
            f"[警告] 元画像が見つかりません: "
            f"{source_image}"
        )
        return

    image_height, image_width = image.shape[:2]

    for idx, (_, row) in enumerate(group.iterrows()):

        x = int(
            row["x_norm"] * image_width
        )

        y = int(
            row["y_norm"] * image_height
        )

        x1 = int(row["x1"])
        y1 = int(row["y1"])
        x2 = int(row["x2"])
        y2 = int(row["y2"])

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            1,
        )

        cv2.putText(
            image,
            f"({x},{y})",
            (x - 20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.25,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    save_path = (
        bbox_dir /
        f"{Path(source_image).stem}_bbox.jpg"
    )

    cv2.imwrite(
        str(save_path),
        image,
    )

def create_layout_visualization(
    source_image: str,
    group,
    output_dir: Path,
):

    layout_dir = output_dir / "visualize/visualize_layout"
    layout_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = cv2.imread(source_image)

    if image is None:
        print(
            f"[警告] 元画像が見つかりません: "
            f"{source_image}"
        )
        return

    image_height, image_width = image.shape[:2]

    canvas = np.zeros(
        (image_height, image_width, 3),
        dtype=np.uint8,
    )

    for idx, (_, row) in enumerate(group.iterrows()):

        panel_path = row["panel_image"]

        panel_img = cv2.imread(panel_path)

        if panel_img is None:
            continue

        # 見やすいように縮小
        scale = 0.8

        panel_img = cv2.resize(
            panel_img,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

        crop_h, crop_w = panel_img.shape[:2]

        x = int(
            row["x_norm"] * image_width
        )

        y = int(
            row["y_norm"] * image_height
        )

        x1 = x - crop_w // 2
        y1 = y - crop_h // 2

        x2 = x1 + crop_w
        y2 = y1 + crop_h

        # はみ出し防止
        if (
            x1 < 0
            or y1 < 0
            or x2 > image_width
            or y2 > image_height
        ):
            continue

        canvas[
            y1:y2,
            x1:x2
        ] = panel_img

        # cv2.circle(
        #     canvas,
        #     (x, y),
        #     2,
        #     (0, 0, 255),
        #     -1,
        # )

    save_path = (
        layout_dir /
        f"{Path(source_image).stem}_layout.jpg"
    )

    cv2.imwrite(
        str(save_path),
        canvas,
    )

    print(
        f"[layout] 保存: {save_path}"
    )

def create_grid_visualization(
    source_image: str,
    group,
    output_dir: Path,
):

    grid_dir = output_dir / "visualize/visualize_grid"
    grid_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = cv2.imread(source_image)

    if image is None:
        print(
            f"[警告] 元画像が見つかりません: "
            f"{source_image}"
        )
        return

    image_height, image_width = image.shape[:2]

    canvas = np.zeros(
        (image_height, image_width, 3),
        dtype=np.uint8,
    )

    for idx, (_, row) in enumerate(group.iterrows()):

        x = int(
            row["x_norm"] * image_width
        )

        y = int(
            row["y_norm"] * image_height
        )

        rect_w = 40
        rect_h = 20

        cv2.rectangle(
            canvas,
            (
                x - rect_w // 2,
                y - rect_h // 2
            ),
            (
                x + rect_w // 2,
                y + rect_h // 2
            ),
            (255, 255, 255),
            1,
        )

        cv2.putText(
            canvas,
            str(idx),
            (
                x - 10,
                y + 4
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    save_path = (
        grid_dir /
        f"{Path(source_image).stem}_grid.jpg"
    )

    cv2.imwrite(
        str(save_path),
        canvas,
    )

    print(
        f"[grid] 保存: {save_path}"
    )

def visualize_from_csv(
    csv_path: Path,
    output_dir: Path,
    draw_bbox: bool,
    draw_layout: bool,
    draw_grid: bool,
) -> None:

    import pandas as pd

    df = pd.read_csv(csv_path)

    for source_image, group in df.groupby("source_image"):

        if draw_bbox:
            create_bbox_visualization(
                source_image,
                group,
                output_dir,
            )

        if draw_layout:
            create_layout_visualization(
                source_image,
                group,
                output_dir,
            )

        if draw_grid:
            create_grid_visualization(
                source_image,
                group,
                output_dir,
            )


def collect_image_paths(input_path: Path) -> list:
    """
    入力が画像ならその1枚を返し、
    ディレクトリなら再帰的に画像を収集する。
    """
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"画像ファイルではありません: {input_path}")
        return [input_path]

    if not input_path.is_dir():
        raise FileNotFoundError(f"入力が見つかりません: {input_path}")

    image_paths = [
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(image_paths)


def create_source_id(
    image_path: Path,
    input_root: Path,
) -> str:
    """
    同名画像が別フォルダに存在しても衝突しないIDを作る。
    """
    if input_root.is_dir():
        relative_path = image_path.relative_to(input_root)
    else:
        relative_path = Path(image_path.name)

    relative_string = relative_path.as_posix()
    short_hash = hashlib.sha1(
        relative_string.encode("utf-8")
    ).hexdigest()[:8]

    safe_stem = image_path.stem.replace(" ", "_")

    return f"{safe_stem}_{short_hash}"


def add_padding_to_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    """
    バウンディングボックスに余白を追加し、
    画像範囲内に収める。
    """
    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = box_width * padding_ratio
    pad_y = box_height * padding_ratio

    crop_x1 = max(0, int(x1 - pad_x))
    crop_y1 = max(0, int(y1 - pad_y))
    crop_x2 = min(image_width, int(x2 + pad_x))
    crop_y2 = min(image_height, int(y2 + pad_y))

    return crop_x1, crop_y1, crop_x2, crop_y2


def get_class_name(
    model_names: dict | list,
    class_id: int,
) -> str:
    if isinstance(model_names, dict):
        return str(model_names.get(class_id, class_id))

    if 0 <= class_id < len(model_names):
        return str(model_names[class_id])

    return str(class_id)

def inverse_rotate_point(
    x,
    y,
    cx,
    cy,
    angle_deg,
):
    angle = np.radians(-angle_deg)

    dx = x - cx
    dy = y - cy

    rx = (
        dx * np.cos(angle)
        - dy * np.sin(angle)
    )

    ry = (
        dx * np.sin(angle)
        + dy * np.cos(angle)
    )

    return (
        rx + cx,
        ry + cy,
    )

def process_image(
    model: YOLO,
    image_path: Path,
    input_root: Path,
    crop_output_dir: Path,
    conf_threshold: float,
    iou_threshold: float,
    image_size: int,
    device: str | None,
    panel_class_id: int | None,
    padding_ratio: float,
    jpeg_quality: int,
    auto_rotate: bool,
) -> list[dict]:
    image = cv2.imread(str(image_path))
    angle = 0

    if image is None:
        print(f"[警告] 画像を読み込めませんでした: {image_path}")
        return []

    if auto_rotate:
        image, angle = auto_rotate_image(image)

        print(
            f"[補正] {image_path.name} "
            f"{angle:.2f}deg"
        )

        rotate_dir = (
            crop_output_dir.parent /
            "rotated"
        )

        rotate_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        rotate_path = (
            rotate_dir /
            f"{image_path.stem}_rotated.jpg"
        )

        cv2.imwrite(
            str(rotate_path),
            image
        )

    image_height, image_width = image.shape[:2]

    predict_options = {
        "source": image,
        "conf": conf_threshold,
        "iou": iou_threshold,
        "imgsz": image_size,
        "verbose": False,
    }

    if device is not None:
        predict_options["device"] = device

    results = model.predict(**predict_options)

    if not results:
        print(f"[警告] 推論結果がありません: {image_path}")
        return []

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        print(f"[情報] パネルが検出されませんでした: {image_path}")
        return []

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)

    source_id = create_source_id(image_path, input_root)

    detections: list[dict] = []

    for detection_index, (box, confidence, class_id) in enumerate(
        zip(boxes_xyxy, confidences, class_ids)
    ):
        if panel_class_id is not None and class_id != panel_class_id:
            continue

        x1, y1, x2, y2 = map(float, box)

        # 座標を元画像の範囲内に収める
        x1 = max(0.0, min(x1, image_width - 1))
        y1 = max(0.0, min(y1, image_height - 1))
        x2 = max(0.0, min(x2, image_width))
        y2 = max(0.0, min(y2, image_height))

        if x2 <= x1 or y2 <= y1:
            print(
                f"[警告] 不正な検出枠をスキップしました: "
                f"{image_path}, box={box}"
            )
            continue

        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        box_width = x2 - x1
        box_height = y2 - y1

        # 高さゼロを防止
        if box_height <= 0:
            # print(
            #     f"[除外] 高さが不正です: "
            #     f"{box_width:.1f}x{box_height:.1f}px"
            # )
            continue

        aspect_ratio = box_width / box_height

        MIN_PANEL_WIDTH = 30
        MIN_ASPECT_RATIO = 1.5

        if box_width < MIN_PANEL_WIDTH:
            # print(
            #     f"[除外] 幅が小さすぎます: "
            #     f"{box_width:.1f}x{box_height:.1f}px, "
            #     f"縦横比={aspect_ratio:.2f}"
            # )
            continue

        if aspect_ratio < MIN_ASPECT_RATIO:
            # print(
            #     f"[除外] 縦横比が不適切です: "
            #     f"{box_width:.1f}x{box_height:.1f}px, "
            #     f"縦横比={aspect_ratio:.2f}"
            # )
            continue

        # 元画像サイズに対する正規化座標
        x_norm = center_x / image_width
        y_norm = center_y / image_height
        width_norm = box_width / image_width
        height_norm = box_height / image_height

        orig_x, orig_y = inverse_rotate_point(
            center_x,
            center_y,
            image_width/2,
            image_height/2,
            angle
        )

        crop_x1, crop_y1, crop_x2, crop_y2 = add_padding_to_box(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            image_width=image_width,
            image_height=image_height,
            padding_ratio=padding_ratio,
        )

        panel_crop = image[
            crop_y1:crop_y2,
            crop_x1:crop_x2,
        ]

        if panel_crop.size == 0:
            print(
                f"[警告] 切り出し画像が空なのでスキップしました: "
                f"{image_path}"
            )
            continue

        #panel_crop = cv2.resize(panel_crop, (224, 224), interpolation=cv2.INTER_LINEAR)

        panel_id = f"{source_id}_panel_{detection_index:04d}"
        panel_filename = f"{panel_id}.jpg"
        panel_path = crop_output_dir / panel_filename

        save_success = cv2.imwrite(
            str(panel_path),
            panel_crop,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )

        if not save_success:
            print(f"[警告] 保存に失敗しました: {panel_path}")
            continue

        class_name = get_class_name(model.names, class_id)

        detection = {
            "panel_id": panel_id,
            "source_image": image_path.as_posix(),
            "panel_image": panel_path.as_posix(),
            "class_id": class_id,
            "class_name": class_name,
            "confidence": round(float(confidence), 6),
            "x1": round(x1, 3),
            "y1": round(y1, 3),
            "x2": round(x2, 3),
            "y2": round(y2, 3),
            "center_x": orig_x,
            "center_y": orig_y,
            "width": round(box_width, 3),
            "height": round(box_height, 3),
            "x_norm": round(x_norm, 8),
            "y_norm": round(y_norm, 8),
            "width_norm": round(width_norm, 8),
            "height_norm": round(height_norm, 8),
            "image_width": image_width,
            "image_height": image_height,
        }

        detections.append(detection)

    return detections


def save_csv(
    records: list[dict],
    csv_path: Path,
) -> None:
    with csv_path.open(
        mode="w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS,
        )

        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    args = parse_args()

    # -------------------------
    # visualize モード
    # -------------------------
    if (
        args.visualize_bbox
        or args.visualize_layout
        or args.visualize_grid
    ):

        csv_path = (
            args.output /
            "metadata" /
            "panels.csv"
        )

        if not csv_path.exists():
            raise FileNotFoundError(
                f"CSVが見つかりません: {csv_path}"
            )

        visualize_from_csv(
            csv_path=csv_path,
            output_dir=args.output,
            draw_bbox=args.visualize_bbox,
            draw_layout=args.visualize_layout,
            draw_grid=args.visualize_grid,
        )

        return

    # -------------------------
    # 収集モード
    # -------------------------
    if args.model is None:
        raise ValueError(
            "--model を指定してください"
        )

    if args.input is None:
        raise ValueError(
            "--input を指定してください"
        )

    if not args.model.exists():
        raise FileNotFoundError(
            f"モデルが見つかりません: {args.model}"
        )

    if args.padding < 0:
        raise ValueError("--padding は0以上にしてください")

    if not 0 <= args.jpeg_quality <= 100:
        raise ValueError(
            "--jpeg-quality は0から100にしてください"
        )

    output_dir = args.output
    crop_output_dir = output_dir / "images"
    csv_output_path = output_dir / "metadata/panels.csv"

    output_dir.mkdir(parents=True, exist_ok=True)
    crop_output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_image_paths(args.input)

    if not image_paths:
        raise RuntimeError(
            f"入力画像が見つかりませんでした: {args.input}"
        )

    print(f"モデルを読み込んでいます: {args.model}")
    model = YOLO(str(args.model))

    print(f"入力画像数: {len(image_paths)}")
    print(f"パネル画像出力先: {crop_output_dir}")
    print(f"座標CSV出力先: {csv_output_path}")

    all_records = []

    for image_index, image_path in enumerate(
        image_paths,
        start=1,
    ):
        records = process_image(
            model=model,
            image_path=image_path,
            input_root=args.input,
            crop_output_dir=crop_output_dir,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            image_size=args.imgsz,
            device=args.device,
            panel_class_id=args.panel_class_id,
            padding_ratio=args.padding,
            jpeg_quality=args.jpeg_quality,
            auto_rotate=args.auto_rotate
        )

        all_records.extend(records)

        print(
            f"[{image_index}/{len(image_paths)}] "
            f"{image_path.name}: {len(records)}枚保存"
        )

    save_csv(
        records=all_records,
        csv_path=csv_output_path,
    )

    print()
    print("処理が完了しました")
    print(f"元画像数: {len(image_paths)}")
    print(f"パネル画像数: {len(all_records)}")
    print(f"CSV: {csv_output_path}")


if __name__ == "__main__":
    main()