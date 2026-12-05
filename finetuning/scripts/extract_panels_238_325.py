from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
CSV_COLUMNS = [
    'panel_id', 'frame_number', 'source_image', 'panel_image',
    'class_id', 'class_name', 'confidence',
    'x1', 'y1', 'x2', 'y2', 'center_x', 'center_y',
    'width', 'height', 'x_norm', 'y_norm', 'width_norm', 'height_norm',
    'image_width', 'image_height',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            '回転補正済みresource_imagesの指定番号だけをYOLOで検出し、'
            'パネル画像と同一座標系の座標CSVを保存します。'
        )
    )
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=int, default=238)
    parser.add_argument('--end', type=int, default=325)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.7)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--panel-class-id', type=int, default=None)
    parser.add_argument('--padding', type=float, default=0.0)
    parser.add_argument('--jpeg-quality', type=int, default=95)
    parser.add_argument('--min-panel-width', type=float, default=30.0)
    parser.add_argument('--min-aspect-ratio', type=float, default=1.5)
    parser.add_argument(
        '--csv-name', type=str, default='panels_238_325.csv',
        help='output/metadata以下に保存するCSV名',
    )
    parser.add_argument(
        '--preview', action=argparse.BooleanOptionalAction, default=True,
        help='bbox確認画像をoutput/previewへ保存します',
    )
    parser.add_argument(
        '--clean-output', action='store_true',
        help='今回対象と同じpanel_idの既存切り抜き画像を処理前に削除します',
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.model.is_file():
        raise FileNotFoundError(f'モデルが見つかりません: {args.model}')
    if not args.input.exists():
        raise FileNotFoundError(f'入力が見つかりません: {args.input}')
    if args.start > args.end:
        raise ValueError('--start は --end 以下にしてください')
    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
        raise ValueError('--conf と --iou は0〜1にしてください')
    if args.padding < 0:
        raise ValueError('--padding は0以上にしてください')
    if not 0 <= args.jpeg_quality <= 100:
        raise ValueError('--jpeg-quality は0〜100にしてください')
    if args.imgsz < 1:
        raise ValueError('--imgsz は1以上にしてください')
    if args.min_panel_width < 0 or args.min_aspect_ratio <= 0:
        raise ValueError('パネル寸法のしきい値が不正です')
    if not args.csv_name.lower().endswith('.csv'):
        raise ValueError('--csv-name は.csvで終わる名前にしてください')


def extract_image_number(path: Path) -> int | None:
    """238.jpg、frame_238.jpg、resource_00238.pngなどから番号を取得する。"""
    match = re.match(r'^(\d+)(?:\D|$)', path.stem)
    if match is None:
        match = re.search(r'(?<!\d)(\d+)(?!\d)', path.stem)
    return int(match.group(1)) if match else None


def collect_image_paths(
    input_path: Path,
    start_number: int,
    end_number: int,
) -> list[tuple[int, Path]]:
    paths = [input_path] if input_path.is_file() else input_path.rglob('*')
    targets: list[tuple[int, Path]] = []
    no_number: list[Path] = []

    for path in paths:
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        number = extract_image_number(path)
        if number is None:
            no_number.append(path)
            continue
        if start_number <= number <= end_number:
            targets.append((number, path))

    targets.sort(key=lambda item: (item[0], item[1].as_posix()))

    grouped: dict[int, list[Path]] = {}
    for number, path in targets:
        grouped.setdefault(number, []).append(path)
    duplicates = {number: paths for number, paths in grouped.items() if len(paths) > 1}
    if duplicates:
        details = '\n'.join(
            f'  {number}: {[str(path) for path in paths]}'
            for number, paths in duplicates.items()
        )
        raise RuntimeError(f'同じ画像番号が複数あります:\n{details}')

    if no_number:
        print(f'[情報] 番号を取得できず除外した画像: {len(no_number)}枚')

    return targets


def create_source_id(number: int, image_path: Path, input_root: Path) -> str:
    if input_root.is_dir():
        try:
            relative = image_path.resolve().relative_to(input_root.resolve())
        except ValueError:
            relative = Path(image_path.name)
    else:
        relative = Path(image_path.name)
    digest = hashlib.sha1(relative.as_posix().encode('utf-8')).hexdigest()[:8]
    safe_stem = re.sub(r'[^0-9A-Za-z_.-]+', '_', image_path.stem)
    return f'frame_{number:04d}_{safe_stem}_{digest}'


def add_padding_to_box(
    x1: float, y1: float, x2: float, y2: float,
    image_width: int, image_height: int, padding_ratio: float,
) -> tuple[int, int, int, int]:
    width = x2 - x1
    height = y2 - y1
    pad_x = width * padding_ratio
    pad_y = height * padding_ratio
    return (
        max(0, int(np.floor(x1 - pad_x))),
        max(0, int(np.floor(y1 - pad_y))),
        min(image_width, int(np.ceil(x2 + pad_x))),
        min(image_height, int(np.ceil(y2 + pad_y))),
    )


def get_class_name(model_names: dict | list, class_id: int) -> str:
    if isinstance(model_names, dict):
        return str(model_names.get(class_id, class_id))
    return str(model_names[class_id]) if 0 <= class_id < len(model_names) else str(class_id)


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: Path, image: np.ndarray, jpeg_quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if extension in {'.jpg', '.jpeg'} else []
    success, encoded = cv2.imencode(extension, image, params)
    if not success:
        raise OSError(f'画像エンコードに失敗しました: {path}')
    encoded.tofile(str(path))


def process_image(
    model: YOLO,
    frame_number: int,
    image_path: Path,
    input_root: Path,
    crop_output_dir: Path,
    preview_output_dir: Path,
    args: argparse.Namespace,
) -> list[dict]:
    # resource_imagesは既に回転補正済みなので、この画像をそのまま基準にする。
    image = imread_unicode(image_path)
    if image is None:
        print(f'[警告] 画像を読み込めません: {image_path}')
        return []

    image_height, image_width = image.shape[:2]
    options = {
        'source': image,
        'conf': args.conf,
        'iou': args.iou,
        'imgsz': args.imgsz,
        'verbose': False,
    }
    if args.device is not None:
        options['device'] = args.device

    results = model.predict(**options)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        print(f'[情報] パネル未検出: {image_path.name}')
        if args.preview:
            imwrite_unicode(
                preview_output_dir / f'{frame_number:04d}_{image_path.stem}_preview.jpg',
                image,
                args.jpeg_quality,
            )
        return []

    result = results[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    source_id = create_source_id(frame_number, image_path, input_root)
    preview = image.copy()
    records: list[dict] = []
    accepted_index = 0

    for box, confidence, class_id in zip(boxes, confidences, class_ids):
        if args.panel_class_id is not None and class_id != args.panel_class_id:
            continue

        x1, y1, x2, y2 = map(float, box)
        x1 = max(0.0, min(x1, image_width - 1.0))
        y1 = max(0.0, min(y1, image_height - 1.0))
        x2 = max(0.0, min(x2, float(image_width)))
        y2 = max(0.0, min(y2, float(image_height)))
        if x2 <= x1 or y2 <= y1:
            continue

        box_width = x2 - x1
        box_height = y2 - y1
        aspect_ratio = box_width / box_height
        if box_width < args.min_panel_width or aspect_ratio < args.min_aspect_ratio:
            continue

        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        crop_x1, crop_y1, crop_x2, crop_y2 = add_padding_to_box(
            x1, y1, x2, y2,
            image_width, image_height, args.padding,
        )
        panel_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
        if panel_crop.size == 0:
            continue

        panel_id = f'{source_id}_panel_{accepted_index:04d}'
        panel_path = crop_output_dir / f'{panel_id}.jpg'
        imwrite_unicode(panel_path, panel_crop, args.jpeg_quality)

        records.append({
            'panel_id': panel_id,
            'frame_number': frame_number,
            'source_image': image_path.as_posix(),
            'panel_image': panel_path.as_posix(),
            'class_id': int(class_id),
            'class_name': get_class_name(model.names, int(class_id)),
            'confidence': round(float(confidence), 6),
            # 以下はすべてsource_image、つまり現在の回転補正済み画像基準。
            'x1': round(x1, 3),
            'y1': round(y1, 3),
            'x2': round(x2, 3),
            'y2': round(y2, 3),
            'center_x': round(center_x, 3),
            'center_y': round(center_y, 3),
            'width': round(box_width, 3),
            'height': round(box_height, 3),
            'x_norm': round(center_x / image_width, 8),
            'y_norm': round(center_y / image_height, 8),
            'width_norm': round(box_width / image_width, 8),
            'height_norm': round(box_height / image_height, 8),
            'image_width': image_width,
            'image_height': image_height,
        })

        if args.preview:
            cv2.rectangle(
                preview,
                (int(round(x1)), int(round(y1))),
                (int(round(x2)), int(round(y2))),
                (0, 255, 0),
                2,
            )
            cv2.putText(
                preview,
                f'{accepted_index}:{float(confidence):.2f}',
                (int(round(x1)), max(18, int(round(y1)) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        accepted_index += 1

    if args.preview:
        imwrite_unicode(
            preview_output_dir / f'{frame_number:04d}_{image_path.stem}_preview.jpg',
            preview,
            args.jpeg_quality,
        )

    return records


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def clean_current_outputs(crop_dir: Path, preview_dir: Path, start: int, end: int) -> None:
    # panel_idはframe_0238...形式なので、今回の番号範囲に該当するものだけを削除する。
    removed = 0
    for directory in (crop_dir, preview_dir):
        if not directory.exists():
            continue
        for path in directory.iterdir():
            if not path.is_file():
                continue
            match = re.match(r'^(?:frame_)?(\d{4})_', path.name)
            if match and start <= int(match.group(1)) <= end:
                path.unlink()
                removed += 1
    print(f'[整理] 既存の対象範囲出力を{removed}ファイル削除しました')


def main() -> None:
    args = parse_args()
    validate_args(args)

    targets = collect_image_paths(args.input, args.start, args.end)
    if not targets:
        raise RuntimeError(
            f'{args.start}〜{args.end}番の画像が見つかりません: {args.input}'
        )

    found_numbers = {number for number, _ in targets}
    missing = sorted(set(range(args.start, args.end + 1)) - found_numbers)
    expected = args.end - args.start + 1
    print(f'[対象] {len(targets)}枚 / 期待値 {expected}枚')
    if missing:
        print(f'[警告] 欠番: {missing}')

    crop_dir = args.output / 'images'
    preview_dir = args.output / 'preview'
    metadata_dir = args.output / 'metadata'
    csv_path = metadata_dir / args.csv_name
    for directory in (crop_dir, preview_dir, metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if args.clean_output:
        clean_current_outputs(crop_dir, preview_dir, args.start, args.end)

    print(f'[入力] {args.input}')
    print('[座標基準] source_image内の現在の画像。追加の回転処理は行いません')
    print(f'[切り抜き] {crop_dir}')
    print(f'[CSV] {csv_path}')
    print(f'[モデル] {args.model}')
    model = YOLO(str(args.model))

    all_records: list[dict] = []
    per_frame_counts: dict[int, int] = {}
    for index, (number, image_path) in enumerate(targets, start=1):
        records = process_image(
            model=model,
            frame_number=number,
            image_path=image_path,
            input_root=args.input,
            crop_output_dir=crop_dir,
            preview_output_dir=preview_dir,
            args=args,
        )
        all_records.extend(records)
        per_frame_counts[number] = len(records)
        print(
            f'[{index:03d}/{len(targets):03d}] '
            f'{number}: {image_path.name} -> {len(records)}枚'
        )

    write_csv(csv_path, all_records)
    no_detection = [number for number, count in per_frame_counts.items() if count == 0]
    print('\n処理が完了しました')
    print(f'処理画像数: {len(targets)}')
    print(f'パネル画像数: {len(all_records)}')
    print(f'未検出画像番号: {no_detection or "なし"}')
    print(f'切り抜き先: {crop_dir}')
    print(f'確認画像: {preview_dir if args.preview else "保存なし"}')
    print(f'CSV: {csv_path}')


if __name__ == '__main__':
    main()
