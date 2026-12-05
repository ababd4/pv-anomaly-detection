from __future__ import annotations

import argparse
import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
PANEL_COLUMNS = [
    'panel_id', 'frame_number', 'source_image', 'rotated_image', 'panel_image',
    'rotation_angle_deg', 'rotation_status', 'line_count', 'class_id',
    'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2', 'center_x',
    'center_y', 'width', 'height', 'x_norm', 'y_norm', 'width_norm',
    'height_norm', 'image_width', 'image_height',
]
REPORT_COLUMNS = [
    'frame_number', 'source_image', 'rotated_image', 'rotation_status',
    'rotation_angle_deg', 'line_count', 'detections', 'saved_crops',
    'source_replaced', 'source_backup',
]


@dataclass(frozen=True)
class RotationResult:
    image: np.ndarray
    angle_deg: float
    status: str
    line_count: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='238〜346番を回転補正し、v5へ追加する前のテストを行います。'
    )
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--v5', type=Path, default=Path('v5'))
    p.add_argument('--start', type=int, default=238)
    p.add_argument('--end', type=int, default=346)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--iou', type=float, default=0.7)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--panel-class-id', type=int, default=None)
    p.add_argument('--padding', type=float, default=0.0)
    p.add_argument('--jpeg-quality', type=int, default=95)
    p.add_argument('--max-rotation', type=float, default=30.0)
    p.add_argument('--min-lines', type=int, default=5)
    p.add_argument('--hough-threshold', type=int, default=80)
    p.add_argument('--min-line-length-ratio', type=float, default=0.12)
    p.add_argument('--preview', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--save-test-crops', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--overwrite-rotated', action='store_true')
    p.add_argument(
        '--replace-source-under-angle', type=float, default=None, metavar='DEG',
        help=(
            '推定回転角の絶対値がDEG未満かつstatus=rotatedの画像だけ、'
            '入力元画像を回転後画像で置換します。例: 5。'
            '置換前画像はv5/test/source_backupへ退避します'
        ),
    )
    return p.parse_args()


def validate_args(a: argparse.Namespace) -> None:
    if not a.model.is_file():
        raise FileNotFoundError(f'モデルが見つかりません: {a.model}')
    if not a.input.exists():
        raise FileNotFoundError(f'入力が見つかりません: {a.input}')
    if a.start > a.end:
        raise ValueError('--start は --end 以下にしてください')
    if not 0 <= a.conf <= 1 or not 0 <= a.iou <= 1:
        raise ValueError('--conf と --iou は0〜1にしてください')
    if a.padding < 0 or not 0 <= a.jpeg_quality <= 100:
        raise ValueError('--padding は0以上、--jpeg-quality は0〜100にしてください')
    if a.max_rotation <= 0 or a.min_lines < 1:
        raise ValueError('--max-rotation は正数、--min-lines は1以上にしてください')
    if a.replace_source_under_angle is not None and a.replace_source_under_angle <= 0:
        raise ValueError('--replace-source-under-angle は0より大きくしてください')


def frame_number(path: Path) -> int | None:
    m = re.match(r'^(\d+)(?:\D|$)', path.stem)
    if m is None:
        m = re.search(r'(?<!\d)(\d+)(?!\d)', path.stem)
    return int(m.group(1)) if m else None


def collect_images(root: Path, start: int, end: int) -> list[tuple[int, Path]]:
    paths = [root] if root.is_file() else root.rglob('*')
    found = []
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        number = frame_number(path)
        if number is not None and start <= number <= end:
            found.append((number, path))
    found.sort(key=lambda x: (x[0], x[1].as_posix()))
    grouped: dict[int, list[Path]] = {}
    for number, path in found:
        grouped.setdefault(number, []).append(path)
    duplicates = {n: ps for n, ps in grouped.items() if len(ps) > 1}
    if duplicates:
        text = '\n'.join(f'  {n}: {[str(p) for p in ps]}' for n, ps in duplicates.items())
        raise RuntimeError(f'同じフレーム番号が複数あります:\n{text}')
    return found


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    index = np.searchsorted(np.cumsum(weights), weights.sum() * 0.5, side='left')
    return float(values[index])


def rotate_same_size(image: np.ndarray, angle: float) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )


def estimate_rotation(image: np.ndarray, a: argparse.Namespace) -> RotationResult:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    h, w = image.shape[:2]
    min_length = max(40, int(min(w, h) * a.min_line_length_ratio))
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 720, a.hough_threshold,
        minLineLength=min_length, maxLineGap=max(10, min_length // 5),
    )
    if lines is None:
        return RotationResult(image.copy(), 0.0, 'no_lines', 0)

    angles, lengths = [], []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < min_length:
            continue
        angle = ((float(np.degrees(np.arctan2(dy, dx))) + 90) % 180) - 90
        if abs(angle) <= a.max_rotation:
            angles.append(angle)
            lengths.append(length)
    if len(angles) < a.min_lines:
        return RotationResult(image.copy(), 0.0, 'insufficient_lines', len(angles))

    av = np.asarray(angles, dtype=float)
    lw = np.asarray(lengths, dtype=float)
    initial = weighted_median(av, lw)
    deviation = np.abs(av - initial)
    mad = float(np.median(deviation))
    inliers = deviation <= max(1.0, 3.0 * 1.4826 * mad)
    count = int(inliers.sum())
    if count < a.min_lines:
        return RotationResult(image.copy(), 0.0, 'unstable_angle', count)
    angle = weighted_median(av[inliers], lw[inliers])
    if abs(angle) < 0.15:
        return RotationResult(image.copy(), 0.0, 'already_level', count)
    return RotationResult(rotate_same_size(image, angle), angle, 'rotated', count)


def write_image(path: Path, image: np.ndarray, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in {'.jpg', '.jpeg'} else []
    if not cv2.imwrite(str(path), image, params):
        raise OSError(f'画像保存に失敗しました: {path}')


def replace_source(
    source: Path, rotated: np.ndarray, number: int, backup_dir: Path, quality: int
) -> Path:
    backup = backup_dir / f'{number:04d}_{source.name}'
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        backup.write_bytes(source.read_bytes())
    write_image(source, rotated, quality)
    return backup


def class_name(names: dict | list, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    return str(names[class_id]) if 0 <= class_id < len(names) else str(class_id)


def source_id(number: int, path: Path) -> str:
    digest = hashlib.sha1(path.resolve().as_posix().encode()).hexdigest()[:8]
    return f'frame_{number:04d}_{digest}'


def crop_box(box: np.ndarray, w: int, h: int, padding: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = map(float, box)
    px, py = (x2 - x1) * padding, (y2 - y1) * padding
    return max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(np.ceil(x2 + px))), min(h, int(np.ceil(y2 + py)))


def process_image(
    model: YOLO, number: int, path: Path, a: argparse.Namespace,
    rotated_dir: Path, crop_dir: Path, preview_dir: Path, backup_dir: Path,
) -> tuple[list[dict], dict]:
    original = cv2.imread(str(path))
    if original is None:
        return [], {
            'frame_number': number, 'source_image': path.as_posix(), 'rotated_image': '',
            'rotation_status': 'read_error', 'rotation_angle_deg': 0.0, 'line_count': 0,
            'detections': 0, 'saved_crops': 0, 'source_replaced': False, 'source_backup': '',
        }

    rotation = estimate_rotation(original, a)
    rotated_path = rotated_dir / f'{number:04d}_{path.stem}_rotated.jpg'
    if a.overwrite_rotated or not rotated_path.exists():
        write_image(rotated_path, rotation.image, a.jpeg_quality)

    replaced, backup_text = False, ''
    limit = a.replace_source_under_angle
    if limit is not None and rotation.status == 'rotated' and 0 < abs(rotation.angle_deg) < limit:
        backup = replace_source(path, rotation.image, number, backup_dir, a.jpeg_quality)
        replaced, backup_text = True, backup.as_posix()
        print(f'[元画像置換] {number}: {rotation.angle_deg:+.2f} deg -> {path}')

    options = dict(source=rotation.image, conf=a.conf, iou=a.iou, imgsz=a.imgsz, verbose=False)
    if a.device is not None:
        options['device'] = a.device
    result = model.predict(**options)[0]
    h, w = rotation.image.shape[:2]
    preview = rotation.image.copy()
    records = []
    if result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        accepted = 0
        for box, confidence, cid in zip(boxes, confs, classes):
            if a.panel_class_id is not None and cid != a.panel_class_id:
                continue
            x1, y1, x2, y2 = map(float, box)
            x1, y1, x2, y2 = max(0., x1), max(0., y1), min(float(w), x2), min(float(h), y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 30 or bh <= 0 or bw / bh < 1.5:
                continue
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            panel_id = f'{source_id(number, path)}_panel_{accepted:04d}'
            panel_path = crop_dir / f'{panel_id}.jpg'
            ax1, ay1, ax2, ay2 = crop_box(np.array([x1, y1, x2, y2]), w, h, a.padding)
            crop = rotation.image[ay1:ay2, ax1:ax2]
            if crop.size == 0:
                continue
            if a.save_test_crops:
                write_image(panel_path, crop, a.jpeg_quality)
            records.append({
                'panel_id': panel_id, 'frame_number': number, 'source_image': path.as_posix(),
                'rotated_image': rotated_path.as_posix(),
                'panel_image': panel_path.as_posix() if a.save_test_crops else '',
                'rotation_angle_deg': round(rotation.angle_deg, 6),
                'rotation_status': rotation.status, 'line_count': rotation.line_count,
                'class_id': int(cid), 'class_name': class_name(model.names, int(cid)),
                'confidence': round(float(confidence), 6),
                'x1': round(x1, 3), 'y1': round(y1, 3), 'x2': round(x2, 3), 'y2': round(y2, 3),
                'center_x': round(cx, 3), 'center_y': round(cy, 3),
                'width': round(bw, 3), 'height': round(bh, 3),
                'x_norm': round(cx / w, 8), 'y_norm': round(cy / h, 8),
                'width_norm': round(bw / w, 8), 'height_norm': round(bh / h, 8),
                'image_width': w, 'image_height': h,
            })
            if a.preview:
                cv2.rectangle(preview, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(preview, f'{accepted}:{confidence:.2f}', (int(x1), max(18, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1, cv2.LINE_AA)
            accepted += 1
    if a.preview:
        cv2.putText(preview, f'angle={rotation.angle_deg:.2f} status={rotation.status}',
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2, cv2.LINE_AA)
        write_image(preview_dir / f'{number:04d}_preview.jpg', preview, a.jpeg_quality)

    report = {
        'frame_number': number, 'source_image': path.as_posix(),
        'rotated_image': rotated_path.as_posix(), 'rotation_status': rotation.status,
        'rotation_angle_deg': round(rotation.angle_deg, 6), 'line_count': rotation.line_count,
        'detections': len(records), 'saved_crops': len(records) if a.save_test_crops else 0,
        'source_replaced': replaced, 'source_backup': backup_text,
    }
    return records, report


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    a = parse_args()
    validate_args(a)
    targets = collect_images(a.input, a.start, a.end)
    if not targets:
        raise RuntimeError(f'{a.start}〜{a.end}番の画像が見つかりません')
    missing = sorted(set(range(a.start, a.end + 1)) - {n for n, _ in targets})
    print(f'[対象] {len(targets)}枚 / 期待値 {a.end - a.start + 1}枚')
    if missing:
        print(f'[警告] 欠番: {missing}')

    rotated_dir = a.v5 / 'rotated'
    test_dir = a.v5 / 'test'
    crop_dir = test_dir / 'images'
    preview_dir = test_dir / 'preview'
    metadata_dir = test_dir / 'metadata'
    backup_dir = test_dir / 'source_backup'
    for directory in (rotated_dir, crop_dir, preview_dir, metadata_dir, backup_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print(f'[保護対象] {a.v5 / "images"}')
    print(f'[保護対象] {a.v5 / "metadata" / "similarity_yolo_dup.csv"}')
    if a.replace_source_under_angle is None:
        print('[元画像] 置換なし')
    else:
        print(f'[元画像] abs(angle) < {a.replace_source_under_angle} deg のみ置換')
        print(f'[バックアップ] {backup_dir}')

    model = YOLO(str(a.model))
    panels, reports = [], []
    for index, (number, path) in enumerate(targets, 1):
        rows, report = process_image(
            model, number, path, a, rotated_dir, crop_dir, preview_dir, backup_dir
        )
        panels.extend(rows)
        reports.append(report)
        print(f'[{index:03d}/{len(targets):03d}] frame={number} '
              f'angle={report["rotation_angle_deg"]:+.2f} '
              f'status={report["rotation_status"]} panels={report["detections"]} '
              f'replaced={report["source_replaced"]}')

    write_csv(metadata_dir / 'test_panels.csv', panels, PANEL_COLUMNS)
    write_csv(metadata_dir / 'rotation_report.csv', reports, REPORT_COLUMNS)
    replaced = [r['frame_number'] for r in reports if r['source_replaced']]
    no_detection = [r['frame_number'] for r in reports if r['detections'] == 0]
    attention = [r['frame_number'] for r in reports if r['rotation_status'] not in {'rotated', 'already_level'}]
    print('\n完了。v5/images と similarity_yolo_dup.csv は変更していません。')
    print(f'回転画像: {rotated_dir}')
    print(f'確認画像: {preview_dir}')
    print(f'仮切り出し: {crop_dir}')
    print(f'診断CSV: {metadata_dir / "rotation_report.csv"}')
    print(f'置換フレーム: {replaced or "なし"}')
    print(f'未検出フレーム: {no_detection or "なし"}')
    print(f'回転要確認フレーム: {attention or "なし"}')


if __name__ == '__main__':
    main()
