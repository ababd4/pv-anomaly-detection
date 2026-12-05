from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm
from ultralytics import YOLO

NEIGHBOR_SLOTS = ('left2', 'left1', 'right1', 'right2')
REQUIRED_COLUMNS = {
    'panel_id', 'source_image', 'panel_image', 'center_x', 'center_y', 'height'
}
TARGET_SIZE = (224, 224)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='v5のパネルCSVから同一行の左右2枚ずつを判定し、類似度を計算します。'
    )
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--dataset-root', type=Path, default=None)
    p.add_argument('--row-y-tolerance-ratio', type=float, default=0.75)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--no-pretrained', action='store_true')
    p.add_argument('--similarity-method', choices=['pixel', 'resnet18', 'yolo'], default='pixel')
    p.add_argument('--classify-model', type=Path, default=None)
    p.add_argument('--visualize-neighbors', action='store_true')
    p.add_argument('--visualize-only', action='store_true')
    p.add_argument('--visualize-dir', type=Path, default=None)
    p.add_argument('--visualize-rows', action='store_true')
    p.add_argument('--visualize-rows-dir', type=Path, default=None)
    p.add_argument(
        '--source-column', choices=['auto', 'source_image', 'rotated_image'], default='auto',
        help='可視化に使う元画像列。autoはrotated_imageが存在すれば優先します。',
    )
    return p.parse_args()


def validate_args(a: argparse.Namespace) -> None:
    if a.row_y_tolerance_ratio <= 0:
        raise ValueError('--row-y-tolerance-ratioは0より大きくしてください')
    if a.batch_size <= 0 or a.workers < 0:
        raise ValueError('--batch-sizeは1以上、--workersは0以上にしてください')
    if a.visualize_only and not (a.visualize_neighbors or a.visualize_rows):
        raise ValueError('--visualize-onlyには可視化オプションも指定してください')
    if a.similarity_method == 'yolo' and a.classify_model is None:
        raise ValueError('YOLO方式では--classify-modelを指定してください')


def format_time(seconds: float) -> str:
    if seconds >= 3600:
        return f'{int(seconds // 3600)}時間{int(seconds % 3600 // 60)}分{seconds % 60:.2f}秒'
    if seconds >= 60:
        return f'{int(seconds // 60)}分{seconds % 60:.2f}秒'
    return f'{seconds:.3f}秒'


def resolve_device(value: str | None) -> torch.device:
    device = torch.device(value or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDAを利用できません。--device cpuを指定してください')
    return device


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: Path, image: np.ndarray, quality: int = 95) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in {'.jpg', '.jpeg'} else []
        ok, encoded = cv2.imencode(path.suffix, image, params)
        if ok:
            encoded.tofile(str(path))
        return bool(ok)
    except Exception:
        return False


def resolve_path(value: str, csv_path: Path, dataset_root: Path | None) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path]
    if dataset_root is not None:
        candidates.extend([dataset_root / path, dataset_root / path.name])
    candidates.extend([
        csv_path.parent / path,
        csv_path.parent.parent / path,
        csv_path.parent.parent.parent / path,
    ])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0]


def choose_source_column(frame: pd.DataFrame, option: str) -> str:
    if option == 'source_image':
        return 'source_image'
    if option == 'rotated_image':
        if 'rotated_image' not in frame.columns:
            raise ValueError('CSVにrotated_image列がありません')
        return 'rotated_image'
    if 'rotated_image' in frame.columns and frame['rotated_image'].notna().any():
        return 'rotated_image'
    return 'source_image'


def load_metadata(
    csv_path: Path, dataset_root: Path | None, source_column_option: str
) -> tuple[pd.DataFrame, str]:
    if not csv_path.is_file():
        raise FileNotFoundError(f'CSVが見つかりません: {csv_path}')
    frame = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f'CSVに必要な列がありません: {sorted(missing)}')
    if frame.empty:
        raise ValueError('CSVにパネル情報がありません')

    for column in ('center_x', 'center_y', 'height'):
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    if 'width' in frame.columns:
        frame['width'] = pd.to_numeric(frame['width'], errors='coerce')
    invalid = frame[['center_x', 'center_y']].isna().any(axis=1)
    if invalid.any():
        print(f'[警告] 座標不正の{int(invalid.sum())}行を除外します')
        frame = frame.loc[~invalid].copy()

    source_column = choose_source_column(frame, source_column_option)
    frame['effective_source_image'] = frame[source_column]
    frame['panel_path_resolved'] = frame['panel_image'].map(
        lambda x: resolve_path(x, csv_path, dataset_root)
    )
    frame['source_path_resolved'] = frame['effective_source_image'].map(
        lambda x: resolve_path(x, csv_path, dataset_root)
    )
    missing_panels = ~frame['panel_path_resolved'].map(Path.exists)
    missing_sources = ~frame['source_path_resolved'].map(Path.exists)
    print(f'[パス確認] パネル画像不足: {int(missing_panels.sum())}枚')
    print(f'[パス確認] 可視化元画像不足: {int(missing_sources.sum())}枚')
    return frame, source_column


def assign_rows_in_source(group: pd.DataFrame, ratio: float) -> pd.DataFrame:
    group = group.copy()
    heights = group.loc[group['height'] > 0, 'height'].dropna()
    tolerance = max(1.0, float(heights.median()) * ratio if not heights.empty else 1.0)
    members: list[list[int]] = []
    for index in group.sort_values('center_y').index:
        y = float(group.at[index, 'center_y'])
        if not members:
            members.append([index])
            continue
        centers = np.asarray([float(group.loc[m, 'center_y'].median()) for m in members])
        distances = np.abs(centers - y)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= tolerance:
            members[nearest].append(index)
        else:
            members.append([index])
    members.sort(key=lambda m: float(group.loc[m, 'center_y'].median()))
    group['row_id'] = -1
    group['row_center_y'] = np.nan
    group['row_y_tolerance'] = tolerance
    for row_id, indices in enumerate(members):
        group.loc[indices, 'row_id'] = row_id
        group.loc[indices, 'row_center_y'] = float(group.loc[indices, 'center_y'].median())
    group['row_id'] = group['row_id'].astype(int)
    return group


def assign_all_rows(frame: pd.DataFrame, ratio: float) -> pd.DataFrame:
    groups = [
        assign_rows_in_source(group, ratio)
        for _, group in frame.groupby('effective_source_image', sort=False)
    ]
    return pd.concat(groups).sort_index() if groups else frame.copy()


def add_neighbors(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for slot in NEIGHBOR_SLOTS:
        result[f'{slot}_panel_id'] = None
        result[f'{slot}_panel_image'] = None
    for _, group in result.groupby(['effective_source_image', 'row_id'], sort=False):
        indices = group.sort_values('center_x').index.tolist()
        for position, current in enumerate(indices):
            for slot, offset in {'left2': -2, 'left1': -1, 'right1': 1, 'right2': 2}.items():
                neighbor_position = position + offset
                if 0 <= neighbor_position < len(indices):
                    neighbor = indices[neighbor_position]
                    result.at[current, f'{slot}_panel_id'] = result.at[neighbor, 'panel_id']
                    result.at[current, f'{slot}_panel_image'] = result.at[neighbor, 'panel_image']
    return result


def row_colors(row_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    colors = {}
    for i, row_id in enumerate(row_ids):
        hsv = np.uint8([[[int(179 * i / max(len(row_ids), 1)), 220, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        colors[row_id] = tuple(int(v) for v in bgr)
    return colors


def draw_panel(
    image: np.ndarray, row: pd.Series, label: str, color: tuple[int, int, int]
) -> None:
    h, w = image.shape[:2]
    x = int(np.clip(round(float(row['center_x'])), 0, w - 1))
    y = int(np.clip(round(float(row['center_y'])), 0, h - 1))
    pw = row.get('width', np.nan)
    ph = row.get('height', np.nan)
    if pd.notna(pw) and pd.notna(ph):
        hw, hh = max(1, int(float(pw) / 2)), max(1, int(float(ph) / 2))
        cv2.rectangle(image, (max(0, x-hw), max(0, y-hh)),
                      (min(w-1, x+hw), min(h-1, y+hh)), color, 2)
    cv2.circle(image, (x, y), 3, color, -1)
    cv2.putText(image, label, (max(0, x-12), max(18, y-8)),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, (max(0, x-12), max(18, y-8)),
                cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)


def visualize_rows(frame: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = frame.groupby('effective_source_image', sort=False)
    for source_index, (_, group) in enumerate(tqdm(groups, desc='行グループ可視化'), 1):
        source_path = Path(group.iloc[0]['source_path_resolved'])
        image = imread_unicode(source_path)
        if image is None:
            print(f'[警告] 元画像を読めません: {source_path}')
            continue
        row_ids = sorted(group['row_id'].astype(int).unique().tolist())
        colors = row_colors(row_ids)
        for row_id, row_group in group.groupby('row_id', sort=True):
            previous = None
            for _, row in row_group.sort_values('center_x').iterrows():
                draw_panel(image, row, f'R{int(row_id)}', colors[int(row_id)])
                point = (int(row['center_x']), int(row['center_y']))
                if previous is not None:
                    cv2.line(image, previous, point, colors[int(row_id)], 1, cv2.LINE_AA)
                previous = point
        save = output_dir / f'{source_path.stem}_{source_index:04d}_rows.jpg'
        if not imwrite_unicode(save, image):
            print(f'[警告] 保存失敗: {save}')


def visualize_neighbors(frame: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_map = {str(row['panel_id']): row for _, row in frame.iterrows()}
    colors = {'T': (0, 0, 255), 'L2': (255, 255, 0), 'L1': (255, 128, 0),
              'R1': (0, 255, 0), 'R2': (0, 255, 255)}
    groups = frame.groupby('effective_source_image', sort=False)
    for source_index, (_, group) in enumerate(tqdm(groups, desc='左右近傍可視化'), 1):
        source_path = Path(group.iloc[0]['source_path_resolved'])
        original = imread_unicode(source_path)
        if original is None:
            print(f'[警告] 元画像を読めません: {source_path}')
            continue
        folder = output_dir / f'{source_path.stem}_{source_index:04d}'
        for _, target in group.iterrows():
            image = original.copy()
            slot_labels = {
                "left2": "L2",
                "left1": "L1",
                "right1": "R1",
                "right2": "R2",
            }

            targets = [
                ("T", target["panel_id"]),
            ] + [
                (
                    slot_labels[slot],
                    target[f"{slot}_panel_id"],
                )
                for slot in NEIGHBOR_SLOTS
            ]
            for label, panel_id in targets:
                if pd.isna(panel_id):
                    continue
                row = panel_map.get(str(panel_id))
                if row is not None:
                    draw_panel(image, row, label, colors[label])
            imwrite_unicode(folder / f'{target["panel_id"]}_neighbors.jpg', image)


def load_panel(path: Path) -> np.ndarray | None:
    image = imread_unicode(path)
    if image is None:
        return None
    return cv2.resize(image, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)


def unique_records(frame: pd.DataFrame) -> list[dict]:
    return frame[['panel_id', 'panel_path_resolved']].drop_duplicates('panel_id').to_dict('records')


def extract_pixel_features(
    frame: pd.DataFrame, device: torch.device, batch_size: int
) -> tuple[dict[str, torch.Tensor], list[str]]:
    records = unique_records(frame)
    features, failed = {}, []
    for start in tqdm(range(0, len(records), batch_size), desc='画素特徴抽出'):
        ids, arrays = [], []
        for record in records[start:start + batch_size]:
            panel_id = str(record['panel_id'])
            image = load_panel(Path(record['panel_path_resolved']))
            if image is None:
                failed.append(panel_id)
                continue
            # BGRではなくRGBへ統一し、ResNet/YOLOと色順を合わせる。
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            ids.append(panel_id)
            arrays.append(image.astype(np.float32).reshape(-1) / 255.0)
        if not arrays:
            continue
        tensor = torch.from_numpy(np.stack(arrays)).to(device, non_blocking=device.type == 'cuda')
        tensor = torch.nn.functional.normalize(tensor, p=2, dim=1, eps=1e-12).cpu()
        for panel_id, feature in zip(ids, tensor):
            features[panel_id] = feature.clone()
    return features, failed


class PanelDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform) -> None:
        self.records = unique_records(frame)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        panel_id = str(record['panel_id'])
        image = load_panel(Path(record['panel_path_resolved']))
        valid = image is not None
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) if valid else Image.new('RGB', TARGET_SIZE)
        return panel_id, self.transform(pil), valid


def extract_resnet_features(
    frame: pd.DataFrame, device: torch.device, batch_size: int, workers: int,
    no_pretrained: bool,
) -> tuple[dict[str, np.ndarray], list[str]]:
    weights = None if no_pretrained else ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])
    loader = DataLoader(PanelDataset(frame, transform), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == 'cuda')
    features, failed = {}, []
    with torch.inference_mode():
        for ids, images, valid in tqdm(loader, desc='ResNet18特徴抽出'):
            output = model(images.to(device, non_blocking=True))
            output = torch.nn.functional.normalize(output, p=2, dim=1).cpu().numpy()
            for panel_id, feature, ok in zip(ids, output, valid):
                if bool(ok):
                    features[str(panel_id)] = feature
                else:
                    failed.append(str(panel_id))
    return features, failed


def extract_yolo_features(
    frame: pd.DataFrame, model_path: Path, device: str | None, batch_size: int
) -> tuple[dict[str, np.ndarray], list[str]]:
    if not model_path.is_file():
        raise FileNotFoundError(f'YOLO分類モデルが見つかりません: {model_path}')
    model = YOLO(str(model_path))
    if model.task != 'classify':
        raise ValueError(f'画像分類YOLOではありません: task={model.task}')
    records = unique_records(frame)
    features, failed = {}, []
    for start in tqdm(range(0, len(records), batch_size), desc='YOLO分類特徴抽出'):
        ids, images = [], []
        for record in records[start:start + batch_size]:
            panel_id = str(record['panel_id'])
            image = load_panel(Path(record['panel_path_resolved']))
            if image is None:
                failed.append(panel_id)
                continue
            ids.append(panel_id)
            images.append(image)
        if not images:
            continue
        options = {'source': images, 'imgsz': 224, 'verbose': False}
        if device is not None:
            options['device'] = device
        embeddings = list(model.embed(**options))
        if len(embeddings) != len(ids):
            raise RuntimeError('YOLO特徴数と入力画像数が一致しません')
        for panel_id, embedding in zip(ids, embeddings):
            array = (embedding.detach().float().cpu().numpy()
                     if isinstance(embedding, torch.Tensor) else np.asarray(embedding, dtype=np.float32))
            array = array.reshape(-1)
            norm = float(np.linalg.norm(array))
            if norm <= 1e-12:
                failed.append(panel_id)
            else:
                features[panel_id] = (array / norm).astype(np.float32)
    return features, failed


def add_similarities(
    frame: pd.DataFrame, features: dict[str, torch.Tensor | np.ndarray],
    device: torch.device, batch_size: int,
) -> pd.DataFrame:
    result = frame.copy()
    for slot in NEIGHBOR_SLOTS:
        similarities = np.full(len(result), np.nan, dtype=np.float32)
        positions, current_values, neighbor_values = [], [], []
        for position, row in enumerate(result.itertuples(index=False)):
            neighbor_id = getattr(row, f'{slot}_panel_id')
            if pd.isna(neighbor_id):
                continue
            current = features.get(str(row.panel_id))
            neighbor = features.get(str(neighbor_id))
            if current is None or neighbor is None:
                continue
            positions.append(position)
            current_values.append(torch.as_tensor(current, dtype=torch.float32))
            neighbor_values.append(torch.as_tensor(neighbor, dtype=torch.float32))
        for start in range(0, len(positions), batch_size):
            end = start + batch_size
            a = torch.stack(current_values[start:end]).to(device)
            b = torch.stack(neighbor_values[start:end]).to(device)
            values = (a * b).sum(dim=1).clamp(-1, 1).cpu().numpy()
            similarities[positions[start:end]] = values
        result[f'{slot}_similarity'] = similarities

    columns = [f'{slot}_similarity' for slot in NEIGHBOR_SLOTS]
    result['valid_neighbor_count'] = result[columns].notna().sum(axis=1)
    result['max_neighbor_similarity'] = result[columns].max(axis=1, skipna=True)
    result['mean_neighbor_similarity'] = result[columns].mean(axis=1, skipna=True)
    result['min_neighbor_similarity'] = result[columns].min(axis=1, skipna=True)
    result['max_similarity_slot'] = None
    valid = result['valid_neighbor_count'] > 0
    result.loc[valid, 'max_similarity_slot'] = (
        result.loc[valid, columns].idxmax(axis=1).str.replace('_similarity', '', regex=False)
    )
    result['max_similarity_panel_id'] = result.apply(
        lambda row: row.get(f'{row["max_similarity_slot"]}_panel_id')
        if isinstance(row['max_similarity_slot'], str) else None,
        axis=1,
    )
    return result


def main() -> None:
    a = parse_args()
    validate_args(a)
    csv_path = a.csv.resolve()
    output = a.output.resolve() if a.output else csv_path.with_name('similarity_yolo.csv')
    dataset_root = a.dataset_root.resolve() if a.dataset_root else None
    device = resolve_device(a.device) if a.similarity_method in {'pixel', 'resnet18'} else torch.device('cpu')

    frame, source_column = load_metadata(csv_path, dataset_root, a.source_column)
    print(f'入力CSV: {csv_path}')
    print(f'出力CSV: {output}')
    print(f'パネル数: {len(frame)}')
    print(f'行判定・可視化用画像列: {source_column}')
    frame = add_neighbors(assign_all_rows(frame, a.row_y_tolerance_ratio))

    if a.visualize_rows:
        directory = a.visualize_rows_dir.resolve() if a.visualize_rows_dir else output.parent.parent / 'visualize' / 'visualize_rows'
        visualize_rows(frame, directory)
    if a.visualize_neighbors:
        directory = a.visualize_dir.resolve() if a.visualize_dir else output.parent.parent / 'visualize' / 'visualize_neighbors'
        visualize_neighbors(frame, directory)
    if a.visualize_only:
        print('可視化のみ完了しました')
        return

    started = time.perf_counter()
    if a.similarity_method == 'pixel':
        features, failed = extract_pixel_features(frame, device, a.batch_size)
    elif a.similarity_method == 'resnet18':
        features, failed = extract_resnet_features(
            frame, device, a.batch_size, a.workers, a.no_pretrained
        )
    else:
        features, failed = extract_yolo_features(
            frame, a.classify_model.resolve(), a.device, a.batch_size
        )
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    print(f'特徴抽出時間: {format_time(time.perf_counter() - started)}')
    print(f'特徴抽出成功: {len(features)}枚 / 失敗: {len(failed)}枚')

    started = time.perf_counter()
    result = add_similarities(frame, features, device, a.batch_size)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    print(f'類似度計算時間: {format_time(time.perf_counter() - started)}')

    result['similarity_method'] = a.similarity_method
    result['feature_dimension'] = len(next(iter(features.values()))) if features else 0
    result['visualization_source_column'] = source_column
    result.drop(columns=['panel_path_resolved', 'source_path_resolved'], inplace=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding='utf-8-sig')
    valid = int(result['max_neighbor_similarity'].notna().sum())
    print(f'処理完了: {len(result)}件、類似度計算済み: {valid}件')
    print(f'保存先: {output}')


if __name__ == '__main__':
    main()
