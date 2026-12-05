from __future__ import annotations

import json
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO


# =====================================================================
# 1. モデル定義（TwoStageFusionModel）
# =====================================================================

def get_device(device_arg: str | None = None) -> torch.device:
    if device_arg and device_arg != "auto":
        if device_arg.lower() == "cpu" or not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(f"cuda:{device_arg.split(',')[0].strip()}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_last_linear(module: nn.Module) -> tuple[str, nn.Linear]:
    found = [(name, layer) for name, layer in module.named_modules() if isinstance(layer, nn.Linear)]
    if not found:
        raise RuntimeError("YOLO分類モデル内に nn.Linear が見つかりません")
    return found[-1]


def replace_module(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


def resolve_pretrained_yolo_path(pretrained_name: str, cls_ckpt_path: Path) -> str:
    """
    学習時に記録された pretrained_model パスをアプリ実行環境から柔軟に解決する
    """
    raw = Path(pretrained_name)
    if raw.is_file():
        return str(raw)

    app_root = Path(__file__).resolve().parent.parent
    candidates = [
        cls_ckpt_path.parent / raw.name,
        app_root / raw.name,
        app_root / "data" / "model" / raw.name,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    return pretrained_name


class ImageFeatureExtractorHook(nn.Module):
    def __init__(self, image_model: nn.Module, target_linear: nn.Linear):
        super().__init__()
        self.image_model = image_model
        self.captured: torch.Tensor | None = None
        self.handle = target_linear.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self.captured = inputs[0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.captured = None
        _ = self.image_model(images)
        if self.captured is None:
            raise RuntimeError("分類Linear直前の画像特徴を取得できませんでした")
        return torch.flatten(self.captured, 1) if self.captured.ndim > 2 else self.captured


class TwoStageFusionModel(nn.Module):
    def __init__(self, pretrained_yolo: str, metadata_dim: int, num_classes: int, device: torch.device):
        super().__init__()
        image_model = YOLO(str(pretrained_yolo)).model.to(device)
        linear_name, old_linear = find_last_linear(image_model)
        self.image_feature_dim = old_linear.in_features
        self.linear_name = linear_name
        new_linear = nn.Linear(self.image_feature_dim, num_classes).to(device)
        nn.init.normal_(new_linear.weight, 0.0, 0.01)
        nn.init.zeros_(new_linear.bias)
        replace_module(image_model, linear_name, new_linear)
        _, target_linear = find_last_linear(image_model)

        self.extractor = ImageFeatureExtractorHook(image_model, target_linear)
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.image_feature_dim + 32, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def extract_image_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.extractor(images)

    def classify_features(self, image_features: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.cat([image_features, self.metadata_encoder(metadata)], dim=1))

    def forward(self, images: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.extract_image_features(images), metadata)


# =====================================================================
# 2. トラッキング・投票・推論データ構造
# =====================================================================

@dataclass
class TrackedPanel:
    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    cx: float
    cy: float
    width: int
    height: int
    det_conf: float
    crop_rgb: np.ndarray
    left_index: int | None = None
    right_index: int | None = None
    left_similarity: float = 0.0
    right_similarity: float = 0.0
    neighbor_values: dict[str, float] = field(default_factory=dict)


@dataclass
class VoteState:
    history: deque[tuple[str, float, int]] = field(default_factory=deque)
    total_counts: Counter = field(default_factory=Counter)
    total_scores: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    last_seen_frame: int = -1
    confirmed_label: str | None = None
    confirmed_frame: int | None = None
    confirmed_ratio: float = 0.0

    def add_batch(self, preds: list[tuple[str, float]], frame_index: int) -> None:
        if not preds:
            return
        for lbl, score in preds:
            self.history.append((lbl, score, frame_index))
            self.total_counts[lbl] += 1
            self.total_scores[lbl] += score
        self.last_seen_frame = frame_index

    @property
    def active_frames(self) -> int:
        return len({f for _, _, f in self.history}) if self.history else 0

    def count(self, label: str) -> int:
        return int(self.total_counts.get(label, 0))

    def winner(self) -> tuple[str | None, float, int]:
        n_votes = len(self.history)
        if not self.total_counts or n_votes == 0:
            return None, 0.0, 0
        lbl = max(self.total_counts, key=lambda x: (self.total_counts[x], self.total_scores[x], x))
        return lbl, self.total_counts[lbl] / n_votes, n_votes

    def update_confirmation(self, frame_index: int, anomaly_labels: set[str], threshold_count: int) -> None:
        if self.confirmed_label is not None:
            return
        n_frames = self.active_frames
        candidates = []
        for lbl in anomaly_labels:
            cnt = self.count(lbl)
            if n_frames >= threshold_count and cnt >= threshold_count:
                ratio = cnt / max(len(self.history), 1)
                candidates.append((-cnt, -ratio, lbl, ratio))
        if candidates:
            candidates.sort()
            _, _, selected_lbl, selected_ratio = candidates[0]
            self.confirmed_label = selected_lbl
            self.confirmed_frame = frame_index
            self.confirmed_ratio = float(selected_ratio)


@dataclass
class LoadedClassifier:
    model: TwoStageFusionModel
    labels: list[str]
    feature_columns: list[str]
    image_size: int
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray


def load_two_stage_checkpoint(ckpt_path: Path, device: torch.device) -> LoadedClassifier:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"分類モデルが見つかりません: {ckpt_path}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in ck:
        raise ValueError(f"TwoStageFusionModel形式のチェックポイントではありません: {ckpt_path}")

    scaler_info = ck.get("scaler")
    if scaler_info is None:
        scaler_json = ckpt_path.parent.parent / "feature_scaler.json"
        if scaler_json.is_file():
            scaler_info = json.loads(scaler_json.read_text(encoding="utf-8"))
        else:
            raise KeyError("チェックポイント内に scaler 情報が見つかりません。")

    cols = list(scaler_info["feature_columns"])
    mean = np.asarray(scaler_info["mean"], dtype=np.float32)
    scale = np.asarray(scaler_info["scale"], dtype=np.float32)
    scale = np.where(scale == 0, 1.0, scale)

    labels = list(ck["labels"])
    pretrained_raw = str(ck.get("pretrained_model", "yolo11n-cls.pt"))
    pretrained_resolved = resolve_pretrained_yolo_path(pretrained_raw, ckpt_path)
    img_size = int(ck.get("image_size", 224))
    fmt = str(ck.get("checkpoint_format", "two_stage"))

    if fmt != "two_stage":
        raise ValueError(f"未対応チェックポイント形式です: {fmt}")

    model = TwoStageFusionModel(pretrained_resolved, len(cols), len(labels), device).to(device)
    missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=False)
    missing = [k for k in missing if "target_linear" not in k]
    unexpected = [k for k in unexpected if "target_linear" not in k]
    if missing or unexpected:
        raise RuntimeError(f"モデル復元エラー: missing={missing}, unexpected={unexpected}")

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    return LoadedClassifier(model, labels, cols, img_size, mean, scale)


def extract_panels_from_frame(result, frame: np.ndarray, min_crop_size: int) -> list[TrackedPanel]:
    panels: list[TrackedPanel] = []
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return panels
    h, w = frame.shape[:2]
    xyxy = boxes.xyxy.detach().cpu().numpy()
    ids = boxes.id.detach().cpu().numpy().astype(int)
    confs = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.zeros(len(ids))
    for coords, tid, conf in zip(xyxy, ids, confs):
        x1, y1, x2, y2 = coords.astype(int)
        x1, y1 = int(np.clip(x1, 0, w - 1)), int(np.clip(y1, 0, h - 1))
        x2, y2 = int(np.clip(x2, x1 + 1, w)), int(np.clip(y2, y1 + 1, h))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or min(crop.shape[:2]) < min_crop_size:
            continue
        panels.append(
            TrackedPanel(
                track_id=int(tid),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                cx=(x1 + x2) / 2.0,
                cy=(y1 + y2) / 2.0,
                width=x2 - x1,
                height=y2 - y1,
                det_conf=float(conf),
                crop_rgb=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
            )
        )
    return panels


def assign_panel_neighbors(panels: list[TrackedPanel], mode: str, tolerance_mult: float) -> None:
    if not panels:
        return
    if mode == "global":
        groups = [sorted(range(len(panels)), key=lambda i: panels[i].cx)]
    else:
        tol = max(5.0, float(np.median([p.height for p in panels])) * tolerance_mult)
        groups: list[list[int]] = []
        means: list[float] = []
        for idx in sorted(range(len(panels)), key=lambda i: panels[i].cy):
            cands = [(abs(panels[idx].cy - m), ri) for ri, m in enumerate(means) if abs(panels[idx].cy - m) <= tol]
            if cands:
                _, ri = min(cands)
                groups[ri].append(idx)
                means[ri] = float(np.mean([panels[i].cy for i in groups[ri]]))
            else:
                groups.append([idx])
                means.append(panels[idx].cy)
        for g in groups:
            g.sort(key=lambda i: panels[i].cx)

    for g in groups:
        for pos, idx in enumerate(g):
            panels[idx].left_index = g[pos - 1] if pos > 0 else None
            panels[idx].right_index = g[pos + 1] if pos + 1 < len(g) else None


def get_panel_feature(name: str, panel: TrackedPanel, frame_w: int, frame_h: int) -> float:
    key = name.strip().lower()
    mapping = {
        "center_x": panel.cx,
        "center_y": panel.cy,
        "x": panel.cx,
        "y": panel.cy,
        "normalized_center_x": panel.cx / max(frame_w, 1),
        "normalized_center_y": panel.cy / max(frame_h, 1),
        "panel_width": float(panel.width),
        "panel_height": float(panel.height),
        "left_similarity": panel.left_similarity,
        "right_similarity": panel.right_similarity,
        "max_similarity": max(panel.left_similarity, panel.right_similarity),
        "max_neighbor_similarity": max(panel.left_similarity, panel.right_similarity),
    }
    if key not in mapping:
        raise KeyError(f"未対応の特徴量名です: {name!r}")
    return float(mapping[key])


def make_image_tensor_batch(panels: list[TrackedPanel], img_size: int, device: torch.device) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    tensors = []
    for p in panels:
        h, w = p.crop_rgb.shape[:2]
        interp = cv2.INTER_AREA if max(h, w) > img_size else cv2.INTER_LINEAR
        resized = cv2.resize(p.crop_rgb, (img_size, img_size), interpolation=interp)
        t = torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1))).float().div_(255.0)
        tensors.append((t - mean) / std)
    return torch.stack(tensors).to(device, non_blocking=True)


# =====================================================================
# 3. メイン動画作成関数（2パス推論・投票確定・遡及描画）
# =====================================================================

def analyze_video_with_config(
    input_video_path: str,
    output_video_path: str,
    config: dict[str, Any],
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[str, float, dict[str, Any]]:
    """
    2段階学習モデルを用いた動画解析・投票確定・遡及描画パイプライン
    """
    start_time = time.perf_counter()

    paths_cfg = config["paths"]
    inf_cfg = config["inference"]
    vote_cfg = config["voting"]
    drawing = config["drawing"]
    colors = {k: tuple(int(c) for c in v) for k, v in config["colors"].items()}

    det_path = Path(paths_cfg["det_model"])
    cls_path = Path(paths_cfg["cls_model"])
    if not det_path.is_file():
        raise FileNotFoundError(f"物体検出モデルが見つかりません: {det_path}")
    if not cls_path.is_file():
        raise FileNotFoundError(f"異常分類モデルが見つかりません: {cls_path}")

    device_pref = str(inf_cfg.get("device", "auto"))
    device = get_device(device_pref)
    device_text = "cpu" if device.type == "cpu" else str(device.index if device.index is not None else 0)

    classifier = load_two_stage_checkpoint(cls_path, device)
    detector = YOLO(str(det_path))

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise ValueError(f"動画が開けませんでした: {input_video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    classify_every = int(inf_cfg.get("classify_every", 3))
    batch_size = int(inf_cfg.get("batch", 64))
    stale_after = int(inf_cfg.get("stale_after_frames", 300))
    tracker = str(paths_cfg.get("tracker", "bytetrack.yaml"))

    min_conf = float(vote_cfg.get("min_vote_confidence", 0.7))
    compare_op = str(vote_cfg.get("compare_op", "gt")).lower()
    strict_th = bool(vote_cfg.get("strict_threshold", True))
    confirm_th = int(vote_cfg.get("confirm_threshold", 10))
    anomaly_labels = set(vote_cfg.get("anomaly_labels", ["cluster_disconnection", "hotspot", "crack"]))

    st_map: dict[int, VoteState] = {}
    archived_confirmed: dict[int, VoteState] = {}
    frame_boxes: list[list[tuple[int, int, int, int, int]]] = []

    # -----------------------------------------------------------------
    # Pass 1: 物体検出・トラッキング & 分類推論・投票
    # -----------------------------------------------------------------
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = detector.track(
                source=frame,
                persist=True,
                tracker=tracker,
                conf=float(inf_cfg.get("det_conf", 0.25)),
                iou=float(inf_cfg.get("det_iou", 0.45)),
                device=device_text,
                verbose=False,
            )
            panels = extract_panels_from_frame(results[0], frame, int(inf_cfg.get("min_crop_size", 10))) if results else []
            assign_panel_neighbors(panels, str(inf_cfg.get("neighbor_mode", "row")), float(inf_cfg.get("row_tolerance", 0.3)))
            frame_boxes.append([(p.track_id, p.x1, p.y1, p.x2, p.y2) for p in panels])

            if panels and (frame_idx % classify_every == 0):
                raw_meta = np.asarray(
                    [[get_panel_feature(c, p, width, height) for c in classifier.feature_columns] for p in panels],
                    dtype=np.float32,
                )
                meta_tensor = torch.from_numpy(
                    ((raw_meta - classifier.scaler_mean) / classifier.scaler_scale).astype(np.float32)
                ).to(device)

                probs_list: list[np.ndarray] = []
                with torch.inference_mode():
                    for start in range(0, len(panels), batch_size):
                        end = min(start + batch_size, len(panels))
                        img_batch = make_image_tensor_batch(panels[start:end], classifier.image_size, device)
                        feats = classifier.model.extract_image_features(img_batch)
                        logits = classifier.model.classify_features(feats, meta_tensor[start:end])
                        probs_list.append(torch.softmax(logits, 1).cpu().numpy())
                probs_all = np.concatenate(probs_list, axis=0)

                for p, prob_row in zip(panels, probs_all):
                    sorted_idx = np.argsort(prob_row)[::-1]
                    if compare_op == "gt":
                        preds = [
                            (classifier.labels[int(idx)], float(prob_row[idx]))
                            for idx in sorted_idx
                            if float(prob_row[idx]) > min_conf
                        ]
                    else:
                        preds = [
                            (classifier.labels[int(idx)], float(prob_row[idx]))
                            for idx in sorted_idx
                            if float(prob_row[idx]) >= min_conf
                        ]

                    if not preds and not strict_th:
                        top_i = int(sorted_idx[0])
                        preds = [(classifier.labels[top_i], float(prob_row[top_i]))]

                    st = st_map.setdefault(p.track_id, VoteState())
                    st.add_batch(preds, frame_idx)
                    st.update_confirmation(frame_idx, anomaly_labels, confirm_th)
                    if st.confirmed_label is not None:
                        archived_confirmed[p.track_id] = st

            if stale_after > 0:
                visible_ids = {p.track_id for p in panels}
                for tid in list(st_map):
                    if tid not in visible_ids and (frame_idx - st_map[tid].last_seen_frame) > stale_after:
                        if st_map[tid].confirmed_label is not None:
                            archived_confirmed[tid] = st_map[tid]
                        del st_map[tid]

            frame_idx += 1
            if progress_callback and (frame_idx % 10 == 0 or frame_idx == total_frames):
                progress_callback(frame_idx, max(total_frames, frame_idx), "Pass 1/2: 検出・分類推論")
    finally:
        cap.release()

    for tid, st in st_map.items():
        archived_confirmed[tid] = st

    # -----------------------------------------------------------------
    # Pass 2: 確定した異常ラベルを動画冒頭から遡及描画してMP4保存
    # -----------------------------------------------------------------
    out_path = Path(output_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*str(inf_cfg.get("codec", "mp4v")))

    cap_draw = cv2.VideoCapture(str(input_video_path))
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap_draw.release()
        raise RuntimeError(f"出力動画ファイルを開けません: {out_path}")

    try:
        for draw_idx in range(frame_idx):
            ok, frame = cap_draw.read()
            if not ok:
                break

            boxes_in_frame = frame_boxes[draw_idx]
            for tid, x1, y1, x2, y2 in boxes_in_frame:
                st = archived_confirmed.get(tid)
                if st is None:
                    continue

                if st.confirmed_label in anomaly_labels:
                    prefix = "confirmed_" if drawing.get("show_confirmed_prefix", False) else ""
                    disp_lbl = f"{prefix}{st.confirmed_label}"
                    color = colors.get(st.confirmed_label, (0, 0, 255))
                    ratio, vcnt = st.confirmed_ratio, len(st.history)
                else:
                    maj_lbl, ratio, vcnt = st.winner()
                    if maj_lbl is None:
                        if not drawing.get("show_collecting_panel", False):
                            continue
                        disp_lbl = "collecting"
                        color = (0, 255, 255)
                    else:
                        disp_lbl = maj_lbl
                        color = colors.get(maj_lbl, (0, 255, 0))

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, int(drawing.get("line_width", 2)))
                text_parts = []
                if drawing.get("show_id", False):
                    text_parts.append(f"ID:{tid}")
                if drawing.get("show_majority_label", False):
                    text_parts.append(disp_lbl)
                if drawing.get("show_vote_ratio", False):
                    text_parts.append(f"{ratio:.2f}({vcnt})")

                if text_parts:
                    txt = " ".join(text_parts)
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    sc = float(drawing.get("font_scale", 0.35))
                    th = int(drawing.get("font_thickness", 1))
                    (tw, th_px), base_px = cv2.getTextSize(txt, font, sc, th)
                    tx, ty = x1, max(th_px + 4, y1 - 3)
                    if drawing.get("show_text_background", True):
                        cv2.rectangle(
                            frame,
                            (tx, ty - th_px - 4),
                            (min(width - 1, tx + tw + 4), ty + base_px),
                            (0, 0, 0),
                            -1,
                        )
                    cv2.putText(frame, txt, (tx + 2, ty - 2), font, sc, color, th, cv2.LINE_AA)

            writer.write(frame)
            if progress_callback and ((draw_idx + 1) % 15 == 0 or (draw_idx + 1) == frame_idx):
                progress_callback(draw_idx + 1, frame_idx, "Pass 2/2: 遡及描画・動画書き出し")
    finally:
        cap_draw.release()
        writer.release()

    elapsed_time = time.perf_counter() - start_time

    confirmed_counts = Counter(
        st.confirmed_label for st in archived_confirmed.values() if st.confirmed_label in anomaly_labels
    )
    summary = {
        "total_tracked_panels": len(archived_confirmed),
        "total_confirmed_anomalies": sum(confirmed_counts.values()),
        "confirmed_by_class": dict(confirmed_counts),
    }

    return str(out_path), elapsed_time, summary