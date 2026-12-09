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
# 1. モデル定義・ラベル正規化（TwoStageFusionModel / 標準YOLO分類モデル両対応）
# =====================================================================

def normalize_cls_label(label: str) -> str:
    """
    分類モデルのクラス名とアプリ設定ラベルの表記ゆれを統一する
    例: 'cluster' -> 'cluster_disconnection', 'hot' -> 'hotspot'
    """
    key = str(label).strip().lower().replace(" ", "_")
    aliases = {
        "cluster": "cluster_disconnection",
        "cluster_disconnection": "cluster_disconnection",
        "hot": "hotspot",
        "hot_spot": "hotspot",
        "hotspot": "hotspot",
        "crack": "crack",
        "normal": "normal",
    }
    return aliases.get(key, key)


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
        self.metadata_dim = metadata_dim
        new_linear = nn.Linear(self.image_feature_dim, num_classes).to(device)
        nn.init.normal_(new_linear.weight, 0.0, 0.01)
        nn.init.zeros_(new_linear.bias)
        replace_module(image_model, linear_name, new_linear)
        _, target_linear = find_last_linear(image_model)

        self.extractor = ImageFeatureExtractorHook(image_model, target_linear)
        if metadata_dim > 0:
            self.metadata_encoder = nn.Sequential(
                nn.Linear(metadata_dim, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(32, 32),
                nn.ReLU(inplace=True),
            )
            classifier_in_dim = self.image_feature_dim + 32
        else:
            self.metadata_encoder = None
            classifier_in_dim = self.image_feature_dim

        self.classifier = nn.Sequential(
            nn.Linear(classifier_in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def extract_image_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.extractor(images)

    def classify_features(self, image_features: torch.Tensor, metadata: torch.Tensor | None = None) -> torch.Tensor:
        if self.metadata_encoder is not None:
            if metadata is None:
                raise ValueError("metadata_dim > 0 のモデルには metadata テンソルが必要です。")
            fused = torch.cat([image_features, self.metadata_encoder(metadata)], dim=1)
        else:
            fused = image_features
        return self.classifier(fused)

    def forward(self, images: torch.Tensor, metadata: torch.Tensor | None = None) -> torch.Tensor:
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
    crop_bgr: np.ndarray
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
    last_prediction: tuple[str, float] | None = None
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
        self.last_prediction = max(preds, key=lambda x: x[1])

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
class FrameDrawSnapshot:
    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    state: VoteState | None
    snap_label: str | None
    snap_ratio: float
    snap_votes: int
    snap_is_collecting: bool
    snap_now_pred: tuple[str, float] | None


@dataclass
class LoadedClassifier:
    model_type: str  # "two_stage" | "image_only"
    use_metadata: bool
    labels: list[str]
    image_size: int
    two_stage_model: TwoStageFusionModel | None = None
    yolo_cls_model: YOLO | None = None
    feature_columns: list[str] = field(default_factory=list)
    scaler_mean: np.ndarray | None = None
    scaler_scale: np.ndarray | None = None


def _load_image_only_yolo_classifier(ckpt_path: Path) -> LoadedClassifier:
    yolo_cls = YOLO(str(ckpt_path), task="classify")
    if getattr(yolo_cls, "task", None) != "classify":
        raise ValueError(f"指定されたモデルは分類モデル(classify)ではありません: {ckpt_path} (task={yolo_cls.task})")

    names_dict = yolo_cls.names
    if not isinstance(names_dict, dict) or not names_dict:
        raise ValueError(f"分類モデルのクラス名を取得できませんでした: {ckpt_path}")

    labels = [normalize_cls_label(names_dict[i]) for i in sorted(names_dict.keys())]

    img_size = 224
    overrides = getattr(yolo_cls, "overrides", None)
    if isinstance(overrides, dict) and overrides.get("imgsz"):
        raw_sz = overrides["imgsz"]
        img_size = int(raw_sz[0] if isinstance(raw_sz, (list, tuple)) else raw_sz)

    return LoadedClassifier(
        model_type="image_only",
        use_metadata=False,
        labels=labels,
        image_size=img_size,
        yolo_cls_model=yolo_cls,
    )


def _load_two_stage_checkpoint(ckpt_path: Path, ck: dict[str, Any], device: torch.device) -> LoadedClassifier:
    scaler_info = ck.get("scaler")
    if scaler_info is None:
        scaler_json = ckpt_path.parent.parent / "feature_scaler.json"
        if scaler_json.is_file():
            scaler_info = json.loads(scaler_json.read_text(encoding="utf-8"))

    if scaler_info is not None and scaler_info.get("feature_columns"):
        cols = list(scaler_info["feature_columns"])
        mean = np.asarray(scaler_info["mean"], dtype=np.float32)
        scale = np.asarray(scaler_info["scale"], dtype=np.float32)
        scale = np.where(scale == 0, 1.0, scale)
        use_metadata = len(cols) > 0
    else:
        cols = []
        mean = None
        scale = None
        use_metadata = False

    labels = [normalize_cls_label(lbl) for lbl in ck["labels"]]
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

    return LoadedClassifier(
        model_type="two_stage" if use_metadata else "image_only",
        use_metadata=use_metadata,
        labels=labels,
        image_size=img_size,
        two_stage_model=model,
        feature_columns=cols,
        scaler_mean=mean,
        scaler_scale=scale,
    )


def load_classifier(ckpt_path: Path, device: torch.device, model_type_pref: str = "auto") -> LoadedClassifier:
    """
    特徴量あり(TwoStageFusionModel) と 特徴量なし(標準YOLO分類モデル) の両方を自動判別または指定でロードする
    """
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"分類モデルが見つかりません: {ckpt_path}")

    pref = (model_type_pref or "auto").strip().lower()
    if pref == "image_only":
        return _load_image_only_yolo_classifier(ckpt_path)

    if ckpt_path.suffix.lower() != ".pt":
        if pref == "two_stage":
            raise ValueError(f"two_stage 形式は .pt チェックポイントのみ対応しています: {ckpt_path}")
        return _load_image_only_yolo_classifier(ckpt_path)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    is_two_stage_ckpt = (
        isinstance(ck, dict)
        and "model_state_dict" in ck
        and str(ck.get("checkpoint_format", "two_stage")) == "two_stage"
    )

    if pref == "two_stage":
        if not is_two_stage_ckpt:
            raise ValueError(f"TwoStageFusionModel形式のチェックポイントではありません: {ckpt_path}")
        return _load_two_stage_checkpoint(ckpt_path, ck, device)

    if is_two_stage_ckpt:
        return _load_two_stage_checkpoint(ckpt_path, ck, device)
    return _load_image_only_yolo_classifier(ckpt_path)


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
        crop_copy = np.ascontiguousarray(crop)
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
                crop_bgr=crop_copy,
                crop_rgb=cv2.cvtColor(crop_copy, cv2.COLOR_BGR2RGB),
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


def predict_panel_probabilities(
    classifier: LoadedClassifier,
    panels: list[TrackedPanel],
    frame_width: int,
    frame_height: int,
    batch_size: int,
    device: torch.device,
    device_text: str,
) -> np.ndarray:
    """
    モデル種別に応じて各パネルのクラス予測確率 (N, num_classes) を返す
    """
    if classifier.two_stage_model is not None:
        meta_tensor: torch.Tensor | None = None
        if classifier.use_metadata:
            assert classifier.scaler_mean is not None and classifier.scaler_scale is not None
            raw_meta = np.asarray(
                [[get_panel_feature(c, p, frame_width, frame_height) for c in classifier.feature_columns] for p in panels],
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
                feats = classifier.two_stage_model.extract_image_features(img_batch)
                meta_slice = meta_tensor[start:end] if meta_tensor is not None else None
                logits = classifier.two_stage_model.classify_features(feats, meta_slice)
                probs_list.append(torch.softmax(logits, 1).cpu().numpy())
        return np.concatenate(probs_list, axis=0)

    if classifier.yolo_cls_model is not None:
        probs_list = []
        with torch.inference_mode():
            for start in range(0, len(panels), batch_size):
                end = min(start + batch_size, len(panels))
                crops_bgr = [p.crop_bgr for p in panels[start:end]]
                cls_results = classifier.yolo_cls_model.predict(
                    source=crops_bgr,
                    batch=len(crops_bgr),
                    imgsz=classifier.image_size,
                    device=device_text,
                    verbose=False,
                )
                for res in cls_results:
                    if res.probs is None:
                        raise RuntimeError("YOLO分類モデルから確率出力(probs)を取得できませんでした。")
                    probs_list.append(res.probs.data.detach().cpu().numpy())
        return np.asarray(probs_list, dtype=np.float32)

    raise RuntimeError("分類モデルが正しく初期化されていません。")


# =====================================================================
# 3. 共通フレームオーバーレイ描画関数（アプリ表示・動画書き出し共用）
# =====================================================================

def render_frame_overlays(
    frame: np.ndarray,
    frame_idx: int,
    analysis_data: dict[str, Any] | None,
    config: dict[str, Any],
) -> np.ndarray:
    """
    指定フレームのBGR画像に対し、保存済み解析結果(analysis_data)と描画設定(config)に基づいて
    バウンディングボックス・ID・ラベルを描画して返す。
    """
    if analysis_data is None:
        return frame

    frames_list = analysis_data.get("frames")
    if not frames_list or frame_idx < 0 or frame_idx >= len(frames_list):
        return frame

    snaps = frames_list[frame_idx]
    if not snaps:
        return frame

    tracks_dict: dict[str, Any] = analysis_data.get("tracks", {})
    vote_cfg = config.get("voting", {})
    drawing = config.get("drawing", {})
    colors = {normalize_cls_label(k): tuple(int(c) for c in v) for k, v in config.get("colors", {}).items()}
    visible_classes = {
        normalize_cls_label(k): bool(v)
        for k, v in drawing.get("visible_classes", {}).items()
    }
    anomaly_labels = {
        normalize_cls_label(lbl)
        for lbl in vote_cfg.get("anomaly_labels", ["cluster_disconnection", "hotspot", "crack"])
    }

    retroactive_anomaly = bool(drawing.get("retroactive_anomaly", True))
    show_collecting = bool(drawing.get("show_collecting_panel", False))
    show_box = bool(drawing.get("show_box", True))
    show_id = bool(drawing.get("show_id", True))
    show_majority_label = bool(drawing.get("show_majority_label", True))
    show_vote_ratio = bool(drawing.get("show_vote_ratio", False))
    show_current_pred = bool(drawing.get("show_current_prediction", False))
    show_confirmed_prefix = bool(drawing.get("show_confirmed_prefix", False))
    show_text_bg = bool(drawing.get("show_text_background", True))
    line_width = int(drawing.get("line_width", 2))
    font_scale = float(drawing.get("font_scale", 0.35))
    font_thickness = int(drawing.get("font_thickness", 1))

    out = frame.copy()
    height, width = out.shape[:2]

    for snap in snaps:
        tid = int(snap["track_id"])
        tinfo = tracks_dict.get(str(tid))
        confirmed_label = tinfo.get("confirmed_label") if tinfo else None
        confirmed_frame = tinfo.get("confirmed_frame") if tinfo else None
        confirmed_ratio = float(tinfo.get("confirmed_ratio", 0.0)) if tinfo else 0.0
        total_votes = int(tinfo.get("total_votes", snap.get("snap_votes", 0))) if tinfo else int(snap.get("snap_votes", 0))

        is_confirmed_anomaly = (
            confirmed_label is not None
            and normalize_cls_label(confirmed_label) in anomaly_labels
        )
        apply_confirmed = is_confirmed_anomaly and (
            retroactive_anomaly
            or (confirmed_frame is not None and frame_idx >= int(confirmed_frame))
        )

        if apply_confirmed:
            class_key = normalize_cls_label(str(confirmed_label))
            prefix = "confirmed_" if show_confirmed_prefix else ""
            disp_lbl = f"{prefix}{class_key}"
            color = colors.get(class_key, (0, 0, 255))
            ratio, vcnt = confirmed_ratio, total_votes
        else:
            snap_is_collecting = bool(snap.get("snap_is_collecting", True))
            snap_label = snap.get("snap_label")
            if snap_is_collecting or snap_label is None:
                if not show_collecting:
                    continue
                class_key = "collecting"
                disp_lbl = "collecting"
                color = (0, 255, 255)
                ratio, vcnt = 0.0, int(snap.get("snap_votes", 0))
            else:
                class_key = normalize_cls_label(str(snap_label))
                disp_lbl = class_key
                color = colors.get(class_key, (0, 255, 0))
                ratio, vcnt = float(snap.get("snap_ratio", 0.0)), int(snap.get("snap_votes", 0))

        if class_key != "collecting" and not visible_classes.get(class_key, True):
            continue

        x1, y1, x2, y2 = int(snap["x1"]), int(snap["y1"]), int(snap["x2"]), int(snap["y2"])

        if show_box:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, line_width)

        text_parts = []
        if show_id:
            text_parts.append(f"ID:{tid}")
        if show_majority_label:
            text_parts.append(disp_lbl)
        if show_vote_ratio:
            text_parts.append(f"{ratio:.2f}({vcnt})")
        now_pred = snap.get("snap_now_pred")
        if show_current_pred and now_pred is not None and len(now_pred) >= 2:
            text_parts.append(f"now:{now_pred[0]}:{float(now_pred[1]):.2f}")

        if text_parts:
            txt = " ".join(text_parts)
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th_px), base_px = cv2.getTextSize(txt, font, font_scale, font_thickness)
            tx, ty = x1, max(th_px + 4, y1 - 3)
            if show_text_bg:
                cv2.rectangle(
                    out,
                    (tx, ty - th_px - 4),
                    (min(width - 1, tx + tw + 4), ty + base_px),
                    (0, 0, 0),
                    -1,
                )
            cv2.putText(out, txt, (tx + 2, ty - 2), font, font_scale, color, font_thickness, cv2.LINE_AA)

    return out


# =====================================================================
# 4. 解析専用パイプライン（動画ファイルは作成せずJSONとしてプロジェクト保存）
# =====================================================================

def run_video_analysis(
    input_video_path: str,
    analysis_json_path: str,
    config: dict[str, Any],
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[dict[str, Any], float]:
    """
    動画に対して検出・トラッキング・異常分類・投票確定を実行し、
    MP4動画ではなく解析結果データ(analysis_results.json)を保存する。
    """
    start_time = time.perf_counter()

    paths_cfg = config["paths"]
    inf_cfg = config["inference"]
    vote_cfg = config["voting"]

    det_path = Path(paths_cfg["det_model"])
    cls_path = Path(paths_cfg["cls_model"])
    cls_model_type = str(paths_cfg.get("cls_model_type", "auto"))

    if not det_path.is_file():
        raise FileNotFoundError(f"物体検出モデルが見つかりません: {det_path}")
    if not cls_path.is_file():
        raise FileNotFoundError(f"異常分類モデルが見つかりません: {cls_path}")

    device_pref = str(inf_cfg.get("device", "auto"))
    device = get_device(device_pref)
    device_text = "cpu" if device.type == "cpu" else str(device.index if device.index is not None else 0)

    classifier = load_classifier(cls_path, device, model_type_pref=cls_model_type)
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
    anomaly_labels = {
        normalize_cls_label(lbl)
        for lbl in vote_cfg.get("anomaly_labels", ["cluster_disconnection", "hotspot", "crack"])
    }

    st_map: dict[int, VoteState] = {}
    all_states: dict[int, VoteState] = {}
    track_first_frame: dict[int, int] = {}
    track_last_frame: dict[int, int] = {}
    serialized_frames: list[list[dict[str, Any]]] = []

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
            if classifier.use_metadata:
                assign_panel_neighbors(
                    panels,
                    str(inf_cfg.get("neighbor_mode", "row")),
                    float(inf_cfg.get("row_tolerance", 0.3)),
                )

            if panels and (frame_idx % classify_every == 0):
                probs_all = predict_panel_probabilities(
                    classifier=classifier,
                    panels=panels,
                    frame_width=width,
                    frame_height=height,
                    batch_size=batch_size,
                    device=device,
                    device_text=device_text,
                )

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
                    all_states[p.track_id] = st
                    st.add_batch(preds, frame_idx)
                    st.update_confirmation(frame_idx, anomaly_labels, confirm_th)

            frame_items: list[dict[str, Any]] = []
            for p in panels:
                if p.track_id not in track_first_frame:
                    track_first_frame[p.track_id] = frame_idx
                track_last_frame[p.track_id] = frame_idx

                st = st_map.get(p.track_id)
                if st is None:
                    frame_items.append({
                        "track_id": int(p.track_id),
                        "x1": int(p.x1),
                        "y1": int(p.y1),
                        "x2": int(p.x2),
                        "y2": int(p.y2),
                        "cx": round(float(p.cx), 2),
                        "cy": round(float(p.cy), 2),
                        "snap_label": None,
                        "snap_ratio": 0.0,
                        "snap_votes": 0,
                        "snap_is_collecting": True,
                        "snap_now_pred": None,
                    })
                else:
                    maj_lbl, ratio, vcnt = st.winner()
                    frame_items.append({
                        "track_id": int(p.track_id),
                        "x1": int(p.x1),
                        "y1": int(p.y1),
                        "x2": int(p.x2),
                        "y2": int(p.y2),
                        "cx": round(float(p.cx), 2),
                        "cy": round(float(p.cy), 2),
                        "snap_label": maj_lbl,
                        "snap_ratio": round(float(ratio), 4),
                        "snap_votes": int(vcnt),
                        "snap_is_collecting": (maj_lbl is None),
                        "snap_now_pred": [st.last_prediction[0], round(float(st.last_prediction[1]), 4)]
                        if st.last_prediction is not None
                        else None,
                    })
            serialized_frames.append(frame_items)

            if stale_after > 0:
                visible_ids = {p.track_id for p in panels}
                for tid in list(st_map):
                    if tid not in visible_ids and (frame_idx - st_map[tid].last_seen_frame) > stale_after:
                        all_states[tid] = st_map[tid]
                        del st_map[tid]

            frame_idx += 1
            if progress_callback and (frame_idx % 10 == 0 or frame_idx == total_frames):
                progress_callback(frame_idx, max(total_frames, frame_idx), "異常検知・分類推論")
    finally:
        cap.release()

    for tid, st in st_map.items():
        all_states[tid] = st

    all_track_ids = sorted(set(all_states.keys()) | set(track_first_frame.keys()))
    tracks_payload: dict[str, Any] = {}
    for tid in all_track_ids:
        st = all_states.get(tid)
        if st is not None:
            w_lbl, w_ratio, w_votes = st.winner()
            tracks_payload[str(tid)] = {
                "track_id": int(tid),
                "confirmed_label": st.confirmed_label,
                "confirmed_frame": st.confirmed_frame,
                "confirmed_ratio": round(float(st.confirmed_ratio), 4),
                "winner_label": w_lbl,
                "winner_ratio": round(float(w_ratio), 4),
                "total_votes": int(w_votes),
                "first_frame": int(track_first_frame.get(tid, 0)),
                "last_frame": int(track_last_frame.get(tid, 0)),
            }
        else:
            tracks_payload[str(tid)] = {
                "track_id": int(tid),
                "confirmed_label": None,
                "confirmed_frame": None,
                "confirmed_ratio": 0.0,
                "winner_label": None,
                "winner_ratio": 0.0,
                "total_votes": 0,
                "first_frame": int(track_first_frame.get(tid, 0)),
                "last_frame": int(track_last_frame.get(tid, 0)),
            }

    confirmed_counts = Counter(
        st.confirmed_label for st in all_states.values() if st.confirmed_label in anomaly_labels
    )
    summary = {
        "cls_model_type": classifier.model_type,
        "cls_labels": classifier.labels,
        "total_tracked_panels": len(all_track_ids),
        "total_confirmed_anomalies": sum(confirmed_counts.values()),
        "confirmed_by_class": dict(confirmed_counts),
    }

    analysis_data: dict[str, Any] = {
        "version": 1,
        "video_path": str(input_video_path),
        "video_meta": {
            "fps": fps,
            "width": width,
            "height": height,
            "total_frames": frame_idx,
        },
        "summary": summary,
        "tracks": tracks_payload,
        "frames": serialized_frames,
    }

    json_out = Path(analysis_json_path)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(analysis_data, ensure_ascii=False), encoding="utf-8")

    elapsed_time = time.perf_counter() - start_time
    return analysis_data, elapsed_time


# =====================================================================
# 5. エクスポート用動画書き出し（保存済み解析結果から高速レンダリング）
# =====================================================================

def export_annotated_video(
    input_video_path: str,
    output_video_path: str,
    analysis_data: dict[str, Any] | None,
    config: dict[str, Any],
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[str, float]:
    """
    保存済みの解析結果(analysis_data)を用いて、枠・ラベル重畳済みのMP4動画を書き出す。
    出力ボタン押下時に呼び出される。
    """
    start_time = time.perf_counter()
    inf_cfg = config.get("inference", {})

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise ValueError(f"動画が開けませんでした: {input_video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = Path(output_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*str(inf_cfg.get("codec", "mp4v")))

    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"出力動画ファイルを開けません: {out_path}")

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rendered = render_frame_overlays(frame, frame_idx, analysis_data, config)
            writer.write(rendered)
            frame_idx += 1
            if progress_callback and (frame_idx % 15 == 0 or frame_idx == total_frames):
                progress_callback(frame_idx, max(total_frames, frame_idx), "動画書き出し")
    finally:
        cap.release()
        writer.release()

    elapsed_time = time.perf_counter() - start_time
    return str(out_path), elapsed_time


def analyze_video_with_config(
    input_video_path: str,
    output_video_path: str,
    config: dict[str, Any],
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[str, float, dict[str, Any]]:
    """
    後方互換用ラッパー: 解析＋動画書き出しを一括実行する
    """
    temp_json = str(Path(output_video_path).with_suffix(".analysis.json"))
    analysis_data, t1 = run_video_analysis(
        input_video_path=input_video_path,
        analysis_json_path=temp_json,
        config=config,
        progress_callback=progress_callback,
    )
    out_path, t2 = export_annotated_video(
        input_video_path=input_video_path,
        output_video_path=output_video_path,
        analysis_data=analysis_data,
        config=config,
        progress_callback=progress_callback,
    )
    return out_path, t1 + t2, analysis_data["summary"]
