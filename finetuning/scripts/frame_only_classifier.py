#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""各フレームの検出パネルへ分類モデルを1回だけ適用して動画を作成する。

このスクリプトでは次を使用しない。
- トラッキングID
- 分類履歴
- 多数決
- 異常確定・判定固定

検出、隣接パネル特徴量の計算、融合分類モデルの読み込みには
同じフォルダの tracker_majority.py を利用する。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import torch
from ultralytics import YOLO

from tracker_majority import (
    LoadedModel,
    Panel,
    assign_neighbors,
    compute_similarities,
    load_model,
    load_similarity,
    open_writer,
    panels_from_track_result,
    parse_color,
    parse_models,
    predict,
    resolve_path,
    safe_name,
    torch_device,
    write_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="トラッキング・時系列多数決なしのフレーム単位パネル分類"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--video", type=Path, action="append", help="JSONのvideosを上書き。複数指定可")
    parser.add_argument("--model", action="append", help="使用する分類モデル名。複数指定可")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_config(data: dict[str, Any]) -> None:
    runtime = data.get("runtime", {})
    drawing = data.get("drawing", {})

    if int(runtime.get("classify_every", 1)) < 1:
        raise ValueError("runtime.classify_everyは1以上です")
    if int(runtime.get("batch", 64)) < 1:
        raise ValueError("runtime.batchは1以上です")
    if float(drawing.get("min_class_confidence", 0.0)) < 0.0 or float(
        drawing.get("min_class_confidence", 0.0)
    ) > 1.0:
        raise ValueError("drawing.min_class_confidenceは0から1です")


def current_decision(
    label: str,
    confidence: float,
    model: LoadedModel,
    drawing: dict[str, Any],
) -> tuple[str, tuple[int, int, int], bool]:
    threshold = float(drawing.get("min_class_confidence", 0.0))
    if confidence < threshold:
        if not drawing.get("show_low_confidence_panel", True):
            return "", (0, 0, 0), False
        return (
            str(drawing.get("low_confidence_label", "uncertain")),
            parse_color(drawing.get("low_confidence_color"), (0, 255, 255)),
            True,
        )

    display_labels = drawing.get("display_labels", {})
    display_label = str(display_labels.get(label, label))
    color = model.colors.get(label, (255, 255, 255))
    return display_label, color, True


def draw_current_predictions(
    frame,
    panels: list[Panel],
    predictions,
    model: LoadedModel,
    drawing: dict[str, Any],
):
    output = frame.copy()
    line_width = int(drawing.get("line_width", 2))
    font_scale = float(drawing.get("font_scale", 0.45))
    font_thickness = int(drawing.get("font_thickness", 1))
    show_background = bool(drawing.get("show_text_background", True))
    background = parse_color(drawing.get("text_background_color"), (0, 0, 0))

    for panel, panel_preds in zip(panels, predictions):
        if not panel_preds:
            continue
        prediction = panel_preds[0]
        display_label, color, visible = current_decision(
            prediction.label, prediction.confidence, model, drawing
        )
        if not visible:
            continue

        cv2.rectangle(
            output,
            (panel.x1, panel.y1),
            (panel.x2, panel.y2),
            color,
            line_width,
        )

        parts: list[str] = []
        if drawing.get("show_detection_index", False):
            parts.append(f"det:{panels.index(panel)}")
        if drawing.get("show_label", True):
            parts.append(display_label)
        if drawing.get("show_confidence", True):
            parts.append(f"conf:{prediction.confidence:.2f}")

        text = " ".join(parts)
        if not text:
            continue

        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
        tx = panel.x1
        ty = max(th + 5, panel.y1 - 4)
        if show_background:
            cv2.rectangle(
                output,
                (tx, ty - th - 5),
                (min(output.shape[1] - 1, tx + tw + 5), ty + baseline),
                background,
                -1,
            )
        cv2.putText(
            output,
            text,
            (tx + 2, ty - 2),
            font,
            font_scale,
            color,
            font_thickness,
            cv2.LINE_AA,
        )

    return output


def process_video(
    video: Path,
    output_root: Path,
    detector_path: Path,
    models: list[LoadedModel],
    similarity_extractor,
    config: dict[str, Any],
    device: torch.device,
    device_text: str,
) -> None:
    runtime = config.get("runtime", {})
    drawing = config.get("drawing", {})
    batch = int(runtime.get("batch", 64))
    classify_every = int(runtime.get("classify_every", 1))
    codec = str(runtime.get("codec", "mp4v"))
    max_frames = int(runtime.get("max_frames", 0))

    output_dir = output_root / safe_name(video.stem)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"動画情報が不正です: {video}")

    detector = YOLO(str(detector_path))
    writers = {
        model.config.name: open_writer(
            output_dir / f"{model.config.name}_frame_only.mp4",
            codec,
            fps,
            (width, height),
        )
        for model in models
    }

    similarity_size = int(
        config.get("similarity", {}).get("image_size", models[0].image_size)
    )
    rows: list[dict[str, Any]] = []
    frame_index = 0
    last_rendered = {model.config.name: None for model in models}
    start_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames > 0 and frame_index >= max_frames):
                break

            should_classify = frame_index % classify_every == 0
            if should_classify:
                # track()は使わず、各フレームを独立にpredict()する。
                results = detector.predict(
                    source=frame,
                    conf=float(runtime.get("det_conf", 0.25)),
                    iou=float(runtime.get("det_iou", 0.45)),
                    device=device_text,
                    verbose=False,
                )
                panels = (
                    panels_from_track_result_without_ids(
                        results[0], frame, int(runtime.get("min_crop_size", 10))
                    )
                    if results
                    else []
                )
                assign_neighbors(
                    panels,
                    str(runtime.get("neighbor_mode", "row")),
                    float(runtime.get("row_tolerance", 0.65)),
                )

                if panels and similarity_extractor is not None:
                    compute_similarities(
                        similarity_extractor,
                        panels,
                        batch,
                        device,
                        similarity_size,
                        float(runtime.get("no_neighbor_value", 0.0)),
                    )

                for model in models:
                    predictions = predict(
                        model,
                        panels,
                        width,
                        height,
                        batch,
                        device,
                        anomaly_min_confidence=0.0,
                        vote_selection_mode="top1_anomaly_threshold",
                    )
                    rendered = draw_current_predictions(
                        frame, panels, predictions, model, drawing
                    )
                    last_rendered[model.config.name] = rendered

                    for detection_index, (panel, panel_preds) in enumerate(
                        zip(panels, predictions)
                    ):
                        prediction = panel_preds[0]
                        display_label, color, visible = current_decision(
                            prediction.label,
                            prediction.confidence,
                            model,
                            drawing,
                        )
                        rows.append(
                            {
                                "video": str(video),
                                "frame_index": frame_index,
                                "timestamp_sec": frame_index / fps,
                                "model": model.config.name,
                                "detection_index": detection_index,
                                "predicted_label": prediction.label,
                                "confidence": prediction.confidence,
                                "display_label": display_label,
                                "visible": visible,
                                "display_color_b": color[0] if visible else "",
                                "display_color_g": color[1] if visible else "",
                                "display_color_r": color[2] if visible else "",
                                "x1": panel.x1,
                                "y1": panel.y1,
                                "x2": panel.x2,
                                "y2": panel.y2,
                                "center_x": panel.cx,
                                "center_y": panel.cy,
                                "det_confidence": panel.det_conf,
                                "left_similarity": panel.left_similarity,
                                "right_similarity": panel.right_similarity,
                            }
                        )
            else:
                # 分類を間引いたフレームでは元画像を出力する。
                # 前回の枠を再利用すると現在位置とずれるため、追跡なしモードでは再利用しない。
                for model in models:
                    last_rendered[model.config.name] = frame

            for model in models:
                writers[model.config.name].write(last_rendered[model.config.name])

            frame_index += 1
            if frame_index % 100 == 0:
                elapsed = time.perf_counter() - start_time
                print(
                    f"{video.name}: {frame_index} frames, "
                    f"{frame_index / max(elapsed, 1e-9):.2f} fps"
                )
    finally:
        cap.release()
        for writer in writers.values():
            writer.release()

    write_rows(output_dir / "frame_only_predictions.csv", rows)
    elapsed = time.perf_counter() - start_time
    summary = {
        "mode": "frame_only",
        "tracking": False,
        "temporal_voting": False,
        "video": str(video),
        "frames": frame_index,
        "fps": fps,
        "size": [width, height],
        "models": [model.config.name for model in models],
        "elapsed_sec": elapsed,
        "processing_fps": frame_index / max(elapsed, 1e-9),
    }
    (output_dir / "frame_only_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def panels_from_track_result_without_ids(
    result,
    frame,
    min_crop_size: int,
) -> list[Panel]:
    """YOLO detect結果から、トラッキングIDを使わずPanelを作る。"""
    panels: list[Panel] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return panels

    height, width = frame.shape[:2]
    xyxy = boxes.xyxy.detach().cpu().numpy()
    confidences = (
        boxes.conf.detach().cpu().numpy()
        if boxes.conf is not None
        else [0.0] * len(xyxy)
    )

    for detection_index, (coordinates, confidence) in enumerate(
        zip(xyxy, confidences)
    ):
        x1, y1, x2, y2 = coordinates.astype(int)
        x1 = int(max(0, min(x1, width - 1)))
        y1 = int(max(0, min(y1, height - 1)))
        x2 = int(max(x1 + 1, min(x2, width)))
        y2 = int(max(y1 + 1, min(y2, height)))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or min(crop.shape[:2]) < min_crop_size:
            continue
        panels.append(
            Panel(
                track_id=detection_index,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                cx=(x1 + x2) / 2,
                cy=(y1 + y2) / 2,
                width=x2 - x1,
                height=y2 - y1,
                det_conf=float(confidence),
                crop_rgb=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
            )
        )
    return panels


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    data = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(data)
    base = config_path.parent

    device_text = str(args.device or data.get("device", "0"))
    device = torch_device(device_text)
    detector_path = resolve_path(data["det_model"], base)
    output_root = resolve_path(
        data.get("output_dir", "outputs/frame_only"), base
    )

    raw_videos = args.video or data.get("videos", [])
    videos = [
        resolve_path(value, Path.cwd() if args.video else base)
        for value in raw_videos
    ]
    model_configs = parse_models(data, base, args.model)

    required_paths = [
        detector_path,
        *videos,
        *(model.checkpoint for model in model_configs),
        *(model.scaler for model in model_configs if model.scaler is not None),
    ]
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    loaded_models = [load_model(model, device) for model in model_configs]
    coordinate_features = {
        "center_x", "center_y", "x", "y",
        "normalized_center_x", "normalized_center_y",
        "center_x_normalized", "center_y_normalized",
        "center_x_norm", "center_y_norm",
        "panel_width", "panel_height",
        "panel_width_normalized", "panel_height_normalized",
    }
    needs_similarity = any(
        any(column.lower() not in coordinate_features for column in model.feature_columns)
        for model in loaded_models
    )

    similarity_extractor = None
    if needs_similarity:
        similarity_path = resolve_path(data["similarity"]["model"], base)
        if not similarity_path.is_file():
            raise FileNotFoundError(similarity_path)
        similarity_extractor, linear_name, dimension = load_similarity(
            similarity_path, device
        )
        print(f"類似度特徴: {linear_name}, dim={dimension}")

    if args.dry_run:
        print("dry-run成功: トラッキングなし・時系列多数決なしの設定を確認しました")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    for video in videos:
        process_video(
            video,
            output_root,
            detector_path,
            loaded_models,
            similarity_extractor,
            data,
            device,
            device_text,
        )


if __name__ == "__main__":
    main()
