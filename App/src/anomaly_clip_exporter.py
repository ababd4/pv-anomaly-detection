from __future__ import annotations

import csv
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from spatial_mapper import normalize_panel_category

# OpenCV BGRカラー
_CATEGORY_BGR = {
    "normal": (255, 150, 100),
    "cluster": (68, 68, 239),
    "hotspot": (94, 197, 34),
    "crack": (8, 179, 234),
}


def _sanitize_filename_token(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text).strip())
    return cleaned.strip("_")


def _make_even(val: int) -> int:
    return val if val % 2 == 0 else val + 1


def export_anomaly_track_videos(
    video_path: str | Path,
    output_dir: str | Path,
    analysis_data: dict[str, Any] | None,
    anomaly_labels: set[str],
    panel_id_by_track: dict[int, str] | None = None,
    *,
    debug_mode: bool = False,
    context_scale: float = 2.0,
    min_crop_size: int = 160,
    max_canvas_size: int = 640,
    clip_fps: float | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], Path, float]:
    """
    [Debugモード専用]
    異常判定されたトラックIDごとに、動画内でそのIDが映ったフレームをクロップして集め、
    それぞれ個別の .mp4 動画と summary.csv を output_dir に保存する。

    対象トラック:
      1. confirmed_label が異常 -> status="confirmed"
      2. winner_label が異常    -> status="winner"
      3. いずれかのフレームの snap_label が異常 -> status="candidate"
    """
    if not debug_mode:
        raise PermissionError("export_anomaly_track_videos は debug モード時のみ使用できます。")

    start_time = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv_path = out_dir / "summary.csv"
    fieldnames = [
        "track_id",
        "panel_id",
        "category",
        "status",
        "raw_label",
        "frame_count",
        "first_frame",
        "last_frame",
        "video_file",
    ]

    if analysis_data is None:
        return [], out_dir, 0.0

    frames: list[list[dict[str, Any]]] = analysis_data.get("frames", [])
    tracks: dict[str, Any] = analysis_data.get("tracks", {})
    if not frames:
        with open(summary_csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return [], out_dir, time.perf_counter() - start_time

    norm_anomaly_set = {normalize_panel_category(lbl) for lbl in anomaly_labels}
    norm_anomaly_set.discard("normal")

    # 1. 異常対象トラックの抽出（tid -> {category, raw_label, status}）
    target_tracks: dict[int, dict[str, str]] = {}
    for tid_str, tinfo in tracks.items():
        try:
            tid = int(tid_str)
        except (TypeError, ValueError):
            continue
        conf_lbl = tinfo.get("confirmed_label")
        win_lbl = tinfo.get("winner_label")
        if conf_lbl and normalize_panel_category(conf_lbl) in norm_anomaly_set:
            target_tracks[tid] = {
                "category": normalize_panel_category(conf_lbl),
                "raw_label": str(conf_lbl),
                "status": "confirmed",
            }
        elif win_lbl and normalize_panel_category(win_lbl) in norm_anomaly_set:
            target_tracks[tid] = {
                "category": normalize_panel_category(win_lbl),
                "raw_label": str(win_lbl),
                "status": "winner",
            }

    # スナップショット単位で一度でも異常が付いたトラックも候補として収集
    for snaps in frames:
        for snap in snaps:
            tid = int(snap["track_id"])
            if tid in target_tracks:
                continue
            snap_lbl = snap.get("snap_label")
            if snap_lbl and normalize_panel_category(snap_lbl) in norm_anomaly_set:
                target_tracks[tid] = {
                    "category": normalize_panel_category(snap_lbl),
                    "raw_label": str(snap_lbl),
                    "status": "candidate",
                }

    if not target_tracks:
        if log_cb:
            log_cb("異常パネルのトラックが見つからなかったため、ID別動画出力をスキップしました。")
        with open(summary_csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return [], out_dir, time.perf_counter() - start_time

    # 2. フレーム番号ごとの抽出対象マップを構築（同一フレーム内に同一IDが複数あれば面積最大を採用）
    frame_to_snaps: dict[int, dict[int, dict[str, Any]]] = {}
    for f_idx, snaps in enumerate(frames):
        if not snaps:
            continue
        per_tid: dict[int, dict[str, Any]] = {}
        for snap in snaps:
            tid = int(snap["track_id"])
            if tid not in target_tracks:
                continue
            area = max(0.0, float(snap["x2"]) - float(snap["x1"])) * max(0.0, float(snap["y2"]) - float(snap["y1"]))
            prev = per_tid.get(tid)
            if prev is None:
                per_tid[tid] = snap
            else:
                prev_area = max(0.0, float(prev["x2"]) - float(prev["x1"])) * max(
                    0.0, float(prev["y2"]) - float(prev["y1"])
                )
                if area > prev_area:
                    per_tid[tid] = snap
        if per_tid:
            frame_to_snaps[f_idx] = per_tid

    if not frame_to_snaps:
        with open(summary_csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return [], out_dir, time.perf_counter() - start_time

    meta = analysis_data.get("video_meta", {})
    orig_fps = float(meta.get("fps", 30.0)) or 30.0
    out_fps = float(clip_fps) if (clip_fps is not None and clip_fps > 0) else max(1.0, min(orig_fps, 10.0))

    max_frame_idx = max(frame_to_snaps.keys())
    total_extract_steps = len(frame_to_snaps)
    total_encode_steps = len(target_tracks)
    total_progress = max(1, total_extract_steps + total_encode_steps)
    done_progress = 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"動画ファイルを開けませんでした: {video_path}")

    summary_rows: list[dict[str, Any]] = []
    panel_map = panel_id_by_track or {}

    try:
        with tempfile.TemporaryDirectory(prefix="pv_anom_clips_") as tmp_root:
            tmp_path = Path(tmp_root)
            captured_by_tid: dict[int, list[tuple[Path, int, str]]] = {}
            max_wh_by_tid: dict[int, list[int]] = {}

            # 3. Pass 1: 動画を1パスで走査し、対象フレームのみクロップJPEGとして一時保存
            f_idx = 0
            while f_idx <= max_frame_idx:
                if f_idx not in frame_to_snaps:
                    if not cap.grab():
                        break
                    f_idx += 1
                    continue

                if not cap.grab():
                    break
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    f_idx += 1
                    continue

                fh, fw = frame.shape[:2]
                per_tid = frame_to_snaps[f_idx]
                for tid, snap in per_tid.items():
                    x1 = max(0.0, min(float(fw - 1), float(snap["x1"])))
                    y1 = max(0.0, min(float(fh - 1), float(snap["y1"])))
                    x2 = max(x1 + 1.0, min(float(fw), float(snap["x2"])))
                    y2 = max(y1 + 1.0, min(float(fh), float(snap["y2"])))

                    bw = x2 - x1
                    bh = y2 - y1
                    cx = (x1 + x2) * 0.5
                    cy = (y1 + y2) * 0.5
                    cw = max(bw * float(context_scale), float(min_crop_size))
                    ch = max(bh * float(context_scale), float(min_crop_size))

                    cx1 = max(0, int(round(cx - cw * 0.5)))
                    cy1 = max(0, int(round(cy - ch * 0.5)))
                    cx2 = min(fw, int(round(cx + cw * 0.5)))
                    cy2 = min(fh, int(round(cy + ch * 0.5)))
                    if cx2 <= cx1 or cy2 <= cy1:
                        continue

                    crop = frame[cy1:cy2, cx1:cx2].copy()
                    snap_lbl_raw = snap.get("snap_label")
                    snap_cat = normalize_panel_category(snap_lbl_raw) if snap_lbl_raw else target_tracks[tid]["category"]
                    color_bgr = _CATEGORY_BGR.get(snap_cat, (68, 68, 239))

                    bx1 = int(round(x1 - cx1))
                    by1 = int(round(y1 - cy1))
                    bx2 = int(round(x2 - cx1))
                    by2 = int(round(y2 - cy1))
                    cv2.rectangle(crop, (bx1, by1), (bx2, by2), color_bgr, 2)

                    tid_dir = tmp_path / f"tid_{tid}"
                    tid_dir.mkdir(parents=True, exist_ok=True)
                    jpg_path = tid_dir / f"{f_idx:06d}.jpg"
                    ok_enc, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not ok_enc:
                        continue
                    jpg_path.write_bytes(buf.tobytes())

                    captured_by_tid.setdefault(tid, []).append((jpg_path, f_idx, snap_cat))
                    cur_max = max_wh_by_tid.get(tid)
                    crop_h, crop_w = crop.shape[:2]
                    if cur_max is None:
                        max_wh_by_tid[tid] = [crop_w, crop_h]
                    else:
                        if crop_w > cur_max[0]:
                            cur_max[0] = crop_w
                        if crop_h > cur_max[1]:
                            cur_max[1] = crop_h

                done_progress += 1
                if progress_cb and (done_progress % 10 == 0 or done_progress == total_extract_steps):
                    progress_cb(done_progress, total_progress, "異常ID別フレーム抽出中...")
                f_idx += 1

            cap.release()

            # 4. Pass 2: 各IDのフレームを個別 .mp4 にエンコード
            hud_h = 30
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            for tid in sorted(target_tracks.keys()):
                items = captured_by_tid.get(tid)
                tinfo = target_tracks[tid]
                if not items:
                    done_progress += 1
                    continue

                raw_w, raw_h = max_wh_by_tid[tid]
                img_w = _make_even(min(max_canvas_size, max(min_crop_size, raw_w)))
                img_h = _make_even(min(max_canvas_size, max(min_crop_size, raw_h)))
                out_w = img_w
                out_h = img_h + hud_h

                pid_raw = panel_map.get(tid, "")
                pid_tok = _sanitize_filename_token(pid_raw)
                cat = tinfo["category"]
                status = tinfo["status"]

                if pid_tok:
                    video_name = f"ID_{tid:04d}_{pid_tok}_{cat}_{status}.mp4"
                else:
                    video_name = f"ID_{tid:04d}_{cat}_{status}.mp4"

                tmp_mp4 = tmp_path / video_name
                final_mp4 = out_dir / video_name

                writer = cv2.VideoWriter(str(tmp_mp4), fourcc, out_fps, (out_w, out_h))
                if not writer.isOpened():
                    raise RuntimeError(f"動画ライターを初期化できませんでした: {video_name}")

                written_count = 0
                try:
                    for jpg_path, f_num, snap_cat in items:
                        data = np.frombuffer(jpg_path.read_bytes(), dtype=np.uint8)
                        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                        if img is None:
                            continue

                        ih, iw = img.shape[:2]
                        scale = min(img_w / max(1, iw), img_h / max(1, ih))
                        new_w = max(1, min(img_w, int(round(iw * scale))))
                        new_h = max(1, min(img_h, int(round(ih * scale))))
                        resized = cv2.resize(
                            img,
                            (new_w, new_h),
                            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
                        )

                        canvas = np.full((out_h, out_w, 3), (18, 24, 38), dtype=np.uint8)
                        ox = (img_w - new_w) // 2
                        oy = hud_h + (img_h - new_h) // 2
                        canvas[oy : oy + new_h, ox : ox + new_w] = resized

                        cv2.rectangle(canvas, (0, 0), (out_w, hud_h), (30, 41, 59), -1)
                        hud_text = f"ID:{tid} f:{f_num} {snap_cat} ({status})"
                        cv2.putText(
                            canvas,
                            hud_text,
                            (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.48,
                            (241, 245, 249),
                            1,
                            cv2.LINE_AA,
                        )
                        writer.write(canvas)
                        written_count += 1
                finally:
                    writer.release()

                if written_count > 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
                    if final_mp4.exists():
                        final_mp4.unlink()
                    shutil.move(str(tmp_mp4), str(final_mp4))
                    summary_rows.append({
                        "track_id": tid,
                        "panel_id": pid_raw,
                        "category": cat,
                        "status": status,
                        "raw_label": tinfo["raw_label"],
                        "frame_count": written_count,
                        "first_frame": items[0][1],
                        "last_frame": items[-1][1],
                        "video_file": video_name,
                    })

                done_progress += 1
                if progress_cb:
                    progress_cb(done_progress, total_progress, f"異常ID別動画出力中 ({tid})...")
    finally:
        if cap.isOpened():
            cap.release()

    with open(summary_csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    elapsed = time.perf_counter() - start_time
    if log_cb:
        log_cb(
            f"異常ID別動画を保存しました: {len(summary_rows)}本 "
            f"(出力先: {out_dir}, 処理時間: {elapsed:.1f}秒)"
        )
    return summary_rows, out_dir, elapsed