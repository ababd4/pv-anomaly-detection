from __future__ import annotations

import bisect
import math
from typing import Any


def normalize_panel_category(raw_type: str) -> str:
    """
    異常ラベル・CSV種別の表記ゆれを配置図用カテゴリ ('normal' | 'cluster' | 'hotspot' | 'crack') に統一する
    """
    t = str(raw_type).strip().lower().replace(" ", "_")
    if t in ("cluster", "cluster_disconnection"):
        return "cluster"
    if t in ("hotspot", "hot", "hot_spot"):
        return "hotspot"
    if t == "crack":
        return "crack"
    return "normal"


def project_video_box_to_map(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_w: float,
    frame_h: float,
    drone_x: float,
    drone_y: float,
    drone_width: float,
    drone_height: float,
) -> tuple[float, float, float, float]:
    """
    動画フレーム内のバウンディングボックス (x1, y1, x2, y2) を、
    配置図上のドローン推定映像矩形 (drone_x, drone_y, drone_width, drone_height) 内の
    シーン座標 (world_x, world_y, world_w, world_h) へ変換する。

    ※ 配置図ビューは scale(1, -1) でY軸が上向き。
       従来のマッピングから反時計回りに90度回転させるため:
       - 動画の右方向 (+du) -> 配置図の上方向 (+Y)
       - 動画の下方向 (+dv) -> 配置図の右方向 (+X)
       へそれぞれマッピングする。
    """
    fw = max(float(frame_w), 1.0)
    fh = max(float(frame_h), 1.0)

    cx = (float(x1) + float(x2)) * 0.5
    cy = (float(y1) + float(y2)) * 0.5
    bw = max(1.0, float(x2) - float(x1))
    bh = max(1.0, float(y2) - float(y1))

    du = (cx / fw) - 0.5
    dv = (cy / fh) - 0.5

    world_x = float(drone_x) + dv * float(drone_width)
    world_y = float(drone_y) + du * float(drone_height)
    world_w = (bh / fh) * float(drone_width)
    world_h = (bw / fw) * float(drone_height)
    return world_x, world_y, world_w, world_h


def _lookup_drone_xy(
    frame_idx: int,
    fps: float,
    sim_by_frame: dict[int, tuple[float, float]],
    sim_times: list[float],
    sim_data: list[dict[str, float]],
) -> tuple[float, float] | None:
    if frame_idx in sim_by_frame:
        return sim_by_frame[frame_idx]
    if not sim_data or not sim_times:
        return None
    t_s = frame_idx / max(fps, 1e-6)
    idx = bisect.bisect_left(sim_times, t_s)
    if idx == 0:
        pt = sim_data[0]
    elif idx >= len(sim_times):
        pt = sim_data[-1]
    else:
        before = sim_times[idx - 1]
        after = sim_times[idx]
        pt = sim_data[idx - 1] if (t_s - before) < (after - t_s) else sim_data[idx]
    return float(pt["x"]), float(pt["y"])


def get_live_frame_anomalies(
    frame_idx: int,
    analysis_data: dict[str, Any] | None,
    anomaly_labels: set[str],
    drone_x: float,
    drone_y: float,
    drone_width: float,
    drone_height: float,
) -> list[dict[str, Any]]:
    """
    現在表示中のフレーム (frame_idx) で異常と判定されているパネルの配置図上での推定範囲を返す。
    右側の配置図上に「今ここで異常が出ている」範囲をリアルタイムに色分け描画するために使用する。
    """
    if analysis_data is None:
        return []

    frames = analysis_data.get("frames")
    if not frames or frame_idx < 0 or frame_idx >= len(frames):
        return []

    meta = analysis_data.get("video_meta", {})
    frame_w = float(meta.get("width", 640))
    frame_h = float(meta.get("height", 512))
    tracks = analysis_data.get("tracks", {})

    norm_anomaly_set = {normalize_panel_category(lbl) for lbl in anomaly_labels}
    norm_anomaly_set.discard("normal")

    live_regions: list[dict[str, Any]] = []
    for snap in frames[frame_idx]:
        tid = int(snap["track_id"])
        tinfo = tracks.get(str(tid), {})
        conf_lbl = tinfo.get("confirmed_label")
        snap_lbl = snap.get("snap_label")

        active_lbl: str | None = None
        is_confirmed = False
        if conf_lbl and normalize_panel_category(conf_lbl) in norm_anomaly_set:
            active_lbl = str(conf_lbl)
            is_confirmed = True
        elif snap_lbl and normalize_panel_category(snap_lbl) in norm_anomaly_set:
            active_lbl = str(snap_lbl)

        if not active_lbl:
            continue

        wx, wy, ww, wh = project_video_box_to_map(
            x1=snap["x1"],
            y1=snap["y1"],
            x2=snap["x2"],
            y2=snap["y2"],
            frame_w=frame_w,
            frame_h=frame_h,
            drone_x=drone_x,
            drone_y=drone_y,
            drone_width=drone_width,
            drone_height=drone_height,
        )
        live_regions.append({
            "track_id": tid,
            "category": normalize_panel_category(active_lbl),
            "raw_label": active_lbl,
            "world_x": wx,
            "world_y": wy,
            "world_w": ww,
            "world_h": wh,
            "confirmed": is_confirmed,
        })

    return live_regions


def map_anomalies_to_nearest_panels(
    analysis_data: dict[str, Any] | None,
    sim_by_frame: dict[int, tuple[float, float]],
    sim_times: list[float],
    sim_data: list[dict[str, float]],
    drone_width: float,
    drone_height: float,
    panel_items: dict[str, Any],
    anomaly_labels: set[str],
) -> list[dict[str, Any]]:
    """
    異常と診断された各トラックについて、動画上のバウンディングボックス位置と
    ドローン位置推定矩形から配置図上の推定座標を算出し、最も近い配置図上のパネルを特定する。
    """
    if analysis_data is None or not panel_items or not sim_data:
        return []

    meta = analysis_data.get("video_meta", {})
    fps = float(meta.get("fps", 30.0)) or 30.0
    frame_w = float(meta.get("width", 640))
    frame_h = float(meta.get("height", 512))
    tracks: dict[str, Any] = analysis_data.get("tracks", {})
    frames: list[list[dict[str, Any]]] = analysis_data.get("frames", [])

    norm_anomaly_set = {normalize_panel_category(lbl) for lbl in anomaly_labels}
    norm_anomaly_set.discard("normal")

    # 1. 確定異常トラックを優先抽出。確定が0件の場合のみ多数決勝者が異常のトラックをフォールバック抽出
    target_tracks: list[tuple[int, str, str, bool]] = []
    for tid_str, tinfo in tracks.items():
        tid = int(tid_str)
        conf_lbl = tinfo.get("confirmed_label")
        if conf_lbl and normalize_panel_category(conf_lbl) in norm_anomaly_set:
            target_tracks.append((tid, normalize_panel_category(conf_lbl), str(conf_lbl), True))

    if not target_tracks:
        for tid_str, tinfo in tracks.items():
            tid = int(tid_str)
            win_lbl = tinfo.get("winner_label")
            if win_lbl and normalize_panel_category(win_lbl) in norm_anomaly_set:
                target_tracks.append((tid, normalize_panel_category(win_lbl), str(win_lbl), False))

    if not target_tracks:
        return []

    target_tid_set = {t[0] for t in target_tracks}
    track_samples: dict[int, list[tuple[float, float, float, int]]] = {tid: [] for tid in target_tid_set}

    for f_idx, snaps in enumerate(frames):
        if not snaps:
            continue
        drone_xy = _lookup_drone_xy(f_idx, fps, sim_by_frame, sim_times, sim_data)
        if drone_xy is None:
            continue
        dx, dy = drone_xy
        for snap in snaps:
            tid = int(snap["track_id"])
            if tid not in track_samples:
                continue
            wx, wy, _, _ = project_video_box_to_map(
                x1=snap["x1"],
                y1=snap["y1"],
                x2=snap["x2"],
                y2=snap["y2"],
                frame_w=frame_w,
                frame_h=frame_h,
                drone_x=dx,
                drone_y=dy,
                drone_width=drone_width,
                drone_height=drone_height,
            )
            cx = (float(snap["x1"]) + float(snap["x2"])) * 0.5
            cy = (float(snap["y1"]) + float(snap["y2"])) * 0.5
            norm_r = math.hypot((cx / max(frame_w, 1.0)) - 0.5, (cy / max(frame_h, 1.0)) - 0.5)
            # 画角中央に近いフレームほど歪みが少なく信頼度が高いため重み付け
            weight = 1.0 / (1.0 + norm_r * 3.0)
            track_samples[tid].append((wx, wy, weight, f_idx))

    mappings: list[dict[str, Any]] = []
    for tid, category, raw_label, is_confirmed in sorted(target_tracks, key=lambda x: x[0]):
        samples = track_samples.get(tid, [])
        if not samples:
            continue

        total_w = sum(s[2] for s in samples)
        est_x = sum(s[0] * s[2] for s in samples) / max(total_w, 1e-9)
        est_y = sum(s[1] * s[2] for s in samples) / max(total_w, 1e-9)
        best_frame = max(samples, key=lambda s: s[2])[3]

        nearest_pid: str | None = None
        nearest_dist = float("inf")
        for pid, item in panel_items.items():
            dist = math.hypot(float(item.center_x) - est_x, float(item.center_y) - est_y)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_pid = pid

        if nearest_pid is not None:
            mappings.append({
                "track_id": tid,
                "panel_id": nearest_pid,
                "category": category,
                "raw_label": raw_label,
                "est_x": round(est_x, 2),
                "est_y": round(est_y, 2),
                "distance": round(nearest_dist, 2),
                "best_frame": int(best_frame),
                "confirmed": is_confirmed,
            })

    return mappings
