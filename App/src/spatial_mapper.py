from __future__ import annotations

import bisect
import csv
import math
from pathlib import Path
from typing import Any
import statistics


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


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) * 0.5


def _trimmed_mean(values: list[float], trim_ratio: float = 0.1) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    if n >= 5:
        k = max(1, int(math.floor(n * trim_ratio)))
        if n - 2 * k >= 1:
            s = s[k : n - k]
    return sum(s) / len(s)


def _aggregate_values(values: list[float], method: str) -> float:
    if method == "mean":
        return sum(values) / len(values)
    if method == "trimmed_mean":
        return _trimmed_mean(values, trim_ratio=0.1)
    return _median(values)


def _anomaly_priority(item: dict[str, Any]) -> int:
    if item["category"] == "normal":
        return 0
    return 2 if item["confirmed"] else 1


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
    """
    フレーム番号に対応するドローン位置を返す。
    sim_by_frame に完全一致がない場合は sim_times 上で線形補間する。
    """
    if frame_idx in sim_by_frame:
        return sim_by_frame[frame_idx]
    if not sim_data or not sim_times:
        return None
    n = min(len(sim_times), len(sim_data))
    if n == 0:
        return None

    t_s = frame_idx / max(fps, 1e-6)
    idx = bisect.bisect_left(sim_times, t_s, 0, n)
    if idx <= 0:
        pt = sim_data[0]
        return float(pt["x"]), float(pt["y"])
    if idx >= n:
        pt = sim_data[n - 1]
        return float(pt["x"]), float(pt["y"])

    t0 = sim_times[idx - 1]
    t1 = sim_times[idx]
    dt = t1 - t0
    if dt <= 1e-9:
        pt = sim_data[idx]
        return float(pt["x"]), float(pt["y"])

    alpha = (t_s - t0) / dt
    x0, y0 = float(sim_data[idx - 1]["x"]), float(sim_data[idx - 1]["y"])
    x1, y1 = float(sim_data[idx]["x"]), float(sim_data[idx]["y"])
    return x0 + (x1 - x0) * alpha, y0 + (y1 - y0) * alpha


def get_live_frame_anomalies(
    frame_idx: int,
    analysis_data: dict[str, Any] | None,
    anomaly_labels: set[str],
    drone_x: float,
    drone_y: float,
    drone_width: float,
    drone_height: float,
    panel_items: dict[str, Any] | None = None,
    max_match_distance: float | None = None,
) -> list[dict[str, Any]]:
    """
    現在表示中のフレーム (frame_idx) で異常と判定されているパネルの配置図上での推定範囲と、
    その投影座標に最も近い配置図パネル (nearest_panel_id) を返す。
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

        nearest_pid: str | None = None
        nearest_dist: float | None = None
        if panel_items:
            best_d = float("inf")
            best_id: str | None = None
            for pid, item in panel_items.items():
                d = math.hypot(float(item.center_x) - wx, float(item.center_y) - wy)
                if d < best_d:
                    best_d = d
                    best_id = pid
            if best_id is not None and (max_match_distance is None or best_d <= max_match_distance):
                nearest_pid = best_id
                nearest_dist = round(best_d, 2)

        live_regions.append({
            "track_id": tid,
            "category": normalize_panel_category(active_lbl),
            "raw_label": active_lbl,
            "world_x": wx,
            "world_y": wy,
            "world_w": ww,
            "world_h": wh,
            "confirmed": is_confirmed,
            "nearest_panel_id": nearest_pid,
            "nearest_distance": nearest_dist,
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
    画角端での歪みや横滑りによる誤吸着を防ぐため、track_id ごとに
    「最も画角中央に近づいたフレーム」の投影座標を特定し、CSV由来の最寄りパネルと照合する。
    """
    if analysis_data is None or not panel_items or not sim_data:
        return []

    meta = analysis_data.get("video_meta", {})
    fps = float(meta.get("fps", 30.0)) or 30.0
    frame_w = max(float(meta.get("width", 640)), 1.0)
    frame_h = max(float(meta.get("height", 512)), 1.0)
    tracks: dict[str, Any] = analysis_data.get("tracks", {})
    frames: list[list[dict[str, Any]]] = analysis_data.get("frames", [])

    norm_anomaly_set = {normalize_panel_category(lbl) for lbl in anomaly_labels}
    norm_anomaly_set.discard("normal")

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
    best_proj_by_tid: dict[int, tuple[float, float, float, int]] = {}

    for f_idx, snaps in enumerate(frames):
        if not snaps:
            continue
        drone_xy = _lookup_drone_xy(f_idx, fps, sim_by_frame, sim_times, sim_data)
        if drone_xy is None:
            continue
        dx, dy = drone_xy

        for snap in snaps:
            tid = int(snap["track_id"])
            if tid not in target_tid_set:
                continue

            cx = (float(snap["x1"]) + float(snap["x2"])) * 0.5
            cy = (float(snap["y1"]) + float(snap["y2"])) * 0.5
            center_dist = math.hypot((cx / frame_w) - 0.5, (cy / frame_h) - 0.5)

            cur = best_proj_by_tid.get(tid)
            if cur is None or center_dist < cur[0]:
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
                best_proj_by_tid[tid] = (center_dist, wx, wy, f_idx)

    best_match_by_tid: dict[int, tuple[float, str, float, float, int]] = {}
    for tid, (_, best_wx, best_wy, best_frame) in best_proj_by_tid.items():
        for pid, item in panel_items.items():
            dist = math.hypot(float(item.center_x) - best_wx, float(item.center_y) - best_wy)
            current_best = best_match_by_tid.get(tid)
            if current_best is None or dist < current_best[0]:
                best_match_by_tid[tid] = (dist, pid, best_wx, best_wy, best_frame)

    mappings: list[dict[str, Any]] = []
    for tid, category, raw_label, is_confirmed in sorted(target_tracks, key=lambda x: x[0]):
        best = best_match_by_tid.get(tid)
        if best is None:
            continue

        nearest_dist, nearest_pid, best_wx, best_wy, best_frame = best
        mappings.append({
            "track_id": tid,
            "panel_id": nearest_pid,
            "category": category,
            "raw_label": raw_label,
            "est_x": round(best_wx, 2),
            "est_y": round(best_wy, 2),
            "distance": round(nearest_dist, 2),
            "best_frame": int(best_frame),
            "confirmed": is_confirmed,
        })

    return mappings


def _compute_rect_overlap(
    ax: float,
    ay: float,
    aw: float,
    ah: float,
    bx: float,
    by: float,
    bw: float,
    bh: float,
) -> tuple[float, float]:
    """
    2つの中心座標・幅・高さ矩形の (IoU, 小さい方に対する重なり率 IoMin) を返す。
    """
    ax1, ax2 = ax - aw * 0.5, ax + aw * 0.5
    ay1, ay2 = ay - ah * 0.5, ay + ah * 0.5
    bx1, bx2 = bx - bw * 0.5, bx + bw * 0.5
    by1, by2 = by - bh * 0.5, by + bh * 0.5

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0, 0.0

    area_a = max(1e-6, aw * ah)
    area_b = max(1e-6, bw * bh)
    union_area = max(1e-6, area_a + area_b - inter_area)
    min_area = max(1e-6, min(area_a, area_b))

    return inter_area / union_area, inter_area / min_area


def generate_panel_layout_csv(
    analysis_data: dict[str, Any] | None,
    sim_by_frame: dict[int, tuple[float, float]],
    sim_times: list[float],
    sim_data: list[dict[str, float]],
    drone_width: float,
    drone_height: float,
    anomaly_labels: set[str],
    output_csv_path: Path,
    center_crop_ratio: float = 0.75,
    overlap_iou_thresh: float = 0.35,
    overlap_iomin_thresh: float = 0.50,
    *,
    debug_mode: bool = False,
    min_frames: int = 5,
    agg_method: str = "median",
    enable_outlier_filter: bool = True,
    intra_track_mad_k: float = 2.5,
    size_ratio_min: float = 0.50,
    size_ratio_max: float = 1.80,
    isolation_dist_factor: float = 3.0,
    overlap_center_ratio: float = 0.50,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    [Debugモード専用]
    全フレームの物体追跡結果から配置図パネル群を生成しCSVへ保存する。
    1. 映像中央 ROI（既定75%: 上下左右12.5%除外）内の全フレーム投影座標をトラックID別に収集
    2. 最小検知フレーム数 (min_frames) 未満の短命トラックを除外
    3. トラック内の位置・面積スパイクを MAD フィルタで除外し、中央値 / 平均値 / トリム平均で代表値を算出
    4. 他パネル比で極端なサイズの外れ値パネルを除外
    5. 幾何信頼性優先の NMS（IoU / IoMin / シフト中心距離）で重複統合し、異常ラベルのみ引き継ぐ
    6. 最近傍パネルから大きく離れた孤立ノイズパネルを除外
    7. 行（段）ごとにグルーピングして左右位置IDを採番し、CSVへ書き出す

    Returns:
        (有効パネル辞書のリスト, 除外統計辞書)
    """
    if not debug_mode:
        raise PermissionError("generate_panel_layout_csv は debug モード時のみ使用できます。")

    stats: dict[str, int] = {
        "total_tracks": 0,
        "edge_excluded": 0,
        "short_track_excluded": 0,
        "intra_track_outliers_dropped": 0,
        "size_outlier_excluded": 0,
        "overlap_excluded": 0,
        "spatial_outlier_excluded": 0,
    }

    if analysis_data is None or not sim_data:
        return [], stats

    frames: list[list[dict[str, Any]]] = analysis_data.get("frames", [])
    if not frames:
        return [], stats

    method = agg_method if agg_method in ("median", "mean", "trimmed_mean") else "median"
    min_frames_i = max(1, int(min_frames))

    meta = analysis_data.get("video_meta", {})
    fps = float(meta.get("fps", 30.0)) or 30.0
    frame_w = max(float(meta.get("width", 640)), 1.0)
    frame_h = max(float(meta.get("height", 512)), 1.0)
    tracks: dict[str, Any] = analysis_data.get("tracks", {})

    margin_ratio = max(0.0, min(0.49, (1.0 - float(center_crop_ratio)) * 0.5))
    min_roi_x = frame_w * margin_ratio
    max_roi_x = frame_w * (1.0 - margin_ratio)
    min_roi_y = frame_h * margin_ratio
    max_roi_y = frame_h * (1.0 - margin_ratio)

    norm_anomaly_set = {normalize_panel_category(lbl) for lbl in anomaly_labels}
    norm_anomaly_set.discard("normal")

    # 1. ROI内の全ユニークフレーム観測をトラックIDごとに収集
    all_seen_tids: set[int] = set()
    tracked_states: dict[int, dict[str, Any]] = {}

    for f_idx, snaps in enumerate(frames):
        if not snaps:
            continue
        drone_xy = _lookup_drone_xy(f_idx, fps, sim_by_frame, sim_times, sim_data)
        if drone_xy is None:
            continue
        dx, dy = drone_xy

        for snap in snaps:
            tid = int(snap["track_id"])
            all_seen_tids.add(tid)

            x1, y1, x2, y2 = float(snap["x1"]), float(snap["y1"]), float(snap["x2"]), float(snap["y2"])
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            if not (min_roi_x <= cx <= max_roi_x and min_roi_y <= cy <= max_roi_y):
                continue

            wx, wy, ww, wh = project_video_box_to_map(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                frame_w=frame_w,
                frame_h=frame_h,
                drone_x=dx,
                drone_y=dy,
                drone_width=drone_width,
                drone_height=drone_height,
            )
            center_dist = math.hypot((cx / frame_w) - 0.5, (cy / frame_h) - 0.5)
            sample = (wx, wy, max(1.0, ww), max(1.0, wh), center_dist, f_idx)

            snap_lbl_raw = snap.get("snap_label")
            snap_cat = normalize_panel_category(snap_lbl_raw) if snap_lbl_raw else "normal"

            state = tracked_states.get(tid)
            if state is None:
                tracked_states[tid] = {
                    "samples_by_frame": {f_idx: sample},
                    "latest_anomaly_cat": snap_cat if snap_cat in norm_anomaly_set else None,
                    "latest_anomaly_raw": str(snap_lbl_raw) if snap_cat in norm_anomaly_set else None,
                }
            else:
                prev_sample = state["samples_by_frame"].get(f_idx)
                if prev_sample is None or center_dist < prev_sample[4]:
                    state["samples_by_frame"][f_idx] = sample
                if snap_cat in norm_anomaly_set:
                    state["latest_anomaly_cat"] = snap_cat
                    state["latest_anomaly_raw"] = str(snap_lbl_raw)

    stats["total_tracks"] = len(all_seen_tids)
    stats["edge_excluded"] = max(0, len(all_seen_tids) - len(tracked_states))

    # 2. 最小検知フレーム数フィルタ & 3. トラック内MAD外れ値除去 + 代表値集約
    candidates: list[dict[str, Any]] = []
    for tid, st in tracked_states.items():
        samples = list(st["samples_by_frame"].values())
        raw_count = len(samples)
        if raw_count < min_frames_i:
            stats["short_track_excluded"] += 1
            continue

        used_samples = samples
        if enable_outlier_filter and raw_count >= 4:
            xs = [s[0] for s in samples]
            ys = [s[1] for s in samples]
            ws = [s[2] for s in samples]
            hs = [s[3] for s in samples]

            med_x = _median(xs)
            med_y = _median(ys)
            med_w = max(1.0, _median(ws))
            med_h = max(1.0, _median(hs))
            med_area = max(1e-6, med_w * med_h)

            dists = [math.hypot(s[0] - med_x, s[1] - med_y) for s in samples]
            med_d = _median(dists)
            mad_d = _median([abs(d - med_d) for d in dists])
            min_tol = max(med_w * 0.15, med_h * 0.15, 1.0)
            dist_thresh = med_d + max(float(intra_track_mad_k) * 1.4826 * mad_d, min_tol)

            inliers = [
                s for s, d in zip(samples, dists)
                if d <= dist_thresh and (0.55 <= (s[2] * s[3]) / med_area <= 1.75)
            ]
            if len(inliers) >= max(2, raw_count // 2):
                stats["intra_track_outliers_dropped"] += raw_count - len(inliers)
                used_samples = inliers

        cx_rep = _aggregate_values([s[0] for s in used_samples], method)
        cy_rep = _aggregate_values([s[1] for s in used_samples], method)
        w_rep = max(1.0, _aggregate_values([s[2] for s in used_samples], method))
        h_rep = max(1.0, _aggregate_values([s[3] for s in used_samples], method))
        pos_spread = math.sqrt(
            sum((s[0] - cx_rep) ** 2 + (s[1] - cy_rep) ** 2 for s in used_samples) / len(used_samples)
        )
        best_sample = min(used_samples, key=lambda s: s[4])

        tinfo = tracks.get(str(tid), {})
        category = "normal"
        raw_label = "normal"
        is_confirmed = False

        conf_lbl = tinfo.get("confirmed_label")
        win_lbl = tinfo.get("winner_label")

        if conf_lbl and normalize_panel_category(conf_lbl) in norm_anomaly_set:
            category = normalize_panel_category(conf_lbl)
            raw_label = str(conf_lbl)
            is_confirmed = True
        elif win_lbl and normalize_panel_category(win_lbl) in norm_anomaly_set:
            category = normalize_panel_category(win_lbl)
            raw_label = str(win_lbl)
        elif st["latest_anomaly_cat"] is not None:
            category = st["latest_anomaly_cat"]
            raw_label = st["latest_anomaly_raw"] or category

        candidates.append({
            "track_id": tid,
            "center_x": cx_rep,
            "center_y": cy_rep,
            "width": w_rep,
            "height": h_rep,
            "category": category,
            "raw_label": raw_label,
            "confirmed": is_confirmed,
            "best_frame": int(best_sample[5]),
            "sample_count": raw_count,
            "inlier_count": len(used_samples),
            "pos_spread": pos_spread,
            "best_center_dist": float(best_sample[4]),
        })

    # 4. パネルサイズ外れ値除去（ノイズ小枠・2枚結合大枠の除外）
    if enable_outlier_filter and len(candidates) >= 5:
        med_w = max(1.0, _median([c["width"] for c in candidates]))
        med_h = max(1.0, _median([c["height"] for c in candidates]))
        med_area = max(1e-6, med_w * med_h)
        area_min = max(0.30, float(size_ratio_min) * 0.8)
        area_max = max(float(size_ratio_max) * 1.25, 2.2)

        size_kept = [
            c for c in candidates
            if (
                size_ratio_min <= (c["width"] / med_w) <= size_ratio_max
                and size_ratio_min <= (c["height"] / med_h) <= size_ratio_max
                and area_min <= ((c["width"] * c["height"]) / med_area) <= area_max
            )
        ]
        if size_kept:
            stats["size_outlier_excluded"] = len(candidates) - len(size_kept)
            candidates = size_kept

    # 5. 重複パネルの統合（幾何的信頼度優先の NMS + 異常ラベル引き継ぎ）
    #    優先順位: 有効フレーム数が多い > 画角中央に近い > 座標のばらつきが小さい
    candidates.sort(
        key=lambda c: (
            c["inlier_count"],
            -c["best_center_dist"],
            -c["pos_spread"],
        ),
        reverse=True,
    )

    filtered: list[dict[str, Any]] = []
    for cand in candidates:
        overlapped_target: dict[str, Any] | None = None
        for kept in filtered:
            iou, iomin = _compute_rect_overlap(
                cand["center_x"],
                cand["center_y"],
                cand["width"],
                cand["height"],
                kept["center_x"],
                kept["center_y"],
                kept["width"],
                kept["height"],
            )
            is_center_dup = False
            if enable_outlier_filter and overlap_center_ratio > 0:
                avg_w = max(1e-6, (cand["width"] + kept["width"]) * 0.5)
                avg_h = max(1e-6, (cand["height"] + kept["height"]) * 0.5)
                is_center_dup = (
                    abs(cand["center_x"] - kept["center_x"]) / avg_w <= overlap_center_ratio
                    and abs(cand["center_y"] - kept["center_y"]) / avg_h <= overlap_center_ratio
                )

            if iou >= overlap_iou_thresh or iomin >= overlap_iomin_thresh or is_center_dup:
                overlapped_target = kept
                break

        if overlapped_target is not None:
            stats["overlap_excluded"] += 1
            if _anomaly_priority(cand) > _anomaly_priority(overlapped_target):
                overlapped_target["category"] = cand["category"]
                overlapped_target["raw_label"] = cand["raw_label"]
                overlapped_target["confirmed"] = cand["confirmed"]
            continue

        filtered.append(cand)

    # 6. 孤立パネル除去（他パネルから大きく離れた単発ノイズを除外）
    if enable_outlier_filter and len(filtered) >= 5 and isolation_dist_factor > 0:
        med_w = max(1.0, _median([p["width"] for p in filtered]))
        med_h = max(1.0, _median([p["height"] for p in filtered]))
        max_nn_dist = math.hypot(med_w, med_h) * float(isolation_dist_factor)

        non_isolated: list[dict[str, Any]] = []
        for i, p in enumerate(filtered):
            px, py = p["center_x"], p["center_y"]
            min_dist = min(
                math.hypot(q["center_x"] - px, q["center_y"] - py)
                for j, q in enumerate(filtered)
                if j != i
            )
            if min_dist <= max_nn_dist:
                non_isolated.append(p)

        if non_isolated:
            stats["spatial_outlier_excluded"] = len(filtered) - len(non_isolated)
            filtered = non_isolated

    fieldnames = [
        "Final_ID",
        "x_coord",
        "y_coord",
        "Type",
        "panel_width",
        "panel_height",
        "row_index",
        "from_left",
        "from_right",
        "position_from_left",
        "position_from_right",
        "track_id",
        "best_frame",
        "sample_count",
        "inlier_count",
        "pos_spread",
    ]

    if not filtered:
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_csv_path, mode="w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
        return [], stats

    # 7. 段（行）ごとにグルーピングし、「左から何枚目」「右から何枚目」を採番してID付与
    avg_h = sum(p["height"] for p in filtered) / len(filtered)
    row_y_thresh = max(avg_h * 0.65, 1.0)

    by_y_desc = sorted(filtered, key=lambda p: p["center_y"], reverse=True)
    rows_grouped: list[list[dict[str, Any]]] = []
    row_y_means: list[float] = []

    for panel in by_y_desc:
        placed = False
        for r_idx, r_mean in enumerate(row_y_means):
            if abs(panel["center_y"] - r_mean) <= row_y_thresh:
                rows_grouped[r_idx].append(panel)
                row_y_means[r_idx] = sum(x["center_y"] for x in rows_grouped[r_idx]) / len(rows_grouped[r_idx])
                placed = True
                break
        if not placed:
            rows_grouped.append([panel])
            row_y_means.append(panel["center_y"])

    ordered_rows = [
        group for _, group in sorted(zip(row_y_means, rows_grouped), key=lambda pair: pair[0], reverse=True)
    ]

    final_records: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for r_num, row_panels in enumerate(ordered_rows, start=1):
        row_panels.sort(key=lambda p: p["center_x"])
        total_in_row = len(row_panels)
        for idx_in_row, p in enumerate(row_panels):
            from_left = idx_in_row + 1
            from_right = total_in_row - idx_in_row

            base_id = f"R{r_num:02d}_L{from_left:02d}_R{from_right:02d}"
            final_id = base_id
            suffix = 2
            while final_id in used_ids:
                final_id = f"{base_id}_{suffix}"
                suffix += 1
            used_ids.add(final_id)

            final_records.append({
                "Final_ID": final_id,
                "x_coord": round(float(p["center_x"]), 2),
                "y_coord": round(float(p["center_y"]), 2),
                "Type": normalize_panel_category(p["category"]),
                "panel_width": round(float(p["width"]), 2),
                "panel_height": round(float(p["height"]), 2),
                "row_index": r_num,
                "from_left": from_left,
                "from_right": from_right,
                "position_from_left": f"左から{from_left}枚目",
                "position_from_right": f"右から{from_right}枚目",
                "track_id": int(p["track_id"]),
                "best_frame": int(p["best_frame"]),
                "sample_count": int(p["sample_count"]),
                "inlier_count": int(p["inlier_count"]),
                "pos_spread": round(float(p["pos_spread"]), 2),
                "raw_label": p["raw_label"],
                "confirmed": bool(p["confirmed"]),
            })

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv_path, mode="w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for rec in final_records:
            writer.writerow({k: rec[k] for k in fieldnames})

    return final_records, stats

def project_map_box_to_video(
    world_x: float,
    world_y: float,
    world_w: float,
    world_h: float,
    frame_w: float,
    frame_h: float,
    drone_x: float,
    drone_y: float,
    drone_width: float,
    drone_height: float,
) -> tuple[float, float, float, float]:
    """
    project_video_box_to_map の逆変換。
    配置図上のパネル矩形 (world_x, world_y, world_w, world_h) を、
    動画フレーム内のピクセル座標 (x1, y1, x2, y2) へ変換する。
    """
    fw = max(float(frame_w), 1.0)
    fh = max(float(frame_h), 1.0)
    dw = float(drone_width) if abs(float(drone_width)) > 1e-6 else 1.0
    dh = float(drone_height) if abs(float(drone_height)) > 1e-6 else 1.0

    dv = (float(world_x) - float(drone_x)) / dw
    du = (float(world_y) - float(drone_y)) / dh

    cx = (du + 0.5) * fw
    cy = (dv + 0.5) * fh
    bw = (max(0.0, float(world_h)) / abs(dh)) * fw
    bh = (max(0.0, float(world_w)) / abs(dw)) * fh

    return cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5


# =====================================================================
# 事前作成済み配置図の行・列（上から/下から・右から/左から）による映像照合
# =====================================================================
def _rect_visible_ratio(
    x1: float, y1: float, x2: float, y2: float, fw: float, fh: float
) -> float:
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    area = bw * bh
    if area <= 1e-6:
        return 0.0
    ix1 = max(0.0, x1)
    iy1 = max(0.0, y1)
    ix2 = min(fw, x2)
    iy2 = min(fh, y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / area


def _is_panel_in_view(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    fw: float,
    fh: float,
    min_vis_ratio: float = 0.40,
) -> bool:
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    if 0.0 <= cx <= fw and 0.0 <= cy <= fh:
        return True
    return _rect_visible_ratio(x1, y1, x2, y2, fw, fh) >= min_vis_ratio


def _estimate_deskew_angle_rad(points: list[tuple[float, float]]) -> float:
    if len(points) < 4:
        return 0.0
    angles: list[float] = []
    half_pi = math.pi * 0.5
    quarter_pi = math.pi * 0.25

    for i, (px, py) in enumerate(points):
        dists: list[tuple[float, float, float]] = []
        for j, (qx, qy) in enumerate(points):
            if i == j:
                continue
            dx = qx - px
            dy = qy - py
            d = math.hypot(dx, dy)
            if d > 1e-3:
                dists.append((d, dx, dy))
        if not dists:
            continue
        dists.sort(key=lambda t: t[0])
        for _, dx, dy in dists[:2]:
            ang = math.atan2(dy, dx)
            while ang <= -quarter_pi:
                ang += half_pi
            while ang > quarter_pi:
                ang -= half_pi
            angles.append(ang)

    if len(angles) < 4:
        return 0.0
    med = statistics.median(angles)
    mad = statistics.median([abs(a - med) for a in angles])
    if abs(med) > math.radians(20.0) or mad > math.radians(10.0):
        return 0.0
    return med


def _apply_deskew_around_center(
    items: list[dict[str, Any]], theta: float, cx0: float, cy0: float
) -> None:
    cos_a = math.cos(theta)
    sin_a = math.sin(theta)
    for it in items:
        ox = float(it["cx"]) - cx0
        oy = float(it["cy"]) - cy0
        it["rx"] = cx0 + (ox * cos_a + oy * sin_a)
        it["ry"] = cy0 + (-ox * sin_a + oy * cos_a)


def _estimate_robust_pitch(gaps: list[float], default_pitch: float) -> float:
    pos = sorted(g for g in gaps if g > 1.0)
    if not pos:
        return max(float(default_pitch), 1.0)
    if len(pos) == 1:
        return max(pos[0], float(default_pitch) * 0.5, 1.0)
    q20 = pos[int(0.20 * (len(pos) - 1))]
    core = [g for g in pos if 0.55 * q20 <= g <= 1.65 * q20]
    return float(statistics.median(core)) if core else float(q20)


def _cluster_rows_2d(items: list[dict[str, Any]], panel_h: float) -> list[list[dict[str, Any]]]:
    if not items:
        return []
    ordered = sorted(items, key=lambda it: it["ry"])
    row_tol = max(4.0, float(panel_h) * 0.50)

    rows: list[list[dict[str, Any]]] = [[ordered[0]]]
    row_sum_y = ordered[0]["ry"]
    for it in ordered[1:]:
        mean_y = row_sum_y / len(rows[-1])
        if abs(it["ry"] - mean_y) <= row_tol:
            rows[-1].append(it)
            row_sum_y += it["ry"]
        else:
            rows.append([it])
            row_sum_y = it["ry"]

    for r in rows:
        r.sort(key=lambda it: it["rx"])
    rows.sort(key=lambda r: sum(it["ry"] for it in r) / len(r))
    return rows


def _estimate_grid_pitches(
    rows: list[list[dict[str, Any]]], med_w: float, med_h: float
) -> tuple[float, float]:
    h_gaps: list[float] = []
    for r in rows:
        for i in range(1, len(r)):
            h_gaps.append(r[i]["rx"] - r[i - 1]["rx"])
    row_cys = [sum(it["ry"] for it in r) / len(r) for r in rows]
    v_gaps = [row_cys[i] - row_cys[i - 1] for i in range(1, len(row_cys))]

    pitch_x = _estimate_robust_pitch(h_gaps, default_pitch=med_w * 1.15)
    pitch_y = _estimate_robust_pitch(v_gaps, default_pitch=med_h * 1.25)
    return pitch_x, pitch_y


def _split_row_into_segments(
    row: list[dict[str, Any]], pitch_x: float, gap_factor: float = 2.6
) -> list[list[dict[str, Any]]]:
    if len(row) <= 1:
        return [row] if row else []
    thresh = max(1.0, float(pitch_x) * gap_factor)
    segs: list[list[dict[str, Any]]] = [[row[0]]]
    for it in row[1:]:
        if it["rx"] - segs[-1][-1]["rx"] > thresh:
            segs.append([it])
        else:
            segs[-1].append(it)
    return segs


def _assign_row_slots(row: list[dict[str, Any]], pitch_x: float) -> tuple[list[int], int]:
    if not row:
        return [], 0
    slots = [0]
    px = max(float(pitch_x), 1.0)
    for i in range(1, len(row)):
        gap = row[i]["rx"] - row[i - 1]["rx"]
        step = max(1, int(round(gap / px)))
        slots.append(slots[-1] + step)
    return slots, slots[-1] + 1


def _pick_overlapping_segment(
    row: list[dict[str, Any]],
    ref_min_rx: float,
    ref_max_rx: float,
    pitch_x: float,
    allow_closest_fallback: bool = False,
) -> list[dict[str, Any]] | None:
    segs = _split_row_into_segments(row, pitch_x)
    if not segs:
        return None
    pad = max(pitch_x, 1.0)
    best_seg: list[dict[str, Any]] | None = None
    best_overlap = -1.0

    for seg in segs:
        s_min = seg[0]["rx"]
        s_max = seg[-1]["rx"]
        ov = min(s_max + pad * 0.5, ref_max_rx + pad * 0.5) - max(s_min - pad * 0.5, ref_min_rx - pad * 0.5)
        if ov > 0.0 and ov > best_overlap:
            best_overlap = ov
            best_seg = seg

    if best_seg is not None:
        return best_seg
    if not allow_closest_fallback:
        return None

    ref_mid = 0.5 * (ref_min_rx + ref_max_rx)
    return min(segs, key=lambda seg: abs(0.5 * (seg[0]["rx"] + seg[-1]["rx"]) - ref_mid))


def _row_mean_ry(row: list[dict[str, Any]]) -> float:
    return sum(it["ry"] for it in row) / len(row)


def _find_best_horizontal_slot(
    target_m_slot: int,
    t_seg_panels: list[dict[str, Any]],
    t_seg_slots: list[int],
    m_seg_total_slots: int,
    left_edge_visible: bool,
    right_edge_visible: bool,
    v_seg: list[dict[str, Any]],
    v_slots: list[int],
    v_total_slots: int,
    vid_pitch_x: float,
    frame_w: float,
) -> tuple[int, str]:
    m_from_left = target_m_slot + 1
    m_from_right = m_seg_total_slots - target_m_slot

    if right_edge_visible and not left_edge_visible:
        return v_total_slots - m_from_right, "right"

    if left_edge_visible and not right_edge_visible:
        return m_from_left - 1, "left"

    if left_edge_visible and right_edge_visible:
        if v_total_slots == m_seg_total_slots:
            return m_from_left - 1, "both_exact"
        # 両端が見えている判定だがスロット数が一致しない場合、フレーム端に張り付いていない側を基準にする
        left_margin = float(v_seg[0]["x1"])
        right_margin = float(frame_w) - float(v_seg[-1]["x2"])
        edge_eps = max(8.0, 0.35 * vid_pitch_x)
        if left_margin < edge_eps <= right_margin:
            return v_total_slots - m_from_right, "right_margin"
        if right_margin < edge_eps <= left_margin:
            return m_from_left - 1, "left_margin"

    # 両端とも画角外（長大アレイの中央部）またはカウント不一致時の最適スロットシフト照合
    vis_pairs = [
        (ms, float(p["rx"]))
        for p, ms in zip(t_seg_panels, t_seg_slots)
        if p.get("in_view", False)
    ]
    if not vis_pairs:
        vis_pairs = [(ms, float(p["rx"])) for p, ms in zip(t_seg_panels, t_seg_slots)]

    v_rx_by_slot = {vs: float(d["rx"]) for vs, d in zip(v_slots, v_seg)}
    min_ms = min(ms for ms, _ in vis_pairs)
    max_ms = max(ms for ms, _ in vis_pairs)

    best_score: tuple[int, float] | None = None
    best_shift = 0
    for s in range(-max_ms, v_total_slots - min_ms):
        dists: list[float] = []
        for ms, m_rx in vis_pairs:
            v_rx = v_rx_by_slot.get(ms + s)
            if v_rx is not None:
                dists.append(abs(v_rx - m_rx))
        if not dists:
            continue
        score = (-len(dists), sum(dists) / len(dists))
        if best_score is None or score < best_score:
            best_score = score
            best_shift = s

    return target_m_slot + best_shift, "shift_align"


def match_panel_on_video_frame(
    target_panel_id: str,
    panel_items: dict[str, Any],
    frame_idx: int,
    analysis_data: dict[str, Any] | None,
    frame_w: float,
    frame_h: float,
    drone_x: float,
    drone_y: float,
    drone_width: float,
    drone_height: float,
) -> dict[str, Any] | None:
    """
    事前作成済みの配置図(panel_items)から対象パネルのブロック内位置
    (上から/下から何行目、右から/左から何個目) と可視エッジを求め、
    映像フレーム内の検出パネル群とグリッド順照合してハイライト矩形を返す。
    """
    if analysis_data is None or target_panel_id not in panel_items:
        return None
    frames = analysis_data.get("frames", [])
    if frame_idx < 0 or frame_idx >= len(frames):
        return None
    raw_snaps = frames[frame_idx]
    if not raw_snaps:
        return None

    fw = max(float(frame_w), 1.0)
    fh = max(float(frame_h), 1.0)

    # 1. 映像フレーム内の検出ボックスを整理・傾き補正・行クラスタリング
    vid_dets: list[dict[str, Any]] = []
    for snap in raw_snaps:
        x1 = float(snap["x1"])
        y1 = float(snap["y1"])
        x2 = float(snap["x2"])
        y2 = float(snap["y2"])
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 1.0 or bh <= 1.0:
            continue
        vid_dets.append({
            "track_id": int(snap["track_id"]),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "w": bw,
            "h": bh,
            "cx": (x1 + x2) * 0.5,
            "cy": (y1 + y2) * 0.5,
        })
    if not vid_dets:
        return None

    # 2. 配置図上の全パネルを映像座標系へ投影し、対象パネルが画角近傍にあるか確認
    all_map_panels: list[dict[str, Any]] = []
    target_map_panel: dict[str, Any] | None = None
    for pid, item in panel_items.items():
        wx = float(getattr(item, "center_x"))
        wy = float(getattr(item, "center_y"))
        ww = float(getattr(item, "panel_width"))
        wh = float(getattr(item, "panel_height"))
        x1, y1, x2, y2 = project_map_box_to_video(
            wx, wy, ww, wh, fw, fh, drone_x, drone_y, drone_width, drone_height
        )
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        mp = {
            "panel_id": pid,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "w": max(1.0, x2 - x1),
            "h": max(1.0, y2 - y1),
            "cx": cx,
            "cy": cy,
            "in_view": _is_panel_in_view(x1, y1, x2, y2, fw, fh, min_vis_ratio=0.40),
        }
        all_map_panels.append(mp)
        if pid == target_panel_id:
            target_map_panel = mp

    if target_map_panel is None:
        return None
    if (
        target_map_panel["cx"] < -0.25 * fw
        or target_map_panel["cx"] > 1.25 * fw
        or target_map_panel["cy"] < -0.25 * fh
        or target_map_panel["cy"] > 1.25 * fh
    ):
        return None

    # 端判定のため画角周辺（±0.8倍）までの配置図パネルを抽出
    local_map_panels = [
        p
        for p in all_map_panels
        if -0.8 * fw <= p["cx"] <= 1.8 * fw and -0.8 * fh <= p["cy"] <= 1.8 * fh
    ]
    if target_map_panel not in local_map_panels:
        local_map_panels.append(target_map_panel)

    cx0, cy0 = fw * 0.5, fh * 0.5
    map_theta = _estimate_deskew_angle_rad([(p["cx"], p["cy"]) for p in local_map_panels])
    _apply_deskew_around_center(local_map_panels, map_theta, cx0, cy0)

    map_med_w = float(statistics.median(p["w"] for p in local_map_panels))
    map_med_h = float(statistics.median(p["h"] for p in local_map_panels))
    local_map_rows = _cluster_rows_2d(local_map_panels, map_med_h)
    map_pitch_x, map_pitch_y = _estimate_grid_pitches(local_map_rows, map_med_w, map_med_h)

    # 対象パネルが属する配置図の行・連続セグメント・上下ブロック範囲を特定
    t_row_idx = -1
    t_seg: list[dict[str, Any]] | None = None
    t_idx_in_seg = -1
    for r_idx, row in enumerate(local_map_rows):
        if any(p["panel_id"] == target_panel_id for p in row):
            t_row_idx = r_idx
            for seg in _split_row_into_segments(row, map_pitch_x):
                for idx_s, p in enumerate(seg):
                    if p["panel_id"] == target_panel_id:
                        t_seg = seg
                        t_idx_in_seg = idx_s
                        break
                if t_seg is not None:
                    break
            break

    if t_row_idx < 0 or t_seg is None or t_idx_in_seg < 0:
        return None

    # 同一ブロック内の行を上下へ展開（横方向に重なり、行間が通路未満のもの）
    block_row_segs: dict[int, list[dict[str, Any]]] = {t_row_idx: t_seg}
    row_gap_thresh = max(1.0, map_pitch_y * 2.6)

    r_start = t_row_idx
    ref_min_rx, ref_max_rx = t_seg[0]["rx"], t_seg[-1]["rx"]
    ref_ry = _row_mean_ry(t_seg)
    while r_start > 0:
        cand_row = local_map_rows[r_start - 1]
        cand_seg = _pick_overlapping_segment(cand_row, ref_min_rx, ref_max_rx, map_pitch_x)
        if cand_seg is None:
            break
        cand_ry = _row_mean_ry(cand_seg)
        if abs(ref_ry - cand_ry) > row_gap_thresh:
            break
        r_start -= 1
        block_row_segs[r_start] = cand_seg
        ref_min_rx, ref_max_rx, ref_ry = cand_seg[0]["rx"], cand_seg[-1]["rx"], cand_ry

    r_end = t_row_idx
    ref_min_rx, ref_max_rx = t_seg[0]["rx"], t_seg[-1]["rx"]
    ref_ry = _row_mean_ry(t_seg)
    while r_end + 1 < len(local_map_rows):
        cand_row = local_map_rows[r_end + 1]
        cand_seg = _pick_overlapping_segment(cand_row, ref_min_rx, ref_max_rx, map_pitch_x)
        if cand_seg is None:
            break
        cand_ry = _row_mean_ry(cand_seg)
        if abs(cand_ry - ref_ry) > row_gap_thresh:
            break
        r_end += 1
        block_row_segs[r_end] = cand_seg
        ref_min_rx, ref_max_rx, ref_ry = cand_seg[0]["rx"], cand_seg[-1]["rx"], cand_ry

    map_block_len = r_end - r_start + 1
    map_row_from_top = t_row_idx - r_start + 1
    map_row_from_bottom = r_end - t_row_idx + 1
    top_edge_visible = any(p["in_view"] for p in block_row_segs[r_start])
    bottom_edge_visible = any(p["in_view"] for p in block_row_segs[r_end])

    t_seg_slots, m_seg_total_slots = _assign_row_slots(t_seg, map_pitch_x)
    target_m_slot = t_seg_slots[t_idx_in_seg]
    map_col_from_left = target_m_slot + 1
    map_col_from_right = m_seg_total_slots - target_m_slot
    left_edge_visible = bool(t_seg[0]["in_view"])
    right_edge_visible = bool(t_seg[-1]["in_view"])

    # 3. 映像検出枠を傾き補正・行クラスタリング
    vid_theta = _estimate_deskew_angle_rad([(d["cx"], d["cy"]) for d in vid_dets])
    _apply_deskew_around_center(vid_dets, vid_theta, cx0, cy0)

    vid_med_w = float(statistics.median(d["w"] for d in vid_dets))
    vid_med_h = float(statistics.median(d["h"] for d in vid_dets))
    raw_vid_rows = _cluster_rows_2d(vid_dets, vid_med_h)
    vid_pitch_x, vid_pitch_y = _estimate_grid_pitches(raw_vid_rows, vid_med_w, vid_med_h)

    # 映像内に通路を隔てた複数ブロックが同時に映る場合は、対象セグメント付近のブロック側を採用
    t_seg_min_rx = t_seg[0]["rx"]
    t_seg_max_rx = t_seg[-1]["rx"]
    vid_rows: list[list[dict[str, Any]]] = []
    for vr in raw_vid_rows:
        segs = _split_row_into_segments(vr, vid_pitch_x)
        if len(segs) == 1:
            vid_rows.append(segs[0])
        else:
            chosen = _pick_overlapping_segment(
                vr, t_seg_min_rx, t_seg_max_rx, vid_pitch_x, allow_closest_fallback=True
            )
            if chosen:
                vid_rows.append(chosen)
    if not vid_rows:
        return None

    # 4. 配置図ブロック行 -> 映像行の対応付け
    v_row_idx = -1
    row_anchor = "shift_align"
    if top_edge_visible and bottom_edge_visible and len(vid_rows) == map_block_len:
        v_row_idx = map_row_from_top - 1
        row_anchor = "both_exact"
    elif top_edge_visible and not bottom_edge_visible and 0 <= map_row_from_top - 1 < len(vid_rows):
        v_row_idx = map_row_from_top - 1
        row_anchor = "top"
    elif bottom_edge_visible and not top_edge_visible and 0 <= len(vid_rows) - map_row_from_bottom < len(vid_rows):
        v_row_idx = len(vid_rows) - map_row_from_bottom
        row_anchor = "bottom"
    elif top_edge_visible and bottom_edge_visible:
        top_margin = min(d["y1"] for d in vid_rows[0])
        bot_margin = fh - max(d["y2"] for d in vid_rows[-1])
        edge_y_eps = max(8.0, 0.35 * vid_pitch_y)
        if top_margin < edge_y_eps <= bot_margin and 0 <= len(vid_rows) - map_row_from_bottom < len(vid_rows):
            v_row_idx = len(vid_rows) - map_row_from_bottom
            row_anchor = "bottom_margin"
        elif bot_margin < edge_y_eps <= top_margin and 0 <= map_row_from_top - 1 < len(vid_rows):
            v_row_idx = map_row_from_top - 1
            row_anchor = "top_margin"

    if v_row_idx < 0:
        vis_block_indices = [
            r for r in range(r_start, r_end + 1) if any(p["in_view"] for p in block_row_segs[r])
        ]
        if not vis_block_indices:
            vis_block_indices = list(range(r_start, r_end + 1))

        best_r_score: tuple[int, float] | None = None
        for cand_v in range(len(vid_rows)):
            dy_list: list[float] = []
            len_diffs: list[float] = []
            for mr in vis_block_indices:
                vr_i = cand_v + (mr - t_row_idx)
                if 0 <= vr_i < len(vid_rows):
                    m_seg = block_row_segs[mr]
                    m_vis_cnt = sum(1 for p in m_seg if p["in_view"]) or len(m_seg)
                    dy_list.append(abs(_row_mean_ry(vid_rows[vr_i]) - _row_mean_ry(m_seg)))
                    len_diffs.append(abs(len(vid_rows[vr_i]) - m_vis_cnt))
            if not dy_list:
                continue
            r_score = (-len(dy_list), (sum(dy_list) / len(dy_list)) + 0.12 * vid_pitch_y * (sum(len_diffs) / len(len_diffs)))
            if best_r_score is None or r_score < best_r_score:
                best_r_score = r_score
                v_row_idx = cand_v
        row_anchor = "shift_align"

    if v_row_idx < 0 or v_row_idx >= len(vid_rows):
        return None

    # 5. 対象行内のスロット番号から右から/左から何個目かを照合
    v_seg = vid_rows[v_row_idx]
    v_slots, v_total_slots = _assign_row_slots(v_seg, vid_pitch_x)
    slot_to_det = {s: d for s, d in zip(v_slots, v_seg)}

    target_v_slot, col_anchor = _find_best_horizontal_slot(
        target_m_slot=target_m_slot,
        t_seg_panels=t_seg,
        t_seg_slots=t_seg_slots,
        m_seg_total_slots=m_seg_total_slots,
        left_edge_visible=left_edge_visible,
        right_edge_visible=right_edge_visible,
        v_seg=v_seg,
        v_slots=v_slots,
        v_total_slots=v_total_slots,
        vid_pitch_x=vid_pitch_x,
        frame_w=fw,
    )

    if target_v_slot < 0 or target_v_slot >= v_total_slots:
        return None

    vid_row_from_top = v_row_idx + 1
    vid_row_from_bottom = len(vid_rows) - v_row_idx
    vid_col_from_left = target_v_slot + 1
    vid_col_from_right = v_total_slots - target_v_slot

    row_tag = f"下{vid_row_from_bottom}" if row_anchor.startswith("bottom") else f"上{vid_row_from_top}"
    col_tag = f"左{vid_col_from_left}" if col_anchor.startswith("left") else f"右{vid_col_from_right}"
    badge = f"{row_tag}/{col_tag}"

    common_info = {
        "badge": badge,
        "map_row_from_top": map_row_from_top,
        "map_row_from_bottom": map_row_from_bottom,
        "map_col_from_left": map_col_from_left,
        "map_col_from_right": map_col_from_right,
        "vid_row_from_top": vid_row_from_top,
        "vid_row_from_bottom": vid_row_from_bottom,
        "vid_col_from_left": vid_col_from_left,
        "vid_col_from_right": vid_col_from_right,
        "top_edge_visible": top_edge_visible,
        "bottom_edge_visible": bottom_edge_visible,
        "left_edge_visible": left_edge_visible,
        "right_edge_visible": right_edge_visible,
        "row_anchor": row_anchor,
        "col_anchor": col_anchor,
    }

    matched_det = slot_to_det.get(target_v_slot)
    if matched_det is not None:
        return {
            **common_info,
            "source": "grid_match",
            "track_id": int(matched_det["track_id"]),
            "x1": float(matched_det["x1"]),
            "y1": float(matched_det["y1"]),
            "x2": float(matched_det["x2"]),
            "y2": float(matched_det["y2"]),
        }

    # 行の途中が1枚欠損（YOLO未検出）している場合は前後の検出枠から補間
    s_left = max((s for s in v_slots if s < target_v_slot), default=None)
    s_right = min((s for s in v_slots if s > target_v_slot), default=None)
    if s_left is None or s_right is None:
        return None
    d_left = slot_to_det[s_left]
    d_right = slot_to_det[s_right]
    ratio = (target_v_slot - s_left) / float(s_right - s_left)
    cx = (1.0 - ratio) * d_left["cx"] + ratio * d_right["cx"]
    cy = (1.0 - ratio) * d_left["cy"] + ratio * d_right["cy"]
    w = (1.0 - ratio) * d_left["w"] + ratio * d_right["w"]
    h = (1.0 - ratio) * d_left["h"] + ratio * d_right["h"]

    return {
        **common_info,
        "source": "grid_interp",
        "track_id": None,
        "x1": cx - w * 0.5,
        "y1": cy - h * 0.5,
        "x2": cx + w * 0.5,
        "y2": cy + h * 0.5,
    }