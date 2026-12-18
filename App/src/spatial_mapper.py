from __future__ import annotations

import bisect
import csv
import math
from pathlib import Path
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