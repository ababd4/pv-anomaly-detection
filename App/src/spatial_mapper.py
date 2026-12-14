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
    重み付けや加重平均などの補正を行わず、各フレームで検出された生の投影座標と
    CSV由来のパネル座標を直接照合し、track_id ごとに最も最短距離となったパネルを特定する。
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

    # tid -> (最短距離, パネルID, 検出X, 検出Y, フレーム番号)
    best_match_by_tid: dict[int, tuple[float, str, float, float, int]] = {}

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

            for pid, item in panel_items.items():
                dist = math.hypot(float(item.center_x) - wx, float(item.center_y) - wy)
                current_best = best_match_by_tid.get(tid)
                if current_best is None or dist < current_best[0]:
                    best_match_by_tid[tid] = (dist, pid, wx, wy, f_idx)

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

    iou = inter_area / union_area
    iomin = inter_area / min_area
    return iou, iomin


def generate_panel_layout_csv(
    analysis_data: dict[str, Any] | None,
    sim_by_frame: dict[int, tuple[float, float]],
    sim_times: list[float],
    sim_data: list[dict[str, float]],
    drone_width: float,
    drone_height: float,
    anomaly_labels: set[str],
    output_csv_path: Path,
    overlap_iou_thresh: float = 0.35,
    overlap_iomin_thresh: float = 0.50,
) -> tuple[list[dict[str, Any]], int]:
    """
    [Debugモード用: 動画解析完了時に実行]
    全フレームの物体追跡結果から配置図パネル群を生成し、
    1. パネル範囲が大きくかぶっている重複パネルを除外（IoU / IoMin 判定）
    2. 行（段）ごとに左から何枚目・右から何枚目かを採番してIDに付与
    3. 異常判定されたパネルのカテゴリ（Type）を記録してCSVへ保存する。

    Returns:
        (生成された有効パネル辞書のリスト, 重複により除外されたパネル数)
    """
    if analysis_data is None or not sim_data:
        return [], 0

    frames: list[list[dict[str, Any]]] = analysis_data.get("frames", [])
    if not frames:
        return [], 0

    meta = analysis_data.get("video_meta", {})
    fps = float(meta.get("fps", 30.0)) or 30.0
    frame_w = float(meta.get("width", 640))
    frame_h = float(meta.get("height", 512))
    tracks: dict[str, Any] = analysis_data.get("tracks", {})

    norm_anomaly_set = {normalize_panel_category(lbl) for lbl in anomaly_labels}
    norm_anomaly_set.discard("normal")

    # 1. 全フレームからトラックごとの代表位置（最も画角中央に近い生の投影矩形）と観測情報を収集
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
            x1, y1, x2, y2 = float(snap["x1"]), float(snap["y1"]), float(snap["x2"]), float(snap["y2"])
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

            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            center_dist = math.hypot((cx / max(frame_w, 1.0)) - 0.5, (cy / max(frame_h, 1.0)) - 0.5)

            snap_lbl_raw = snap.get("snap_label")
            snap_cat = normalize_panel_category(snap_lbl_raw) if snap_lbl_raw else "normal"

            state = tracked_states.get(tid)
            if state is None:
                tracked_states[tid] = {
                    "track_id": tid,
                    "center_x": wx,
                    "center_y": wy,
                    "width": max(1.0, ww),
                    "height": max(1.0, wh),
                    "best_center_dist": center_dist,
                    "best_frame": f_idx,
                    "sample_count": 1,
                    "latest_anomaly_cat": snap_cat if snap_cat in norm_anomaly_set else None,
                    "latest_anomaly_raw": str(snap_lbl_raw) if snap_cat in norm_anomaly_set else None,
                }
            else:
                state["sample_count"] += 1
                if center_dist < state["best_center_dist"]:
                    state["center_x"] = wx
                    state["center_y"] = wy
                    state["width"] = max(1.0, ww)
                    state["height"] = max(1.0, wh)
                    state["best_center_dist"] = center_dist
                    state["best_frame"] = f_idx
                if snap_cat in norm_anomaly_set:
                    state["latest_anomaly_cat"] = snap_cat
                    state["latest_anomaly_raw"] = str(snap_lbl_raw)

    # 2. 各トラックの診断カテゴリを確定
    candidates: list[dict[str, Any]] = []
    for tid, st in tracked_states.items():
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
            "center_x": st["center_x"],
            "center_y": st["center_y"],
            "width": st["width"],
            "height": st["height"],
            "category": category,
            "raw_label": raw_label,
            "confirmed": is_confirmed,
            "best_frame": int(st["best_frame"]),
            "sample_count": int(st["sample_count"]),
            "best_center_dist": float(st["best_center_dist"]),
        })

    # 3. パネル範囲が大きくかぶっている場合の重複除外（NMS）
    #    優先順位: 確定異常 > 未確定異常 > 観測フレーム数が多い > 画角中央に近い
    candidates.sort(
        key=lambda c: (
            1 if c["confirmed"] else 0,
            1 if c["category"] != "normal" else 0,
            c["sample_count"],
            -c["best_center_dist"],
        ),
        reverse=True,
    )

    filtered: list[dict[str, Any]] = []
    excluded_count = 0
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
            if iou >= overlap_iou_thresh or iomin >= overlap_iomin_thresh:
                overlapped_target = kept
                break

        if overlapped_target is not None:
            excluded_count += 1
            # 除外側に異常判定があり、残す側が正常の場合は異常見逃しを防ぐため引き継ぐ
            if overlapped_target["category"] == "normal" and cand["category"] != "normal":
                overlapped_target["category"] = cand["category"]
                overlapped_target["raw_label"] = cand["raw_label"]
                overlapped_target["confirmed"] = cand["confirmed"]
            continue

        filtered.append(cand)

    if not filtered:
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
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
                ],
            )
            writer.writeheader()
        return [], excluded_count

    # 4. 段（行）ごとにグルーピングし、「左から何枚目」「右から何枚目」を採番してID付与
    avg_h = sum(p["height"] for p in filtered) / len(filtered)
    row_y_thresh = max(avg_h * 0.65, 1.0)

    # 配置図は Y軸上向きのため、Yが大きい順（画面の上段から下段）に並べる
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

    # 各行（段）を上から順に確定し、行内は左から右（X昇順）にソート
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
                "raw_label": p["raw_label"],
                "confirmed": bool(p["confirmed"]),
            })

    # 5. プロジェクトフォルダへ配置図CSVを書き出し
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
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
    ]
    with open(output_csv_path, mode="w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for rec in final_records:
            writer.writerow({k: rec[k] for k in fieldnames})

    return final_records, excluded_count