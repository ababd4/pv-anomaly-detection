from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import time
from typing import Any

import cv2
from PySide6.QtCore import QRectF, QTimer, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from core.video import normalize_cls_label
from spatial_mapper import normalize_panel_category


class FrameSequenceWidget(QWidget):
    """
    動画ファイルをフレーム列として扱い、高速シーク・コマ送り・LRUキャッシュ・
    解析枠オーバーレイ・右クリック選択パネルのハイライト描画を行うビューア。
    ※ オーバーレイとハイライトはプレビュー表示層のみで描画するため、出力動画には反映されない。
    """

    frame_changed = Signal(int, float)       # (frame_idx, time_s)
    playback_state_changed = Signal(bool)    # (is_playing)

    _CATEGORY_COLORS = {
        "normal": QColor(34, 197, 94),       # 薄めの緑枠（通常パネル）
        "cluster": QColor(239, 68, 68),      # 赤
        "hotspot": QColor(34, 197, 94),      # 緑
        "crack": QColor(234, 179, 8),        # 黄
    }

    def __init__(self, parent=None, cache_max_frames: int = 120):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

        self._cap: cv2.VideoCapture | None = None
        self._cap_next_idx: int = -1
        self._video_path: str = ""

        self.video_width: int = 0
        self.video_height: int = 0
        self.fps: float = 30.0
        self.total_frames: int = 0
        self.current_frame_idx: int = 0

        self._cache_max_frames: int = max(8, int(cache_max_frames))
        self._frame_cache: OrderedDict[int, QImage] = OrderedDict()
        self._current_qimg: QImage | None = None
        self._last_draw_rect: QRectF = QRectF()

        self.analysis_data: dict[str, Any] | None = None
        self.app_config: dict[str, Any] = {}
        self._anomaly_labels: set[str] = {"cluster_disconnection", "hotspot", "crack"}
        self.show_overlays: bool = True

        # 右クリック選択パネルの映像上ハイライト枠（出力動画には非反映）
        self._highlight_boxes: list[dict[str, Any]] = []

        # 再生タイマー
        self._is_playing: bool = False
        self._playback_speed: float = 1.0
        self._play_anchor_wall: float = 0.0
        self._play_anchor_frame: int = 0
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(16)
        self._playback_timer.timeout.connect(self._on_playback_tick)

    # -----------------------------------------------------------------
    # 動画読込・解放
    # -----------------------------------------------------------------
    def load_video(self, video_path: str | Path) -> dict[str, Any]:
        self.pause()
        self._release_capture()
        self._frame_cache.clear()
        self._highlight_boxes = []
        self._current_qimg = None
        self.current_frame_idx = 0

        path_str = str(video_path)
        cap = cv2.VideoCapture(path_str)
        if not cap.isOpened():
            raise RuntimeError(f"動画ファイルを開けませんでした: {path_str}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 1e-6:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        self._cap = cap
        self._cap_next_idx = 0
        self._video_path = path_str
        self.video_width = width
        self.video_height = height
        self.fps = fps
        self.total_frames = max(0, total_frames)

        if self.total_frames > 0:
            self._current_qimg = self._read_frame_from_cap(0)
            if self._current_qimg is not None and (self.video_width <= 0 or self.video_height <= 0):
                self.video_width = self._current_qimg.width()
                self.video_height = self._current_qimg.height()

        self.update()
        duration_s = (self.total_frames / self.fps) if self.fps > 0 else 0.0
        return {
            "path": path_str,
            "width": self.video_width,
            "height": self.video_height,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "duration_s": duration_s,
        }

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._cap_next_idx = -1

    def closeEvent(self, event) -> None:
        self.pause()
        self._release_capture()
        super().closeEvent(event)

    # -----------------------------------------------------------------
    # 設定・解析データ・ハイライト設定
    # -----------------------------------------------------------------
    def set_app_config(self, config: dict[str, Any] | None) -> None:
        self.app_config = dict(config) if isinstance(config, dict) else {}
        raw_labels = self.app_config.get("voting", {}).get(
            "anomaly_labels", ["cluster_disconnection", "hotspot", "crack"]
        )
        self._anomaly_labels = {
            str(normalize_cls_label(str(lbl))) for lbl in raw_labels if lbl is not None
        }
        self.refresh_current_frame()

    def set_analysis_data(
        self,
        analysis_data: dict[str, Any] | None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.analysis_data = analysis_data
        if config is not None:
            self.set_app_config(config)
        else:
            self.refresh_current_frame()

    def set_show_overlays(self, show: bool) -> None:
        self.show_overlays = bool(show)
        self.refresh_current_frame()

    def set_highlight_boxes(self, boxes: list[dict[str, Any]] | None) -> None:
        self._highlight_boxes = list(boxes) if boxes else []
        self.update()

    def clear_highlight_boxes(self) -> None:
        if not self._highlight_boxes:
            return
        self._highlight_boxes = []
        self.update()

    def refresh_current_frame(self) -> None:
        if self.total_frames > 0 and self._current_qimg is None:
            self._current_qimg = self._read_frame_from_cap(self.current_frame_idx)
        self.update()

    def get_displayed_video_height(self) -> float:
        if not self._last_draw_rect.isEmpty():
            return float(self._last_draw_rect.height())
        if self.video_width > 0 and self.video_height > 0:
            return float(self._compute_draw_rect(self.video_width, self.video_height).height())
        return float(self.height())

    # -----------------------------------------------------------------
    # 再生・シーク・コマ送り
    # -----------------------------------------------------------------
    def set_playback_speed(self, speed: float) -> None:
        self._playback_speed = max(0.1, float(speed))
        if self._is_playing:
            self._play_anchor_wall = time.perf_counter()
            self._play_anchor_frame = self.current_frame_idx

    def play(self) -> None:
        if self._cap is None or self.total_frames <= 0 or self._is_playing:
            return
        if self.current_frame_idx >= self.total_frames - 1:
            self.seek_frame(0, emit_signal=True)
        self._is_playing = True
        self._play_anchor_wall = time.perf_counter()
        self._play_anchor_frame = self.current_frame_idx
        self._playback_timer.start()
        self.playback_state_changed.emit(True)

    def pause(self) -> None:
        if not self._is_playing:
            return
        self._is_playing = False
        self._playback_timer.stop()
        self.playback_state_changed.emit(False)

    def toggle_play_pause(self) -> None:
        if self._is_playing:
            self.pause()
        else:
            self.play()

    def step_forward(self, steps: int = 1) -> None:
        if self.total_frames <= 0:
            return
        self.pause()
        self.seek_frame(self.current_frame_idx + int(steps), emit_signal=True)

    def step_backward(self, steps: int = 1) -> None:
        if self.total_frames <= 0:
            return
        self.pause()
        self.seek_frame(self.current_frame_idx - int(steps), emit_signal=True)

    def seek_time_s(self, time_s: float, emit_signal: bool = True) -> None:
        if self.total_frames <= 0:
            return
        target_idx = int(round(max(0.0, float(time_s)) * self.fps))
        self.seek_frame(target_idx, emit_signal=emit_signal)

    def seek_frame(self, frame_idx: int, emit_signal: bool = True, *, _from_timer: bool = False) -> None:
        if self.total_frames <= 0:
            return
        clamped = max(0, min(self.total_frames - 1, int(frame_idx)))
        qimg = self._read_frame_from_cap(clamped)
        if qimg is not None:
            self._current_qimg = qimg
            self.current_frame_idx = clamped
        elif _from_timer:
            self.pause()
            return
        else:
            self.current_frame_idx = clamped

        if self._is_playing and not _from_timer:
            self._play_anchor_wall = time.perf_counter()
            self._play_anchor_frame = self.current_frame_idx

        self.update()
        if emit_signal:
            time_s = self.current_frame_idx / max(self.fps, 1e-6)
            self.frame_changed.emit(self.current_frame_idx, time_s)

    def _on_playback_tick(self) -> None:
        if not self._is_playing or self.total_frames <= 0:
            return
        elapsed = max(0.0, time.perf_counter() - self._play_anchor_wall)
        target_idx = self._play_anchor_frame + int(elapsed * self.fps * self._playback_speed)
        if target_idx >= self.total_frames - 1:
            self.seek_frame(self.total_frames - 1, emit_signal=True, _from_timer=True)
            self.pause()
            return
        if target_idx > self.current_frame_idx:
            self.seek_frame(target_idx, emit_signal=True, _from_timer=True)

    def _read_frame_from_cap(self, frame_idx: int) -> QImage | None:
        if self._cap is None or not self._cap.isOpened():
            return None
        cached = self._frame_cache.get(frame_idx)
        if cached is not None:
            self._frame_cache.move_to_end(frame_idx)
            return cached

        if self._cap_next_idx != frame_idx:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
            self._cap_next_idx = frame_idx

        ok, frame_bgr = self._cap.read()
        if not ok or frame_bgr is None:
            return None
        self._cap_next_idx = frame_idx + 1

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format_RGB888).copy()

        self._frame_cache[frame_idx] = qimg
        self._frame_cache.move_to_end(frame_idx)
        while len(self._frame_cache) > self._cache_max_frames:
            self._frame_cache.popitem(last=False)
        return qimg

    # -----------------------------------------------------------------
    # 描画処理（元フレーム -> 解析枠オーバーレイ -> ハイライト枠）
    # -----------------------------------------------------------------
    def _compute_draw_rect(self, img_w: int, img_h: int) -> QRectF:
        vw = float(self.width())
        vh = float(self.height())
        if vw <= 0.0 or vh <= 0.0 or img_w <= 0 or img_h <= 0:
            return QRectF()
        scale = min(vw / float(img_w), vh / float(img_h))
        dw = float(img_w) * scale
        dh = float(img_h) * scale
        ox = (vw - dw) * 0.5
        oy = (vh - dh) * 0.5
        return QRectF(ox, oy, dw, dh)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#0f172a"))

        if self._current_qimg is None:
            self._last_draw_rect = QRectF()
            painter.setPen(QColor("#94a3b8"))
            painter.drawText(self.rect(), Qt.AlignCenter, "動画が読み込まれていません")
            painter.end()
            return

        img_w = self._current_qimg.width()
        img_h = self._current_qimg.height()
        dst_rect = self._compute_draw_rect(img_w, img_h)
        self._last_draw_rect = dst_rect
        painter.drawImage(dst_rect, self._current_qimg)

        if self.show_overlays:
            self._draw_analysis_overlays(painter, float(img_w), float(img_h), dst_rect)

        # ハイライト枠は「解析枠表示」のON/OFFに関わらず最前面に表示する
        self._draw_highlight_boxes(painter, float(img_w), float(img_h), dst_rect)
        painter.end()

    def _resolve_overlay_label(self, snap: dict[str, Any], tracks: dict[str, Any]) -> tuple[str, str]:
        tid_str = str(snap.get("track_id", ""))
        tinfo = tracks.get(tid_str, {}) if isinstance(tracks, dict) else {}
        raw = None
        if isinstance(tinfo, dict):
            raw = tinfo.get("confirmed_label") or tinfo.get("winner_label")
        if not raw:
            raw = snap.get("snap_label") or "normal"
        raw_norm = str(normalize_cls_label(str(raw)) or "normal")
        cat = normalize_panel_category(raw_norm)
        if raw_norm in self._anomaly_labels and cat == "normal":
            cat = "cluster"
        return raw_norm, cat

    def _draw_analysis_overlays(
        self,
        painter: QPainter,
        img_w: float,
        img_h: float,
        dst_rect: QRectF,
    ) -> None:
        if self.analysis_data is None or img_w <= 0 or img_h <= 0 or dst_rect.isEmpty():
            return
        frames = self.analysis_data.get("frames", [])
        if not (0 <= self.current_frame_idx < len(frames)):
            return
        snaps = frames[self.current_frame_idx]
        if not snaps:
            return

        tracks = self.analysis_data.get("tracks", {})
        sx = dst_rect.width() / img_w
        sy = dst_rect.height() / img_h

        font = QFont(painter.font())
        font.setPointSize(9)
        font.setBold(True)
        fm = QFontMetrics(font)

        painter.save()
        painter.setClipRect(dst_rect)
        painter.setFont(font)

        anomaly_items: list[tuple[QRectF, str, QColor]] = []

        # 先に通常パネルの細い枠を描画
        for snap in snaps:
            raw_lbl, cat = self._resolve_overlay_label(snap, tracks)
            x1 = dst_rect.left() + float(snap["x1"]) * sx
            y1 = dst_rect.top() + float(snap["y1"]) * sy
            x2 = dst_rect.left() + float(snap["x2"]) * sx
            y2 = dst_rect.top() + float(snap["y2"]) * sy
            rect = QRectF(x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1))

            if cat == "normal":
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(self._CATEGORY_COLORS["normal"], 1.2))
                painter.drawRect(rect)
            else:
                color = self._CATEGORY_COLORS.get(cat, QColor(239, 68, 68))
                anomaly_items.append((rect, raw_lbl, color))

        # 異常パネルの枠とラベルを通常パネルより手前に描画
        for rect, raw_lbl, color in anomaly_items:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(color, 2.2))
            painter.drawRect(rect)

            tw = fm.horizontalAdvance(raw_lbl) + 8
            th = fm.height() + 2
            bx = max(dst_rect.left(), min(rect.left(), dst_rect.right() - tw))
            by = rect.top() - th
            if by < dst_rect.top():
                by = rect.top()
            bg_rect = QRectF(bx, by, tw, th)
            painter.fillRect(bg_rect, QColor(15, 23, 42, 215))
            painter.setPen(color)
            painter.drawText(bg_rect, Qt.AlignCenter, raw_lbl)

        painter.restore()

    def _draw_highlight_boxes(
        self,
        painter: QPainter,
        img_w: float,
        img_h: float,
        dst_rect: QRectF,
    ) -> None:
        if not self._highlight_boxes or img_w <= 0 or img_h <= 0 or dst_rect.isEmpty():
            return

        sx = dst_rect.width() / img_w
        sy = dst_rect.height() / img_h

        font = QFont(painter.font())
        font.setPointSize(10)
        font.setBold(True)
        fm = QFontMetrics(font)

        painter.save()
        painter.setClipRect(dst_rect)
        painter.setFont(font)

        for box in self._highlight_boxes:
            x1 = dst_rect.left() + float(box["x1"]) * sx
            y1 = dst_rect.top() + float(box["y1"]) * sy
            x2 = dst_rect.left() + float(box["x2"]) * sx
            y2 = dst_rect.top() + float(box["y2"]) * sy
            rect = QRectF(x1, y1, max(2.0, x2 - x1), max(2.0, y2 - y1))

            color = QColor(str(box.get("color_hex", "#00e5ff")))
            fill = QColor(color)
            fill.setAlpha(55)
            pen_style = Qt.SolidLine if box.get("source") == "track" else Qt.DashLine

            # 外側の暗い縁取りで明るい熱画像上でも視認しやすくする
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 190), 5.0, pen_style))
            painter.drawRect(rect)

            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(color, 3.0, pen_style))
            painter.drawRect(rect)

            label = str(box.get("label", ""))
            if label:
                tw = fm.horizontalAdvance(label) + 10
                th = fm.height() + 4
                lx = max(dst_rect.left(), min(rect.left(), dst_rect.right() - tw))
                ly = rect.top() - th - 2.0
                if ly < dst_rect.top():
                    ly = rect.bottom() + 2.0
                if ly + th > dst_rect.bottom():
                    ly = max(dst_rect.top(), rect.top())
                bg_rect = QRectF(lx, ly, tw, th)
                painter.fillRect(bg_rect, QColor(15, 23, 42, 230))
                painter.setPen(QPen(color, 1.5))
                painter.drawRect(bg_rect)
                painter.setPen(color)
                painter.drawText(bg_rect, Qt.AlignCenter, label)

        painter.restore()