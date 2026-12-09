from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from core.video import render_frame_overlays


class FrameSequenceWidget(QWidget):
    """
    動画ファイルを「画像の集まり（フレームシーケンス）」として扱う動画編集ソフト風ビューア。
    - フレーム番号指定での高速シーク・コマ送り/コマ戻し
    - 直近フレームのLRUキャッシュによる滑らかなスクラブ再生
    - 保存済み解析結果(analysis_data)のリアルタイムオーバーレイ描画（動画ファイル書き出し不要）
    """

    frame_changed = Signal(int, float)  # (frame_idx, timestamp_s)
    playback_state_changed = Signal(bool)  # is_playing

    def __init__(self, parent=None, cache_size: int = 120):
        super().__init__(parent)
        self.setMinimumHeight(380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: #14161a;")

        self.video_path: str | None = None
        self.cap: cv2.VideoCapture | None = None
        self.total_frames: int = 0
        self.fps: float = 30.0
        self.frame_width: int = 0
        self.frame_height: int = 0

        self.current_frame_idx: int = 0
        self._last_decoded_idx: int = -1
        self._cache_size = max(16, int(cache_size))
        self._frame_cache: OrderedDict[int, np.ndarray] = OrderedDict()

        self.analysis_data: dict[str, Any] | None = None
        self.app_config: dict[str, Any] = {}
        self.show_overlays: bool = True

        self.is_playing: bool = False
        self.playback_speed: float = 1.0

        self._play_timer = QTimer(self)
        self._play_timer.setTimerType(Qt.PreciseTimer)
        self._play_timer.timeout.connect(self._on_timer_tick)

        self._current_pixmap: QPixmap | None = None

    def close_video(self) -> None:
        self.pause()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_path = None
        self.total_frames = 0
        self.fps = 30.0
        self.frame_width = 0
        self.frame_height = 0
        self.current_frame_idx = 0
        self._last_decoded_idx = -1
        self._frame_cache.clear()
        self._current_pixmap = None
        self.update()

    def load_video(self, video_path: str) -> dict[str, Any]:
        self.close_video()
        path_obj = Path(video_path)
        if not path_obj.is_file():
            raise FileNotFoundError(f"動画ファイルが見つかりません: {video_path}")

        cap = cv2.VideoCapture(str(path_obj))
        if not cap.isOpened():
            raise ValueError(f"動画ファイルを開けませんでした: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total <= 0:
            # 稀にメタデータに総フレーム数が無い場合はカウント
            cnt = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                cnt += 1
            total = cnt
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.video_path = str(path_obj)
        self.cap = cap
        self.total_frames = max(0, total)
        self.fps = fps
        self.frame_width = w
        self.frame_height = h
        self.current_frame_idx = 0
        self._last_decoded_idx = -1

        if self.total_frames > 0:
            self.seek_frame(0, emit_signal=True)

        return {
            "fps": self.fps,
            "width": self.frame_width,
            "height": self.frame_height,
            "total_frames": self.total_frames,
        }

    def set_analysis_data(self, analysis_data: dict[str, Any] | None, app_config: dict[str, Any]) -> None:
        self.analysis_data = analysis_data
        self.app_config = app_config
        self.refresh_current_frame()

    def set_app_config(self, app_config: dict[str, Any]) -> None:
        self.app_config = app_config
        self.refresh_current_frame()

    def set_show_overlays(self, enabled: bool) -> None:
        self.show_overlays = bool(enabled)
        self.refresh_current_frame()

    def _get_raw_frame(self, frame_idx: int) -> np.ndarray | None:
        if self.cap is None or self.total_frames <= 0:
            return None

        idx = max(0, min(int(frame_idx), self.total_frames - 1))
        if idx in self._frame_cache:
            frame = self._frame_cache.pop(idx)
            self._frame_cache[idx] = frame
            return frame

        # 直前フレームの次のフレームならシーク不要で高速に連続読み出し
        if idx != self._last_decoded_idx + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)

        ok, frame = self.cap.read()
        if not ok or frame is None:
            # フォールバック再シーク
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = self.cap.read()
            if not ok or frame is None:
                return None

        self._last_decoded_idx = idx
        self._frame_cache[idx] = frame
        while len(self._frame_cache) > self._cache_size:
            self._frame_cache.popitem(last=False)
        return frame

    def refresh_current_frame(self) -> None:
        if self.cap is None or self.total_frames <= 0:
            self._current_pixmap = None
            self.update()
            return

        raw_bgr = self._get_raw_frame(self.current_frame_idx)
        if raw_bgr is None:
            return

        if self.show_overlays and self.analysis_data is not None:
            disp_bgr = render_frame_overlays(raw_bgr, self.current_frame_idx, self.analysis_data, self.app_config)
        else:
            disp_bgr = raw_bgr

        rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
        self._current_pixmap = QPixmap.fromImage(qimg)
        self.update()

    def seek_frame(self, frame_idx: int, emit_signal: bool = True) -> None:
        if self.total_frames <= 0:
            return
        clamped = max(0, min(int(frame_idx), self.total_frames - 1))
        self.current_frame_idx = clamped
        self.refresh_current_frame()
        if emit_signal:
            self.frame_changed.emit(self.current_frame_idx, self.current_frame_idx / max(self.fps, 1e-6))

    def seek_time_s(self, time_s: float, emit_signal: bool = True) -> None:
        if self.total_frames <= 0:
            return
        target_frame = int(round(float(time_s) * self.fps))
        self.seek_frame(target_frame, emit_signal=emit_signal)

    def step_forward(self, steps: int = 1) -> None:
        if self.total_frames <= 0:
            return
        self.pause()
        self.seek_frame(self.current_frame_idx + steps, emit_signal=True)

    def step_backward(self, steps: int = 1) -> None:
        if self.total_frames <= 0:
            return
        self.pause()
        self.seek_frame(self.current_frame_idx - steps, emit_signal=True)

    def play(self) -> None:
        if self.cap is None or self.total_frames <= 0:
            return
        if self.current_frame_idx >= self.total_frames - 1:
            self.current_frame_idx = 0
        self.is_playing = True
        self._update_timer_interval()
        self._play_timer.start()
        self.playback_state_changed.emit(True)

    def pause(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
        if self.is_playing:
            self.is_playing = False
            self.playback_state_changed.emit(False)

    def toggle_play_pause(self) -> None:
        if self.is_playing:
            self.pause()
        else:
            self.play()

    def set_playback_speed(self, speed: float) -> None:
        self.playback_speed = max(0.1, float(speed))
        if self.is_playing:
            self._update_timer_interval()

    def _update_timer_interval(self) -> None:
        effective_fps = max(1.0, self.fps * self.playback_speed)
        interval_ms = max(8, int(round(1000.0 / effective_fps)))
        self._play_timer.setInterval(interval_ms)

    def _on_timer_tick(self) -> None:
        if not self.is_playing or self.total_frames <= 0:
            self.pause()
            return
        next_idx = self.current_frame_idx + 1
        if next_idx >= self.total_frames:
            self.pause()
            return
        self.seek_frame(next_idx, emit_signal=True)

    def get_displayed_video_height(self) -> float:
        """現在ビューア上に描画されている映像の実際の縦幅(px)を返す"""
        if self._current_pixmap is not None and not self._current_pixmap.isNull():
            scaled = self._current_pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            if scaled.height() > 0:
                return float(scaled.height())
        return float(max(1, self.height()))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), Qt.black)

        if self._current_pixmap is None or self._current_pixmap.isNull():
            painter.setPen(Qt.lightGray)
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "新規プロジェクトを作成、または既存のプロジェクトフォルダを開いてください",
            )
            painter.end()
            return

        target_size = self.size()
        scaled = self._current_pixmap.scaled(target_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x = (target_size.width() - scaled.width()) // 2
        y = (target_size.height() - scaled.height()) // 2
        painter.drawPixmap(x, y, scaled)
        painter.end()
