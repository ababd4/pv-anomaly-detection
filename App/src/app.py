import argparse
import bisect
import csv
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import PySide6
from PySide6.QtCore import QObject, QRectF, QThread, QTimer, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QKeySequence,
    QPainter,
    QPageSize,
    QPdfWriter,
    QPen,
    QShortcut,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from anomaly_clip_exporter import export_anomaly_track_videos
from config_manager import load_app_config, save_app_config
from core.video import normalize_cls_label
from frame_player import FrameSequenceWidget
from project_manager import ProjectManager, ProjectState
from settings_dialog import SettingsDialog
from spatial_mapper import (
    generate_panel_layout_csv,
    get_live_frame_anomalies,
    map_anomalies_to_nearest_panels,
    match_panel_on_video_frame,   # ← 追加
    normalize_panel_category,
    project_map_box_to_video,     # ← 未追加ならこちらも追加
)
from worker import AnalysisProcessWorker, ExportVideoWorker, LocationProcessWorker

# =====================================================================
# 定数設定
# =====================================================================
WINDOW_WIDTH = 1660
WINDOW_HEIGHT = 860

PANEL_WIDTH_ID1 = 75
PANEL_HEIGHT_ID1 = 40
PANEL_WIDTH_ID2 = 24
PANEL_HEIGHT_ID2 = 12.8

DRONE_WIDTH_ID1 = 1184.192004
DRONE_HEIGHT_ID1 = 1494.789126
DRONE_WIDTH_ID2 = 380.0
DRONE_HEIGHT_ID2 = 500.0

BASE_DIR = Path(__file__).resolve().parent
APP_DIR = BASE_DIR.parent
DEFAULT_PROJECTS_DIR = APP_DIR / "Project"
DEFAULT_OUTPUT_DIR = APP_DIR / "Output"

PANEL_ID1_PATH = str(APP_DIR / "data" / "ID1.csv")
PANEL_ID2_1_PATH = str(APP_DIR / "data" / "ID2_1.csv")
PANEL_ID2_2_PATH = str(APP_DIR / "data" / "ID2_2.csv")
TIMESTAMP_CSV_PATH_ID1 = str(APP_DIR / "data" / "time_stamp1.csv")
TIMESTAMP_CSV_PATH_ID2 = str(APP_DIR / "data" / "time_stamp2.csv")

AUTO_GENERATED_LAYOUT_FILENAME = "auto_generated_layout.csv"

DEFAULT_AUTO_LAYOUT_PARAMS = {
    "agg_method": "median",          # "median" | "mean" | "trimmed_mean"
    "min_frames": 5,                 # ROI内での最小検知フレーム数
    "center_crop_ratio": 0.75,
    "enable_outlier_filter": True,
    "intra_track_mad_k": 2.5,
    "size_ratio_min": 0.50,
    "size_ratio_max": 1.80,
    "isolation_dist_factor": 3.0,
    "overlap_center_ratio": 0.50,
    "overlap_iou_thresh": 0.35,
    "overlap_iomin_thresh": 0.50,
}

CATEGORY_LABELS_JP = {
    "normal": "正常",
    "cluster": "クラスタ断線",
    "hotspot": "ホットスポット",
    "crack": "クラック",
}

TOP_SUBBAR_HEIGHT = 38
BOTTOM_SUBBAR_HEIGHT = 40


def format_seconds_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


# =====================================================================
# Debugモード専用: 異常パネルID別動画出力ワーカー
# =====================================================================
class AnomalyTrackVideoWorker(QThread):
    info_signal = Signal(str)
    progress_signal = Signal(int, int, str)
    finished_signal = Signal(list, str, float)
    error_signal = Signal(str)

    def __init__(
        self,
        video_path: str,
        output_dir: str,
        analysis_data: dict[str, Any],
        anomaly_labels: set[str],
        panel_id_by_track: dict[int, str],
        debug_mode: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.video_path = video_path
        self.output_dir = output_dir
        self.analysis_data = analysis_data
        self.anomaly_labels = anomaly_labels
        self.panel_id_by_track = panel_id_by_track
        self.debug_mode = debug_mode

    def run(self):
        try:
            summary_rows, out_dir, elapsed = export_anomaly_track_videos(
                video_path=self.video_path,
                output_dir=self.output_dir,
                analysis_data=self.analysis_data,
                anomaly_labels=self.anomaly_labels,
                panel_id_by_track=self.panel_id_by_track,
                debug_mode=self.debug_mode,
                progress_cb=lambda cur, tot, stage: self.progress_signal.emit(cur, tot, stage),
                log_cb=lambda msg: self.info_signal.emit(msg),
            )
            self.finished_signal.emit(summary_rows, str(out_dir), elapsed)
        except Exception as e:
            self.error_signal.emit(str(e))


# =====================================================================
# 新規プロジェクト作成ダイアログ
# =====================================================================
class NewProjectDialog(QDialog):
    def __init__(self, default_parent_dir: Path, current_map: str = "電気所1,2", parent=None):
        super().__init__(parent)
        self.setWindowTitle("新規プロジェクト作成")
        self.resize(560, 230)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        default_name = f"PV_Project_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.edit_name = QLineEdit(default_name)
        form.addRow("プロジェクト名:", self.edit_name)

        self.edit_parent_dir = QLineEdit(str(default_parent_dir))
        btn_dir = QPushButton("参照...")
        btn_dir.clicked.connect(self._browse_parent_dir)
        row_dir = QHBoxLayout()
        row_dir.addWidget(self.edit_parent_dir)
        row_dir.addWidget(btn_dir)
        form.addRow("保存先フォルダ:", row_dir)

        self.edit_video_path = QLineEdit()
        self.edit_video_path.setPlaceholderText("解析対象の .mp4 ファイルを選択してください")
        btn_video = QPushButton("動画選択...")
        btn_video.clicked.connect(self._browse_video)
        row_video = QHBoxLayout()
        row_video.addWidget(self.edit_video_path)
        row_video.addWidget(btn_video)
        form.addRow("動画ファイル (.mp4):", row_video)

        self.combo_map = QComboBox()
        self.combo_map.addItems(["電気所1,2", "電気所3,4"])
        idx = self.combo_map.findText(current_map)
        if idx >= 0:
            self.combo_map.setCurrentIndex(idx)
        form.addRow("対象配置図:", self.combo_map)

        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("作成して開く")
        buttons.button(QDialogButtonBox.Cancel).setText("キャンセル")
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_parent_dir(self):
        d = QFileDialog.getExistingDirectory(self, "プロジェクト保存先フォルダを選択", self.edit_parent_dir.text())
        if d:
            self.edit_parent_dir.setText(d)

    def _browse_video(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "動画ファイルを開く", "", "動画ファイル (*.mp4 *.avi *.mov);;すべてのファイル (*)"
        )
        if f:
            self.edit_video_path.setText(f)

    def _validate_and_accept(self):
        if not self.edit_name.text().strip():
            QMessageBox.warning(self, "入力エラー", "プロジェクト名を入力してください。")
            return
        if not self.edit_parent_dir.text().strip():
            QMessageBox.warning(self, "入力エラー", "保存先フォルダを指定してください。")
            return
        vpath = self.edit_video_path.text().strip()
        if not vpath or not Path(vpath).is_file():
            QMessageBox.warning(self, "入力エラー", "有効な動画ファイル(.mp4)を選択してください。")
            return
        self.accept()

    def get_values(self) -> tuple[Path, str, str, str]:
        return (
            Path(self.edit_parent_dir.text().strip()),
            self.edit_name.text().strip(),
            self.edit_video_path.text().strip(),
            self.combo_map.currentText(),
        )


# =====================================================================
# 配置図ビュー・パネルアイテム
# =====================================================================
class SolarPanelView(QGraphicsView):
    """
    操作可能なソーラーパネル表示用ビュー（ズーム・即時ドラッグ移動・回転・Y軸反転保持フィット）
    - 左クリック（パネル上）: 映像範囲・異常枠などのオーバーレイを透過して1回目からパネルクラスを変更
    - 左ドラッグ（パネル以外）: 待ち時間なしですぐにドラッグ移動（パン）
    - 右クリック（パネル上）: オーバーレイを透過して該当パネルへ映像ジャンプ
    """

    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setMinimumHeight(380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: #f8fafc; border: 1px solid #cbd5e1;")

        self.is_panning = False
        self.pan_start_pos = None
        self.current_rotation = 0

    def _find_panel_at(self, view_pos) -> "SolarPanelItem | None":
        # 映像範囲枠や異常オーバーレイの下にある SolarPanelItem を確実に取得する
        for item in self.items(view_pos):
            if isinstance(item, SolarPanelItem):
                return item
        return None

    def cancel_interaction(self) -> None:
        self.is_panning = False
        self.pan_start_pos = None
        self.setCursor(Qt.ArrowCursor)

    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        if event.button() == Qt.LeftButton:
            panel = self._find_panel_at(pos)
            if panel is not None:
                panel.cycle_panel_type()
                event.accept()
                return

            self.is_panning = True
            self.pan_start_pos = pos
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.RightButton:
            panel = self._find_panel_at(pos)
            if panel is not None:
                panel.trigger_right_click()
                event.accept()
                return
            super().mousePressEvent(event)
            return

        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        # 連続クリック時にQtが2回目をDoubleClickとして握りつぶさないようpress処理へ流す
        if event.button() in (Qt.LeftButton, Qt.RightButton):
            self.mousePressEvent(event)
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        if self.is_panning and self.pan_start_pos is not None:
            current_pos = event.position().toPoint()
            delta = current_pos - self.pan_start_pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self.pan_start_pos = current_pos
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.is_panning:
            self.is_panning = False
            self.pan_start_pos = None
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def focusOutEvent(self, event):
        self.cancel_interaction()
        super().focusOutEvent(event)

    def wheelEvent(self, event):
        angle = event.angleDelta().y()
        if angle == 0:
            return
        zoom_in_factor = 1.15
        zoom_out_factor = 1.0 / zoom_in_factor
        zoom_factor = zoom_in_factor if angle > 0 else zoom_out_factor
        self.scale(zoom_factor, zoom_factor)

    def rotate_view(self, angle: int):
        self.current_rotation = (self.current_rotation + angle) % 360
        self.rotate(angle)

    def fit_rect_preserving_orientation(self, rect: QRectF) -> None:
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0:
            return
        self.resetTransform()
        self.fitInView(rect, Qt.KeepAspectRatio)
        self.scale(1, -1)
        if self.current_rotation:
            self.rotate(self.current_rotation)

    def align_to_video_frame(
        self,
        center_x: float,
        center_y: float,
        drone_scene_width: float,
        target_view_height_px: float,
        aligned_rotation_deg: int = 270,
    ) -> None:
        """
        右側の配置図を左側の映像と同じ向きに合わせ、
        映像範囲の縦幅（シーン上の drone_scene_width）が映像ビューアの縦幅と一致する倍率でズームして追従する。
        ※ scale(s, -s) でY軸反転済みのため、画面上の時計回り90°回転は rotate(270) (-90°) となる。
        """
        if drone_scene_width <= 0 or target_view_height_px <= 0:
            return
        self.current_rotation = aligned_rotation_deg % 360
        scale_factor = float(target_view_height_px) / float(drone_scene_width)
        self.resetTransform()
        self.scale(scale_factor, -scale_factor)
        if self.current_rotation:
            self.rotate(self.current_rotation)
        self.centerOn(center_x, center_y)

class PanelSignals(QObject):
    clicked = Signal(str, str)
    right_clicked = Signal(str, float, float)


class SolarPanelItem(QGraphicsRectItem):
    """
    クリック可能なソーラーパネル用の四角形
    - 短押し左クリック: 異常種別の切り替え（SolarPanelView 経由で呼び出し）
    - 右クリック: 該当パネルが映る動画・ドローン位置へジャンプ＆映像上ハイライト
    """

    TYPE_BRUSHES = {
        "normal": QColor(100, 150, 255, 180),   # 青
        "cluster": QColor(255, 100, 100, 210),  # 赤
        "hotspot": QColor(80, 220, 100, 210),   # 緑
        "crack": QColor(255, 225, 60, 220),     # 黄
    }

    def __init__(
        self,
        panel_id: str,
        x: float,
        y: float,
        width: float,
        height: float,
        from_left: int | None = None,
        from_right: int | None = None,
        row_index: int | None = None,
        track_id: int | None = None,
    ):
        super().__init__()
        self.signals = PanelSignals()

        self.panel_id = panel_id
        self.panel_type = "normal"
        self.from_left = from_left
        self.from_right = from_right
        self.row_index = row_index
        self.track_id = track_id
        self.update_geometry(x, y, width, height)

        self.set_panel_type("normal")
        self.setAcceptHoverEvents(True)

    def update_geometry(self, x: float, y: float, width: float, height: float) -> None:
        self.center_x = float(x)
        self.center_y = float(y)
        self.panel_width = float(width)
        self.panel_height = float(height)

        top_left_x = self.center_x - (self.panel_width / 2.0)
        top_left_y = self.center_y - (self.panel_height / 2.0)
        self.setRect(top_left_x, top_left_y, self.panel_width, self.panel_height)

    def set_panel_type(self, raw_type: str) -> str:
        norm = normalize_panel_category(raw_type)
        self.panel_type = norm
        color = self.TYPE_BRUSHES.get(norm, self.TYPE_BRUSHES["normal"])
        self.setBrush(QBrush(color))
        if norm == "normal":
            self.setPen(QPen(QColor(50, 100, 200), 1))
            self.setZValue(0.5)
        else:
            self.setPen(QPen(QColor(180, 20, 20), 1.8))
            self.setZValue(1.0)

        pos_info = ""
        if self.from_left is not None and self.from_right is not None:
            pos_info = f" [左から{self.from_left}枚目 / 右から{self.from_right}枚目]"
        self.setToolTip(f"パネルID: {self.panel_id}{pos_info} ({CATEGORY_LABELS_JP.get(norm, norm)})")
        return norm

    def cycle_panel_type(self) -> None:
        cycle = ["normal", "cluster", "hotspot", "crack"]
        next_idx = (cycle.index(self.panel_type) + 1) % len(cycle) if self.panel_type in cycle else 0
        self.set_panel_type(cycle[next_idx])
        self.signals.clicked.emit(self.panel_id, self.panel_type)

    def trigger_right_click(self) -> None:
        self.signals.right_clicked.emit(self.panel_id, self.center_x, self.center_y)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.cycle_panel_type()
            event.accept()
            return
        if event.button() == Qt.RightButton:
            self.trigger_right_click()
            event.accept()
            return
        super().mousePressEvent(event)


# =====================================================================
# メインウィンドウ
# =====================================================================
class MainWindow(QMainWindow):
    LIVE_ANOMALY_COLORS = {
        "cluster": QColor(239, 68, 68, 110),     # 赤
        "hotspot": QColor(34, 197, 94, 110),     # 緑
        "crack": QColor(234, 179, 8, 120),       # 黄
    }
    LIVE_ANOMALY_BORDERS = {
        "cluster": QColor(220, 38, 38, 240),
        "hotspot": QColor(22, 163, 74, 240),
        "crack": QColor(202, 138, 4, 240),
    }

    def __init__(self, app_mode: str = "release", parent=None):
        super().__init__(parent)
        self.app_mode = app_mode if app_mode in ("release", "debug") else "release"
        # Debug起動時のみ "auto" (自動作成配置図) / "legacy" (既存CSV配置図) を切り替え可能。Release起動時は常に "legacy"。
        self.use_auto_generated_layout: bool = self.app_mode == "debug"

        self.setWindowTitle("PV-Anomaly-Detection")
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)

        DEFAULT_PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        self.init_params()
        self.create_layout()
        self.setup_shortcuts()
        self.set_map(self.combo_panel.currentText())

        container = QWidget()
        container.setLayout(self.root_layout)
        self.setCentralWidget(container)
        self._update_ui_state()

    def init_params(self):
        self.app_config = load_app_config()
        self.auto_layout_params = self._load_auto_layout_params_from_config()
        self.project_state: ProjectState | None = None
        self.analysis_data: dict[str, Any] | None = None

        self.timestamp_path = TIMESTAMP_CSV_PATH_ID2
        self.drone_width = DRONE_WIDTH_ID2
        self.drone_height = DRONE_HEIGHT_ID2

        self.panel_types: dict[str, str] = {}
        self.panel_items: dict[str, SolarPanelItem] = {}
        self.panel_track_ids: dict[str, int] = {}

        self.simulation_data: list[dict[str, float]] = []
        self.sim_times: list[float] = []
        self.sim_by_frame: dict[int, tuple[float, float]] = {}

        # 配置図上の動的オーバーレイアイテム
        self.live_anomaly_items: list[QGraphicsRectItem] = []
        self.live_checked_panel_items: list[QGraphicsRectItem] = []
        self.follow_drone_enabled: bool = False
        self.sync_video_view_enabled: bool = False

        # 右クリック連続ジャンプ・映像上ハイライト用の状態管理（出力動画には影響させない）
        self.last_jumped_panel_id: str | None = None
        self.jump_candidate_times: list[dict[str, Any]] = []
        self.jump_candidate_index: int = 0
        self.highlighted_panel_id: str | None = None
        self.highlighted_panel_track_id: int | None = None
        self.highlighted_panel_geom: tuple[float, float, float, float] | None = None
        self._highlight_locked_track_id: int | None = None
        self._highlight_lock_last_frame: int | None = None
        self._highlight_locked_badge: str = ""
        self._last_highlight_info: dict[str, Any] | None = None
        self._warned_missing_highlight_api: bool = False

    def create_layout(self):
        self.root_layout = QVBoxLayout()
        self.root_layout.setContentsMargins(8, 8, 8, 8)
        self.root_layout.setSpacing(6)

        # -------------------------------------------------------------
        # 1. 最上部プロジェクト・アクションツールバー
        # -------------------------------------------------------------
        top_bar = QFrame()
        top_bar.setFrameShape(QFrame.StyledPanel)
        top_bar.setStyleSheet("QFrame { background-color: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 4px; }")
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(8, 6, 8, 6)
        top_bar_layout.setSpacing(6)

        self.btn_new_project = QPushButton("新規プロジェクト作成")
        self.btn_new_project.setStyleSheet("font-weight: bold; padding: 5px 10px;")
        self.btn_new_project.clicked.connect(self.create_new_project)

        self.btn_open_project = QPushButton("プロジェクトを開く")
        self.btn_open_project.setStyleSheet("padding: 5px 10px;")
        self.btn_open_project.clicked.connect(self.open_existing_project)

        self.project_info_edit = QLineEdit()
        self.project_info_edit.setReadOnly(True)
        self.project_info_edit.setPlaceholderText("プロジェクト未選択（新規プロジェクト作成、またはプロジェクトを開いてください）")
        self.project_info_edit.setStyleSheet("background-color: white; padding: 4px 8px;")

        self.btn_run_analysis = QPushButton("解析実行")
        self.btn_run_analysis.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: white; font-weight: bold; padding: 5px 14px; border-radius: 3px; }"
            "QPushButton:disabled { background-color: #94a3b8; }"
        )
        self.btn_run_analysis.clicked.connect(self.run_analysis)

        self.btn_settings = QPushButton("詳細設定")
        self.btn_settings.setStyleSheet("padding: 5px 10px;")
        self.btn_settings.clicked.connect(self.open_settings_dialog)

        self.btn_export = QPushButton("出力")
        self.btn_export.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; padding: 5px 14px; border-radius: 3px; }"
            "QPushButton:disabled { background-color: #94a3b8; }"
        )
        self.btn_export.clicked.connect(self.export_results)

        top_bar_layout.addWidget(self.btn_new_project)
        top_bar_layout.addWidget(self.btn_open_project)
        top_bar_layout.addWidget(self.project_info_edit, stretch=1)
        top_bar_layout.addWidget(self.btn_run_analysis)
        top_bar_layout.addWidget(self.btn_settings)
        top_bar_layout.addWidget(self.btn_export)

        self.root_layout.addWidget(top_bar)

        # -------------------------------------------------------------
        # 2. メイン比較エリア（左: 動画フレームビューア / 右: 配置図）
        # -------------------------------------------------------------
        compare_layout = QHBoxLayout()
        compare_layout.setSpacing(8)

        # === 左ペイン: 動画フレーム編集ビューア ===
        left_pane = QVBoxLayout()
        left_pane.setSpacing(4)

        left_sub_top = QFrame()
        left_sub_top.setFixedHeight(TOP_SUBBAR_HEIGHT)
        left_sub_top.setStyleSheet("QFrame { background-color: #e2e8f0; border-radius: 3px; }")
        left_sub_top_layout = QHBoxLayout(left_sub_top)
        left_sub_top_layout.setContentsMargins(8, 2, 8, 2)

        lbl_video_title = QLabel("動画フレームビューア")
        lbl_video_title.setStyleSheet("font-weight: bold; color: #1e293b;")

        self.lbl_frame_counter = QLabel("Frame: 0 / 0  |  00:00.00 / 00:00.00")
        self.lbl_frame_counter.setStyleSheet("font-family: Consolas, monospace; color: #334155;")

        self.chk_show_overlay = QCheckBox("解析枠表示")
        self.chk_show_overlay.setChecked(True)
        self.chk_show_overlay.toggled.connect(self._on_toggle_overlay)

        left_sub_top_layout.addWidget(lbl_video_title)
        left_sub_top_layout.addSpacing(10)
        left_sub_top_layout.addWidget(self.lbl_frame_counter)
        left_sub_top_layout.addStretch()
        left_sub_top_layout.addWidget(self.chk_show_overlay)

        self.frame_player = FrameSequenceWidget(self)
        self.frame_player.frame_changed.connect(self.on_video_frame_changed)
        self.frame_player.playback_state_changed.connect(self.on_playback_state_changed)

        left_sub_bottom = QFrame()
        left_sub_bottom.setFixedHeight(BOTTOM_SUBBAR_HEIGHT)
        left_sub_bottom.setStyleSheet("QFrame { background-color: #e2e8f0; border-radius: 3px; }")
        left_sub_bottom_layout = QHBoxLayout(left_sub_bottom)
        left_sub_bottom_layout.setContentsMargins(6, 2, 6, 2)
        left_sub_bottom_layout.setSpacing(4)

        self.btn_prev_frame = QPushButton("|<")
        self.btn_prev_frame.setFixedWidth(34)
        self.btn_prev_frame.setToolTip("1フレーム戻る (←キー)")
        self.btn_prev_frame.clicked.connect(lambda: self.frame_player.step_backward(1))

        self.btn_play_pause = QPushButton("再生")
        self.btn_play_pause.setFixedWidth(68)
        self.btn_play_pause.setToolTip("再生 / 一時停止 (Spaceキー)")
        self.btn_play_pause.clicked.connect(self.frame_player.toggle_play_pause)

        self.btn_next_frame = QPushButton(">|")
        self.btn_next_frame.setFixedWidth(34)
        self.btn_next_frame.setToolTip("1フレーム進む (→キー)")
        self.btn_next_frame.clicked.connect(lambda: self.frame_player.step_forward(1))

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderMoved.connect(self._on_slider_moved)

        self.combo_speed = QComboBox()
        speeds = [f"{i * 0.25:.2f}x" for i in range(1, 13)]
        self.combo_speed.addItems(speeds)
        self.combo_speed.setCurrentText("1.00x")
        self.combo_speed.currentTextChanged.connect(self.change_playback_speed)

        left_sub_bottom_layout.addWidget(self.btn_prev_frame)
        left_sub_bottom_layout.addWidget(self.btn_play_pause)
        left_sub_bottom_layout.addWidget(self.btn_next_frame)
        left_sub_bottom_layout.addWidget(self.slider, stretch=1)
        left_sub_bottom_layout.addWidget(self.combo_speed)

        left_pane.addWidget(left_sub_top)
        left_pane.addWidget(self.frame_player, stretch=1)
        left_pane.addWidget(left_sub_bottom)

        # === 右ペイン: パネル配置図ビューア ===
        right_pane = QVBoxLayout()
        right_pane.setSpacing(4)

        right_sub_top = QFrame()
        right_sub_top.setFixedHeight(TOP_SUBBAR_HEIGHT)
        right_sub_top.setStyleSheet("QFrame { background-color: #e2e8f0; border-radius: 3px; }")
        right_sub_top_layout = QHBoxLayout(right_sub_top)
        right_sub_top_layout.setContentsMargins(8, 2, 8, 2)
        right_sub_top_layout.setSpacing(6)

        lbl_map_title = QLabel("配置図:")
        lbl_map_title.setStyleSheet("font-weight: bold; color: #1e293b;")

        self.combo_panel = QComboBox()
        self.combo_panel.addItems(["電気所1,2", "電気所3,4"])
        self.combo_panel.currentTextChanged.connect(self.change_params_map)

        # Debug起動時のみ表示する「自動作成配置図 / 既存CSV配置図」切替セレクタ
        self.combo_layout_source = QComboBox()
        self.combo_layout_source.addItems(["自動作成配置図", "既存CSV配置図"])
        self.combo_layout_source.setCurrentText("自動作成配置図" if self.use_auto_generated_layout else "既存CSV配置図")
        self.combo_layout_source.setToolTip("自動作成された配置図CSVと従来の既存CSV配置図を切り替えます")
        self.combo_layout_source.currentTextChanged.connect(self._on_layout_source_changed)
        self.combo_layout_source.setVisible(self.app_mode == "debug")

        self.btn_follow_drone = QPushButton("映像範囲追従: OFF")
        self.btn_follow_drone.setCheckable(True)
        self.btn_follow_drone.setChecked(False)
        self.btn_follow_drone.toggled.connect(self._on_toggle_follow_drone)
        self._update_follow_button_style(False)

        self.btn_sync_video_view = QPushButton("映像同期ズーム: OFF")
        self.btn_sync_video_view.setToolTip("映像と同じ向き・同じ縦幅サイズまでズームして配置図を追従させます")
        self.btn_sync_video_view.setCheckable(True)
        self.btn_sync_video_view.setChecked(False)
        self.btn_sync_video_view.toggled.connect(self._on_toggle_sync_video_view)
        self._update_sync_video_button_style(False)

        self.btn_fit_map = QPushButton("全体表示")
        self.btn_fit_map.clicked.connect(self.fit_entire_map)

        self.btn_rotate = QPushButton("90°回転")
        self.btn_rotate.clicked.connect(self.rotate_map)

        right_sub_top_layout.addWidget(lbl_map_title)
        right_sub_top_layout.addWidget(self.combo_panel)
        right_sub_top_layout.addWidget(self.combo_layout_source)
        right_sub_top_layout.addStretch()
        right_sub_top_layout.addWidget(self.btn_follow_drone)
        right_sub_top_layout.addWidget(self.btn_sync_video_view)
        right_sub_top_layout.addWidget(self.btn_fit_map)
        right_sub_top_layout.addWidget(self.btn_rotate)

        # Debug起動時のみ表示する自動配置図パラメータバー
        self.debug_layout_bar = QFrame()
        self.debug_layout_bar.setFixedHeight(34)
        self.debug_layout_bar.setStyleSheet(
            "QFrame { background-color: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 3px; }"
        )
        debug_bar_layout = QHBoxLayout(self.debug_layout_bar)
        debug_bar_layout.setContentsMargins(8, 2, 8, 2)
        debug_bar_layout.setSpacing(6)

        lbl_agg = QLabel("代表座標:")
        lbl_agg.setStyleSheet("font-size: 11px; color: #334155;")
        self.combo_agg_method = QComboBox()
        self.combo_agg_method.addItem("中央値", "median")
        self.combo_agg_method.addItem("平均値", "mean")
        self.combo_agg_method.addItem("トリム平均", "trimmed_mean")
        agg_idx = self.combo_agg_method.findData(self.auto_layout_params["agg_method"])
        self.combo_agg_method.setCurrentIndex(agg_idx if agg_idx >= 0 else 0)
        self.combo_agg_method.currentIndexChanged.connect(self._on_auto_layout_param_changed)

        lbl_min_f = QLabel("最小フレーム:")
        lbl_min_f.setStyleSheet("font-size: 11px; color: #334155;")
        self.spin_min_frames = QSpinBox()
        self.spin_min_frames.setRange(1, 500)
        self.spin_min_frames.setSuffix(" f")
        self.spin_min_frames.setValue(int(self.auto_layout_params["min_frames"]))
        self.spin_min_frames.setToolTip("ROI内での検知フレーム数がこの値未満のトラックを除外します")
        self.spin_min_frames.valueChanged.connect(self._on_auto_layout_param_changed)

        self.chk_outlier_filter = QCheckBox("外れ値対策")
        self.chk_outlier_filter.setChecked(bool(self.auto_layout_params["enable_outlier_filter"]))
        self.chk_outlier_filter.setToolTip("MAD除去・サイズ外れ値除去・シフト重複統合・孤立パネル除去を有効にします")
        self.chk_outlier_filter.toggled.connect(self._on_auto_layout_param_changed)

        lbl_iso = QLabel("孤立係数:")
        lbl_iso.setStyleSheet("font-size: 11px; color: #334155;")
        self.spin_isolation_factor = QDoubleSpinBox()
        self.spin_isolation_factor.setRange(1.0, 10.0)
        self.spin_isolation_factor.setSingleStep(0.5)
        self.spin_isolation_factor.setDecimals(1)
        self.spin_isolation_factor.setValue(float(self.auto_layout_params["isolation_dist_factor"]))
        self.spin_isolation_factor.setToolTip("最近傍距離が (パネル対角線 × この係数) を超える孤立パネルを除外します")
        self.spin_isolation_factor.valueChanged.connect(self._on_auto_layout_param_changed)

        self.btn_regen_layout = QPushButton("再生成")
        self.btn_regen_layout.setToolTip("現在の条件で自動配置図CSVを再生成して表示を更新します")
        self.btn_regen_layout.clicked.connect(self._on_regen_auto_layout_clicked)

        debug_bar_layout.addWidget(lbl_agg)
        debug_bar_layout.addWidget(self.combo_agg_method)
        debug_bar_layout.addSpacing(4)
        debug_bar_layout.addWidget(lbl_min_f)
        debug_bar_layout.addWidget(self.spin_min_frames)
        debug_bar_layout.addSpacing(4)
        debug_bar_layout.addWidget(self.chk_outlier_filter)
        debug_bar_layout.addWidget(lbl_iso)
        debug_bar_layout.addWidget(self.spin_isolation_factor)
        debug_bar_layout.addStretch()
        debug_bar_layout.addWidget(self.btn_regen_layout)

        self.debug_layout_bar.setVisible(self.app_mode == "debug")

        self.scene = QGraphicsScene()
        self.view = SolarPanelView(self.scene)
        self.view.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)

        right_sub_bottom = QFrame()
        right_sub_bottom.setFixedHeight(BOTTOM_SUBBAR_HEIGHT)
        right_sub_bottom.setStyleSheet("QFrame { background-color: #e2e8f0; border-radius: 3px; }")
        right_sub_bottom_layout = QHBoxLayout(right_sub_bottom)
        right_sub_bottom_layout.setContentsMargins(8, 2, 8, 2)
        right_sub_bottom_layout.setSpacing(8)

        legend_lbl = QLabel(
            '<span style="color:#3b82f6;">■</span>正常 '
            '<span style="color:#ef4444;">■</span>クラスタ断線 '
            '<span style="color:#22c55e;">■</span>ホットスポット '
            '<span style="color:#eab308;">■</span>クラック '
            '<span style="color:#dc2626;">□</span>映像範囲 '
            '<span style="color:#0891b2;">□</span>最短パネル'
        )
        legend_lbl.setStyleSheet("font-size: 11px; color: #1e293b;")

        self.btn_auto_map = QPushButton("異常自動反映")
        self.btn_auto_map.setToolTip("解析結果の異常位置から配置図パネルを異常へ自動更新します")
        self.btn_auto_map.clicked.connect(self.apply_detected_anomalies_to_map)

        self.btn_load_csv = QPushButton("CSV読込")
        self.btn_load_csv.clicked.connect(self.load_panel_info_csv)

        right_sub_bottom_layout.addWidget(legend_lbl)
        right_sub_bottom_layout.addStretch()
        right_sub_bottom_layout.addWidget(self.btn_auto_map)
        right_sub_bottom_layout.addWidget(self.btn_load_csv)

        right_pane.addWidget(right_sub_top)
        right_pane.addWidget(self.debug_layout_bar)
        right_pane.addWidget(self.view, stretch=1)
        right_pane.addWidget(right_sub_bottom)

        compare_layout.addLayout(left_pane, stretch=1)
        compare_layout.addLayout(right_pane, stretch=1)
        self.root_layout.addLayout(compare_layout, stretch=3)

        # -------------------------------------------------------------
        # 3. 下部情報ドック（左=進行状況＆ログ / 右=異常パネル一覧）
        # -------------------------------------------------------------
        bottom_splitter = QSplitter(Qt.Horizontal)
        bottom_splitter.setMinimumHeight(165)
        bottom_splitter.setMaximumHeight(230)

        # 下部左: プログレスバー & 実行ログ
        log_container = QFrame()
        log_container.setFrameShape(QFrame.StyledPanel)
        log_layout = QVBoxLayout(log_container)
        log_layout.setContentsMargins(6, 6, 6, 6)
        log_layout.setSpacing(4)

        prog_row = QHBoxLayout()
        self.lbl_progress_stage = QLabel("待機中")
        self.lbl_progress_stage.setStyleSheet("font-weight: bold; color: #334155;")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(16)
        prog_row.addWidget(self.lbl_progress_stage)
        prog_row.addWidget(self.progress_bar, stretch=1)

        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setStyleSheet("font-size: 12px;")

        log_layout.addLayout(prog_row)
        log_layout.addWidget(self.log_area, stretch=1)

        # 下部右: 異常サマリー & 異常パネル一覧テーブル
        summary_container = QFrame()
        summary_container.setFrameShape(QFrame.StyledPanel)
        summary_layout = QVBoxLayout(summary_container)
        summary_layout.setContentsMargins(6, 6, 6, 6)
        summary_layout.setSpacing(4)

        summary_header = QHBoxLayout()
        lbl_anom_title = QLabel("異常パネル一覧（行クリックで該当箇所へジャンプ）")
        lbl_anom_title.setStyleSheet("font-weight: bold; color: #1e293b;")
        self.lbl_summary_counts = QLabel("正常: 0 | クラスタ断線: 0 | ホットスポット: 0 | クラック: 0")
        self.lbl_summary_counts.setStyleSheet("font-weight: bold; color: #0f172a;")
        summary_header.addWidget(lbl_anom_title)
        summary_header.addStretch()
        summary_header.addWidget(self.lbl_summary_counts)

        self.anomaly_table = QTableWidget(0, 5)
        self.anomaly_table.setHorizontalHeaderLabels(["パネルID", "異常種別", "配置図座標", "対応トラックID", "検出フレーム"])
        self.anomaly_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.anomaly_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.anomaly_table.verticalHeader().setVisible(False)
        self.anomaly_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.anomaly_table.cellClicked.connect(self._on_anomaly_table_clicked)

        summary_layout.addLayout(summary_header)
        summary_layout.addWidget(self.anomaly_table, stretch=1)

        bottom_splitter.addWidget(log_container)
        bottom_splitter.addWidget(summary_container)
        bottom_splitter.setStretchFactor(0, 1)
        bottom_splitter.setStretchFactor(1, 1)

        self.root_layout.addWidget(bottom_splitter, stretch=1)

    def setup_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.frame_player.step_backward(1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.frame_player.step_forward(1))
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.frame_player.toggle_play_pause)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._clear_video_panel_highlight)

    # -----------------------------------------------------------------
    # Debugモード専用: 自動配置図パラメータ管理
    # -----------------------------------------------------------------
    def _load_auto_layout_params_from_config(self) -> dict[str, Any]:
        params = dict(DEFAULT_AUTO_LAYOUT_PARAMS)
        raw = self.app_config.get("auto_layout", {})
        if isinstance(raw, dict):
            agg = str(raw.get("agg_method", params["agg_method"])).strip().lower()
            if agg in ("median", "mean", "trimmed_mean"):
                params["agg_method"] = agg
            try:
                params["min_frames"] = max(1, int(raw.get("min_frames", params["min_frames"])))
            except (TypeError, ValueError):
                pass
            params["enable_outlier_filter"] = bool(
                raw.get("enable_outlier_filter", params["enable_outlier_filter"])
            )
            for key in (
                "center_crop_ratio",
                "intra_track_mad_k",
                "size_ratio_min",
                "size_ratio_max",
                "isolation_dist_factor",
                "overlap_center_ratio",
                "overlap_iou_thresh",
                "overlap_iomin_thresh",
            ):
                if key in raw:
                    try:
                        params[key] = float(raw[key])
                    except (TypeError, ValueError):
                        pass
        return params

    def _on_auto_layout_param_changed(self, *_args):
        if self.app_mode != "debug":
            return
        self.auto_layout_params["agg_method"] = str(self.combo_agg_method.currentData() or "median")
        self.auto_layout_params["min_frames"] = int(self.spin_min_frames.value())
        self.auto_layout_params["enable_outlier_filter"] = bool(self.chk_outlier_filter.isChecked())
        self.auto_layout_params["isolation_dist_factor"] = float(self.spin_isolation_factor.value())

        self.app_config["auto_layout"] = dict(self.auto_layout_params)
        try:
            save_app_config(self.app_config)
        except Exception as e:
            self.add_log(f"自動配置図パラメータの保存をスキップしました: {e}")
        self._update_debug_bar_enabled(True)

    def _on_regen_auto_layout_clicked(self):
        if self.app_mode != "debug" or not self.use_auto_generated_layout:
            return
        self._generate_and_save_auto_layout_csv(display_after=True)
        self.on_video_frame_changed(
            self.frame_player.current_frame_idx,
            self.frame_player.current_frame_idx / max(self.frame_player.fps, 1e-6),
        )

    def _update_debug_bar_enabled(self, controls_enabled: bool = True):
        if not hasattr(self, "debug_layout_bar"):
            return
        is_auto_debug = controls_enabled and (self.app_mode == "debug") and self.use_auto_generated_layout
        self.combo_agg_method.setEnabled(is_auto_debug)
        self.spin_min_frames.setEnabled(is_auto_debug)
        self.chk_outlier_filter.setEnabled(is_auto_debug)
        self.spin_isolation_factor.setEnabled(is_auto_debug and self.chk_outlier_filter.isChecked())
        ready = self.project_state is not None and self.analysis_data is not None and bool(self.simulation_data)
        self.btn_regen_layout.setEnabled(is_auto_debug and ready)

    def _get_auto_layout_csv_path(self) -> Path | None:
        if self.app_mode != "debug" or self.project_state is None:
            return None
        return self.project_state.project_dir / AUTO_GENERATED_LAYOUT_FILENAME

    def _restore_legacy_panel_states(self) -> None:
        if self.project_state is not None and self.project_state.panel_states_path.is_file():
            try:
                _, saved_panel_types, _ = ProjectManager.load_project(self.project_state.project_dir)
                for pid, ptype in saved_panel_types.items():
                    if pid in self.panel_items:
                        norm = self.panel_items[pid].set_panel_type(ptype)
                        self.panel_types[pid] = norm
                self._refresh_anomaly_summary_and_table()
                return
            except Exception:
                pass

        if self.analysis_data is not None and self.simulation_data:
            self.apply_detected_anomalies_to_map()

    def _on_layout_source_changed(self, text: str):
        """
        Debugモード起動時のみ有効: 「自動作成配置図」と「既存CSV配置図」を切り替える。
        """
        if self.app_mode != "debug":
            return

        new_use_auto = text.strip() == "自動作成配置図"
        if new_use_auto == self.use_auto_generated_layout:
            return

        self.use_auto_generated_layout = new_use_auto
        if self.use_auto_generated_layout:
            auto_csv = self._get_auto_layout_csv_path()
            if auto_csv is not None and auto_csv.is_file():
                self._load_auto_generated_layout(auto_csv)
                self.add_log(f"自動作成配置図に切り替えました ({auto_csv.name})")
            elif self.analysis_data is not None and self.simulation_data:
                self._generate_and_save_auto_layout_csv(display_after=True)
            else:
                self.set_map(self.combo_panel.currentText())
                self.add_log("自動作成配置図に切り替えました（解析実行後に配置図が自動生成されます）。")
        else:
            self.set_map(self.combo_panel.currentText())
            self._restore_legacy_panel_states()
            self.add_log("既存CSV配置図に切り替えました。")

        self._update_debug_bar_enabled(True)
        self.on_video_frame_changed(
            self.frame_player.current_frame_idx,
            self.frame_player.current_frame_idx / max(self.frame_player.fps, 1e-6),
        )

    # -----------------------------------------------------------------
    # プロジェクト管理（新規作成 / 既存プロジェクトを開く）
    # -----------------------------------------------------------------
    def create_new_project(self):
        dlg = NewProjectDialog(DEFAULT_PROJECTS_DIR, self.combo_panel.currentText(), self)
        if not dlg.exec():
            return

        parent_dir, proj_name, video_path, map_sel = dlg.get_values()
        try:
            state = ProjectManager.create_new_project(
                parent_dir=parent_dir,
                project_name=proj_name,
                video_path=video_path,
                map_selection=map_sel,
            )
            self.project_state = state
            self.analysis_data = None

            self.combo_panel.blockSignals(True)
            self.combo_panel.setCurrentText(map_sel)
            self.combo_panel.blockSignals(False)
            self.change_params_map(save_meta=False)

            vmeta = self.frame_player.load_video(state.video_path)
            state.video_meta = vmeta
            self.frame_player.set_analysis_data(None, self.app_config)

            self.slider.setRange(0, max(0, vmeta["total_frames"] - 1))
            self.slider.setValue(0)
            self._update_frame_counter_label(0, 0.0)

            ProjectManager.save_panel_states(state, self.panel_types)
            ProjectManager.save_project_meta(state)

            self.add_log(f"新規プロジェクトを作成しました: {state.project_dir}")
            self.add_log(
                f"動画読込完了: {Path(state.video_path).name} "
                f"({vmeta['width']}x{vmeta['height']}, {vmeta['fps']:.2f}fps, 全{vmeta['total_frames']}フレーム)"
            )
            self._update_ui_state()
            self._run_location_estimation_async()
        except Exception as e:
            QMessageBox.critical(self, "プロジェクト作成エラー", str(e))
            self.add_log(f"プロジェクト作成エラー: {e}")

    def open_existing_project(self):
        start_dir = str(DEFAULT_PROJECTS_DIR if DEFAULT_PROJECTS_DIR.exists() else BASE_DIR)
        selected_dir = QFileDialog.getExistingDirectory(self, "プロジェクトフォルダを選択", start_dir)
        if not selected_dir:
            return

        try:
            state, saved_panel_types, loaded_analysis = ProjectManager.load_project(Path(selected_dir))

            if not state.video_path or not Path(state.video_path).is_file():
                reply = QMessageBox.question(
                    self,
                    "動画ファイルが見つかりません",
                    f"記録されている動画ファイルが見つかりません:\n{state.video_path}\n\n動画ファイルを再選択しますか？",
                )
                if reply == QMessageBox.Yes:
                    new_vpath, _ = QFileDialog.getOpenFileName(
                        self, "動画ファイルを選択", str(state.project_dir), "動画ファイル (*.mp4 *.avi *.mov);;すべてのファイル (*)"
                    )
                    if not new_vpath:
                        return
                    state.video_path = str(Path(new_vpath).resolve())
                    ProjectManager.save_project_meta(state)
                else:
                    return

            self.project_state = state
            self.analysis_data = loaded_analysis

            self.combo_panel.blockSignals(True)
            self.combo_panel.setCurrentText(state.map_selection)
            self.combo_panel.blockSignals(False)
            self.change_params_map(save_meta=False)

            if state.drone_loc_path.is_file():
                self.load_simulation_data(state.drone_loc_path)

            if self.app_mode == "debug" and self.use_auto_generated_layout:
                auto_csv = self._get_auto_layout_csv_path()
                if auto_csv is not None and auto_csv.is_file():
                    self._load_auto_generated_layout(auto_csv)
                elif self.analysis_data is not None and self.simulation_data:
                    self._generate_and_save_auto_layout_csv(display_after=True)
            else:
                for pid, ptype in saved_panel_types.items():
                    if pid in self.panel_items:
                        norm = self.panel_items[pid].set_panel_type(ptype)
                        self.panel_types[pid] = norm

            vmeta = self.frame_player.load_video(state.video_path)
            state.video_meta = vmeta
            self.frame_player.set_analysis_data(self.analysis_data, self.app_config)

            self.slider.setRange(0, max(0, vmeta["total_frames"] - 1))
            self.slider.setValue(0)
            self._update_frame_counter_label(0, 0.0)
            self._refresh_anomaly_summary_and_table()
            self._update_ui_state()

            self.add_log(f"プロジェクトを開きました: {state.project_name} ({state.project_dir})")
            if self.analysis_data is not None:
                summ = self.analysis_data.get("summary", {})
                self.add_log(
                    f"保存済み解析データを復元しました（追跡パネル: {summ.get('total_tracked_panels', 0)}, "
                    f"確定異常: {summ.get('total_confirmed_anomalies', 0)}）"
                )

            if state.drone_loc_path.is_file():
                self.on_video_frame_changed(0, 0.0)
            else:
                self._run_location_estimation_async()

        except Exception as e:
            QMessageBox.critical(self, "プロジェクト読込エラー", str(e))
            self.add_log(f"プロジェクト読込エラー: {e}")

    def _run_location_estimation_async(self):
        if self.project_state is None:
            return
        self._set_controls_enabled(False)
        self.lbl_progress_stage.setText("位置推定中...")
        self.progress_bar.setRange(0, 0)

        self.loc_worker = LocationProcessWorker(
            input_path=self.project_state.video_path,
            timestamp_csv_path=self.timestamp_path,
            simulation_csv_path=str(self.project_state.drone_loc_path),
        )
        self.loc_worker.info_signal.connect(self.add_log)
        self.loc_worker.finished_signal.connect(self._on_location_finished)
        self.loc_worker.error_signal.connect(self._on_worker_error)
        self.loc_worker.start()

    def _on_location_finished(self, csv_path: str):
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.lbl_progress_stage.setText("待機中")

        if self.project_state is not None:
            ProjectManager.save_project_meta(self.project_state)
        self.load_simulation_data(Path(csv_path))
        self._set_controls_enabled(True)
        self.on_video_frame_changed(self.frame_player.current_frame_idx, 0.0)

    # -----------------------------------------------------------------
    # 解析実行（Debugモード時は解析完了時に配置図CSVをプロジェクトフォルダへ自動生成）
    # -----------------------------------------------------------------
    def run_analysis(self):
        if self.project_state is None:
            QMessageBox.information(self, "プロジェクト未選択", "先に「新規プロジェクト作成」または「プロジェクトを開く」を実行してください。")
            return

        self.frame_player.pause()
        self._set_controls_enabled(False)
        self.lbl_progress_stage.setText("解析準備中...")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.analysis_worker = AnalysisProcessWorker(
            input_path=self.project_state.video_path,
            analysis_json_path=str(self.project_state.analysis_json_path),
            timestamp_csv_path=self.timestamp_path,
            simulation_csv_path=str(self.project_state.drone_loc_path),
            config=self.app_config,
        )
        self.analysis_worker.info_signal.connect(self.add_log)
        self.analysis_worker.progress_signal.connect(self._on_worker_progress)
        self.analysis_worker.finished_signal.connect(self._on_analysis_finished)
        self.analysis_worker.error_signal.connect(self._on_worker_error)
        self.analysis_worker.start()

    def _on_analysis_finished(self, analysis_data: dict[str, Any], elapsed_time: float):
        self.analysis_data = analysis_data
        self.progress_bar.setValue(100)
        self.lbl_progress_stage.setText("解析完了")

        minutes, _ = divmod(elapsed_time, 60)
        if minutes < 1:
            self.add_log(f"解析が完了しました（処理時間: {elapsed_time:.1f}秒）。解析情報はプロジェクトフォルダに保存されました。")
        else:
            self.add_log(
                f"解析が完了しました（処理時間: {minutes:.0f}分{elapsed_time % 60:.0f}秒）。解析情報はプロジェクトフォルダに保存されました。"
            )

        if self.project_state is not None:
            self.load_simulation_data(self.project_state.drone_loc_path)

        self.frame_player.set_analysis_data(self.analysis_data, self.app_config)

        if self.app_mode == "debug":
            self._generate_and_save_auto_layout_csv(display_after=self.use_auto_generated_layout)
            if not self.use_auto_generated_layout:
                self.apply_detected_anomalies_to_map()
        else:
            self.apply_detected_anomalies_to_map()

        self.on_video_frame_changed(
            self.frame_player.current_frame_idx,
            self.frame_player.current_frame_idx / max(self.frame_player.fps, 1e-6),
        )

        self._set_controls_enabled(True)
        self._update_ui_state()

    def _generate_and_save_auto_layout_csv(self, display_after: bool = True) -> None:
        """
        [Debugモード専用]
        解析結果とドローン位置情報から、代表値集約・最小フレーム数・外れ値対策を適用した
        配置図CSVをプロジェクトフォルダへ作成して保存する。
        """
        if self.app_mode != "debug":
            self.add_log("配置図の自動生成はdebugモード時のみ使用できます。")
            return
        if self.project_state is None or self.analysis_data is None:
            return
        if not self.simulation_data:
            self.add_log("ドローン位置推定データがないため、配置図CSVの自動生成をスキップしました。")
            return

        auto_csv_path = self._get_auto_layout_csv_path()
        if auto_csv_path is None:
            return

        anomaly_labels = {
            normalize_cls_label(lbl)
            for lbl in self.app_config.get("voting", {}).get(
                "anomaly_labels", ["cluster_disconnection", "hotspot", "crack"]
            )
        }
        p = self.auto_layout_params

        records, stats = generate_panel_layout_csv(
            analysis_data=self.analysis_data,
            sim_by_frame=self.sim_by_frame,
            sim_times=self.sim_times,
            sim_data=self.simulation_data,
            drone_width=self.drone_width,
            drone_height=self.drone_height,
            anomaly_labels=anomaly_labels,
            output_csv_path=auto_csv_path,
            center_crop_ratio=float(p["center_crop_ratio"]),
            overlap_iou_thresh=float(p["overlap_iou_thresh"]),
            overlap_iomin_thresh=float(p["overlap_iomin_thresh"]),
            debug_mode=True,
            min_frames=int(p["min_frames"]),
            agg_method=str(p["agg_method"]),
            enable_outlier_filter=bool(p["enable_outlier_filter"]),
            intra_track_mad_k=float(p["intra_track_mad_k"]),
            size_ratio_min=float(p["size_ratio_min"]),
            size_ratio_max=float(p["size_ratio_max"]),
            isolation_dist_factor=float(p["isolation_dist_factor"]),
            overlap_center_ratio=float(p["overlap_center_ratio"]),
        )

        self.add_log(
            f"配置図CSVを生成しました: {auto_csv_path.name} "
            f"[方式={p['agg_method']} / 最小={p['min_frames']}f / 外れ値対策={'ON' if p['enable_outlier_filter'] else 'OFF'}] "
            f"有効={len(records)}枚 (端除外={stats['edge_excluded']}, 短期間除外={stats['short_track_excluded']}, "
            f"サイズ外れ値={stats['size_outlier_excluded']}, 重複統合={stats['overlap_excluded']}, "
            f"孤立除外={stats['spatial_outlier_excluded']}, トラック内除去フレーム={stats['intra_track_outliers_dropped']})"
        )

        if display_after:
            self._load_auto_generated_layout(auto_csv_path)

            mappings = [
                {
                    "track_id": r["track_id"],
                    "panel_id": r["Final_ID"],
                    "category": r["Type"],
                    "raw_label": r["raw_label"],
                    "est_x": r["x_coord"],
                    "est_y": r["y_coord"],
                    "distance": 0.0,
                    "best_frame": r["best_frame"],
                    "confirmed": r["confirmed"],
                }
                for r in records
                if r["Type"] != "normal"
            ]
            self.project_state.anomaly_mappings = mappings
            ProjectManager.save_project_meta(self.project_state)
            self._refresh_anomaly_summary_and_table()

    def _load_auto_generated_layout(self, csv_path: Path) -> None:
        """
        [Debugモード専用]
        プロジェクトフォルダ内の自動生成配置図CSVを読み込んで配置図上に描画する。
        """
        if self.app_mode != "debug":
            return
        self.view.cancel_interaction()
        self._clear_video_panel_highlight()
        self._clear_live_anomaly_items()
        self.scene.clear()
        self.panel_items.clear()
        self.panel_types.clear()
        self.panel_track_ids.clear()
        self.last_jumped_panel_id = None
        self.jump_candidate_times = []

        self.view.resetTransform()
        self.view.current_rotation = 0

        self.load_panels_from_csv(str(csv_path), layout_id=0)
        self.setup_drone_marker()
        self._refresh_anomaly_summary_and_table()

        rect = self.scene.itemsBoundingRect()
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0:
            rect = QRectF(-self.drone_width, -self.drone_height, self.drone_width * 2.0, self.drone_height * 2.0)
        rect.adjust(-20, -20, 20, 20)
        self.view.fit_rect_preserving_orientation(rect)

    # -----------------------------------------------------------------
    # 出力ボタン（debug時のみ異常パネルID別動画も保存）
    # -----------------------------------------------------------------
    def export_results(self):
        if self.project_state is None:
            QMessageBox.information(self, "プロジェクト未選択", "出力するプロジェクトを先に開いてください。")
            return

        self.frame_player.pause()
        export_dir = ProjectManager.create_timestamped_export_dir(
            output_base_dir=DEFAULT_OUTPUT_DIR,
            state=self.project_state,
        )
        self.add_log(f"出力フォルダを作成しました: {export_dir}")

        csv_out = export_dir / "panel_result.csv"
        pdf_out = export_dir / "panel_result.pdf"
        mp4_out = export_dir / "annotated_video.mp4"

        self._write_panel_csv(csv_out)
        self._write_scene_pdf(pdf_out)

        self._set_controls_enabled(False)
        self.lbl_progress_stage.setText("動画出力中...")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.export_worker = ExportVideoWorker(
            input_path=self.project_state.video_path,
            output_video_path=str(mp4_out),
            analysis_data=self.analysis_data,
            config=self.app_config,
        )
        self.export_worker.info_signal.connect(self.add_log)
        self.export_worker.progress_signal.connect(self._on_worker_progress)
        self.export_worker.finished_signal.connect(
            lambda out_mp4, sec: self._on_export_finished(export_dir, csv_out, pdf_out, Path(out_mp4), sec)
        )
        self.export_worker.error_signal.connect(self._on_worker_error)
        self.export_worker.start()

    def _on_export_finished(self, export_dir: Path, csv_out: Path, pdf_out: Path, mp4_out: Path, elapsed_sec: float):
        self.add_log(f"動画書き出しが完了しました（処理時間: {elapsed_sec:.1f}秒）")

        if self.app_mode == "debug" and self.analysis_data is not None and self.project_state is not None:
            self._start_anomaly_track_video_export(export_dir, csv_out, pdf_out, mp4_out, elapsed_sec)
            return

        self.progress_bar.setValue(100)
        self.lbl_progress_stage.setText("出力完了")
        self._set_controls_enabled(True)
        self.add_log(f"すべての出力が完了しました（動画書き出し: {elapsed_sec:.1f}秒）")
        self.add_log(f"  フォルダ: {export_dir}")
        self.add_log(f"  - CSV : {csv_out.name}")
        self.add_log(f"  - PDF : {pdf_out.name}")
        self.add_log(f"  - 動画: {mp4_out.name}")
        QMessageBox.information(
            self,
            "出力完了",
            f"以下のフォルダに CSV・PDF・動画を出力しました:\n{export_dir}",
        )

    def _build_panel_id_by_track_map(self) -> dict[int, str]:
        mapping: dict[int, str] = {}
        for pid, tid in self.panel_track_ids.items():
            mapping[int(tid)] = str(pid)
        if self.project_state and self.project_state.anomaly_mappings:
            for m in self.project_state.anomaly_mappings:
                tid = m.get("track_id")
                pid = m.get("panel_id")
                if tid is not None and pid:
                    mapping.setdefault(int(tid), str(pid))
        return mapping

    def _start_anomaly_track_video_export(
        self,
        export_dir: Path,
        csv_out: Path,
        pdf_out: Path,
        mp4_out: Path,
        main_video_sec: float,
    ) -> None:
        if self.app_mode != "debug" or self.project_state is None or self.analysis_data is None:
            return

        clips_dir = export_dir / "anomaly_tracks_by_id"
        anomaly_labels = {
            normalize_cls_label(lbl)
            for lbl in self.app_config.get("voting", {}).get(
                "anomaly_labels", ["cluster_disconnection", "hotspot", "crack"]
            )
        }
        panel_id_by_track = self._build_panel_id_by_track_map()

        self.lbl_progress_stage.setText("異常ID別動画出力中...")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.anomaly_clip_worker = AnomalyTrackVideoWorker(
            video_path=self.project_state.video_path,
            output_dir=str(clips_dir),
            analysis_data=self.analysis_data,
            anomaly_labels=anomaly_labels,
            panel_id_by_track=panel_id_by_track,
            debug_mode=True,
        )
        self.anomaly_clip_worker.info_signal.connect(self.add_log)
        self.anomaly_clip_worker.progress_signal.connect(self._on_worker_progress)
        self.anomaly_clip_worker.finished_signal.connect(
            lambda rows, out_dir, clip_sec: self._on_anomaly_clips_finished(
                export_dir, csv_out, pdf_out, mp4_out, Path(out_dir), rows, main_video_sec, clip_sec
            )
        )
        self.anomaly_clip_worker.error_signal.connect(
            lambda err: self._on_anomaly_clips_error(export_dir, csv_out, pdf_out, mp4_out, err)
        )
        self.anomaly_clip_worker.start()

    def _on_anomaly_clips_finished(
        self,
        export_dir: Path,
        csv_out: Path,
        pdf_out: Path,
        mp4_out: Path,
        clips_dir: Path,
        summary_rows: list[dict[str, Any]],
        main_video_sec: float,
        clip_sec: float,
    ) -> None:
        self.progress_bar.setValue(100)
        self.lbl_progress_stage.setText("出力完了")
        self._set_controls_enabled(True)
        self.add_log(
            f"すべての出力が完了しました（全体動画: {main_video_sec:.1f}秒 / 異常ID別動画: {clip_sec:.1f}秒）"
        )
        self.add_log(f"  フォルダ: {export_dir}")
        self.add_log(f"  - CSV : {csv_out.name}")
        self.add_log(f"  - PDF : {pdf_out.name}")
        self.add_log(f"  - 動画: {mp4_out.name}")
        self.add_log(f"  - 異常ID別動画: {clips_dir.name}/ ({len(summary_rows)}本 + summary.csv)")
        QMessageBox.information(
            self,
            "出力完了",
            f"以下のフォルダに CSV・PDF・動画・異常ID別動画を出力しました:\n{export_dir}\n\n"
            f"異常ID別動画: {len(summary_rows)}本 ({clips_dir.name}/)",
        )

    def _on_anomaly_clips_error(
        self,
        export_dir: Path,
        csv_out: Path,
        pdf_out: Path,
        mp4_out: Path,
        err_msg: str,
    ) -> None:
        self.progress_bar.setValue(100)
        self.lbl_progress_stage.setText("出力完了（ID別動画エラー）")
        self._set_controls_enabled(True)
        self.add_log(f"異常ID別動画の出力中にエラーが発生しました: {err_msg}")
        self.add_log(f"  出力済み: {csv_out.name}, {pdf_out.name}, {mp4_out.name} ({export_dir})")
        QMessageBox.warning(
            self,
            "一部出力エラー",
            f"CSV・PDF・全体動画は出力済みですが、異常ID別動画の出力に失敗しました:\n{err_msg}",
        )

    def _write_panel_csv(self, csv_path: Path) -> None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        has_lr_info = any(
            item.from_left is not None and item.from_right is not None for item in self.panel_items.values()
        )
        with open(csv_path, mode="w", newline="", encoding="utf-8") as csvfile:
            if has_lr_info:
                fieldnames = [
                    "Final_ID", "Type", "row_index", "from_left", "from_right",
                    "position_from_left", "position_from_right",
                ]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for panel_id, panel_type in self.panel_types.items():
                    item = self.panel_items.get(panel_id)
                    fl = item.from_left if item else None
                    fr = item.from_right if item else None
                    writer.writerow({
                        "Final_ID": panel_id,
                        "Type": normalize_panel_category(panel_type),
                        "row_index": item.row_index if item and item.row_index is not None else "",
                        "from_left": fl if fl is not None else "",
                        "from_right": fr if fr is not None else "",
                        "position_from_left": f"左から{fl}枚目" if fl is not None else "",
                        "position_from_right": f"右から{fr}枚目" if fr is not None else "",
                    })
            else:
                writer = csv.DictWriter(csvfile, fieldnames=["Final_ID", "Type"])
                writer.writeheader()
                for panel_id, panel_type in self.panel_types.items():
                    writer.writerow({"Final_ID": panel_id, "Type": normalize_panel_category(panel_type)})

    def _write_scene_pdf(self, pdf_path: Path) -> None:
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        prev_drone_vis = self.drone_marker.isVisible() if hasattr(self, "drone_marker") else False
        prev_sel_vis = self.selected_panel_marker.isVisible() if hasattr(self, "selected_panel_marker") else False
        if hasattr(self, "drone_marker"):
            self.drone_marker.setVisible(False)
        if hasattr(self, "selected_panel_marker"):
            self.selected_panel_marker.setVisible(False)
        for item in self.live_anomaly_items:
            item.setVisible(False)
        for item in self.live_checked_panel_items:
            item.setVisible(False)

        try:
            rect = self.scene.itemsBoundingRect()
            rect.adjust(-20, -20, 20, 20)
            writer = QPdfWriter(str(pdf_path))
            writer.setPageSize(QPageSize(QPageSize.A4))
            writer.setResolution(300)

            painter = QPainter(writer)
            target_rect = QRectF(0, 0, writer.width(), writer.height())
            painter.fillRect(target_rect, Qt.white)
            self.scene.render(painter, target=target_rect, source=rect)
            painter.end()
        finally:
            if hasattr(self, "drone_marker"):
                self.drone_marker.setVisible(prev_drone_vis)
            if hasattr(self, "selected_panel_marker"):
                self.selected_panel_marker.setVisible(prev_sel_vis)
            for item in self.live_anomaly_items:
                item.setVisible(True)
            for item in self.live_checked_panel_items:
                item.setVisible(True)

    # -----------------------------------------------------------------
    # 動画フレーム同期・配置図追従・リアルタイム異常範囲・映像ハイライト表示
    # -----------------------------------------------------------------
    def _on_slider_moved(self, value: int):
        self.frame_player.pause()
        self.frame_player.seek_frame(value, emit_signal=True)

    def _on_toggle_overlay(self, checked: bool):
        self.frame_player.set_show_overlays(checked)

    def change_playback_speed(self, text: str):
        speed = float(text.replace("x", ""))
        self.frame_player.set_playback_speed(speed)

    def on_playback_state_changed(self, is_playing: bool):
        self.btn_play_pause.setText("一時停止" if is_playing else "再生")

    def _update_frame_counter_label(self, frame_idx: int, time_s: float):
        total_f = self.frame_player.total_frames
        total_s = total_f / max(self.frame_player.fps, 1e-6) if total_f > 0 else 0.0
        self.lbl_frame_counter.setText(
            f"Frame: {frame_idx} / {max(0, total_f - 1)}  |  "
            f"{format_seconds_mmss(time_s)} / {format_seconds_mmss(total_s)}"
        )

    def on_video_frame_changed(self, frame_idx: int, time_s: float):
        self.slider.blockSignals(True)
        self.slider.setValue(frame_idx)
        self.slider.blockSignals(False)
        self._update_frame_counter_label(frame_idx, time_s)

        drone_xy = self._get_drone_position_for_frame(frame_idx, time_s)
        if drone_xy is None:
            self._update_video_panel_highlight(frame_idx, None, None)
            return

        dx, dy = drone_xy
        if hasattr(self, "drone_marker"):
            self.drone_marker.setVisible(True)
            self.drone_marker.setPos(dx, dy)

        # 右側の配置図上に「今このフレームで異常が出ている範囲」と「最短のパネル」をリアルタイム描画
        self._update_live_anomaly_regions_on_map(frame_idx, dx, dy)

        # 左側の映像上に「右クリック選択中のパネル」をハイライト描画（出力動画には非反映）
        self._update_video_panel_highlight(frame_idx, dx, dy)

        # 配置図の追従・映像同期モードに応じたカメラ制御
        if self.sync_video_view_enabled:
            self._apply_video_synced_view(dx, dy)
        elif self.follow_drone_enabled:
            self.view.centerOn(dx, dy)

    def _get_drone_position_for_frame(self, frame_idx: int, time_s: float) -> tuple[float, float] | None:
        if frame_idx in self.sim_by_frame:
            return self.sim_by_frame[frame_idx]
        if not self.simulation_data or not self.sim_times:
            return None

        idx = bisect.bisect_left(self.sim_times, time_s)
        if idx == 0:
            pt = self.simulation_data[0]
        elif idx >= len(self.sim_times):
            pt = self.simulation_data[-1]
        else:
            before_time = self.sim_times[idx - 1]
            after_time = self.sim_times[idx]
            pt = self.simulation_data[idx - 1] if (time_s - before_time < after_time - time_s) else self.simulation_data[idx]
        return float(pt["x"]), float(pt["y"])

    def _get_current_video_size(self) -> tuple[float, float]:
        if self.analysis_data is not None:
            meta = self.analysis_data.get("video_meta", {})
            w = float(meta.get("width", 0) or 0)
            h = float(meta.get("height", 0) or 0)
            if w > 0 and h > 0:
                return w, h
        if self.project_state is not None and self.project_state.video_meta:
            w = float(self.project_state.video_meta.get("width", 0) or 0)
            h = float(self.project_state.video_meta.get("height", 0) or 0)
            if w > 0 and h > 0:
                return w, h
        return 640.0, 512.0

    def _resolve_track_id_for_panel(self, panel_id: str) -> int | None:
        item = self.panel_items.get(panel_id)
        if item is not None and item.track_id is not None:
            return int(item.track_id)
        if panel_id in self.panel_track_ids:
            return int(self.panel_track_ids[panel_id])
        if self.project_state and self.project_state.anomaly_mappings:
            candidates = [
                m for m in self.project_state.anomaly_mappings
                if str(m.get("panel_id", "")) == panel_id and m.get("track_id") is not None
            ]
            if candidates:
                best = min(candidates, key=lambda m: float(m.get("distance", float("inf"))))
                return int(best["track_id"])
        return None

    def _clear_video_panel_highlight(self) -> None:
        self.highlighted_panel_id = None
        self.highlighted_panel_track_id = None
        self.highlighted_panel_geom = None
        self._highlight_locked_track_id = None
        self._highlight_lock_last_frame = None
        self._highlight_locked_badge = ""
        self._last_highlight_info = None
        if hasattr(self, "selected_panel_marker"):
            try:
                self.selected_panel_marker.setVisible(False)
            except RuntimeError:
                pass
        if hasattr(self, "frame_player") and hasattr(self.frame_player, "clear_highlight_boxes"):
            self.frame_player.clear_highlight_boxes()

    def _update_video_panel_highlight(
        self,
        frame_idx: int,
        drone_x: float | None,
        drone_y: float | None,
    ) -> None:
        self._last_highlight_info = None
        if not hasattr(self.frame_player, "set_highlight_boxes"):
            return
        if not self.highlighted_panel_id:
            if hasattr(self, "frame_player") and hasattr(self.frame_player, "clear_highlight_boxes"):
                self.frame_player.clear_highlight_boxes()
            return

        boxes: list[dict[str, Any]] = []
        frames = self.analysis_data.get("frames", []) if self.analysis_data is not None else []
        frame_snaps = frames[frame_idx] if 0 <= frame_idx < len(frames) else []

        # 1. Debugの自動生成配置図モード時のみ、紐付き済み track_id を直接参照
        if self.app_mode == "debug" and self.use_auto_generated_layout and self.highlighted_panel_track_id is not None:
            for snap in frame_snaps:
                if int(snap["track_id"]) == int(self.highlighted_panel_track_id):
                    tid = int(snap["track_id"])
                    boxes.append({
                        "x1": float(snap["x1"]),
                        "y1": float(snap["y1"]),
                        "x2": float(snap["x2"]),
                        "y2": float(snap["y2"]),
                        "label": f"{self.highlighted_panel_id} (ID:{tid})",
                        "color_hex": "#00e5ff",
                        "source": "track",
                    })
                    self._last_highlight_info = {"source": "auto_track", "track_id": tid}
                    break

        # 2. 事前作成済み配置図で一度グリッド照合に成功した track_id は、連続再生・コマ送り中ロックして追従
        if (
            not boxes
            and self._highlight_locked_track_id is not None
            and self._highlight_lock_last_frame is not None
            and abs(frame_idx - self._highlight_lock_last_frame) <= 15
        ):
            for snap in frame_snaps:
                if int(snap["track_id"]) == int(self._highlight_locked_track_id):
                    tid = int(snap["track_id"])
                    self._highlight_lock_last_frame = frame_idx
                    badge = f" [{self._highlight_locked_badge}]" if self._highlight_locked_badge else ""
                    boxes.append({
                        "x1": float(snap["x1"]),
                        "y1": float(snap["y1"]),
                        "x2": float(snap["x2"]),
                        "y2": float(snap["y2"]),
                        "label": f"{self.highlighted_panel_id}{badge} ID:{tid}",
                        "color_hex": "#00e5ff",
                        "source": "track",
                    })
                    self._last_highlight_info = {
                        "source": "track_locked",
                        "track_id": tid,
                        "badge": self._highlight_locked_badge,
                    }
                    break

        # 3. 事前作成済み配置図の行・列順（上から/下から・右から/左から）で映像内検出パネルと照合
        if not boxes and drone_x is not None and drone_y is not None and self.analysis_data is not None:
            fw, fh = self._get_current_video_size()
            match = match_panel_on_video_frame(
                target_panel_id=self.highlighted_panel_id,
                panel_items=self.panel_items,
                frame_idx=frame_idx,
                analysis_data=self.analysis_data,
                frame_w=fw,
                frame_h=fh,
                drone_x=drone_x,
                drone_y=drone_y,
                drone_width=self.drone_width,
                drone_height=self.drone_height,
            )
            if match is not None:
                self._last_highlight_info = match
                if match["source"] == "grid_match" and match["track_id"] is not None:
                    tid = int(match["track_id"])
                    self._highlight_locked_track_id = tid
                    self._highlight_lock_last_frame = frame_idx
                    self._highlight_locked_badge = str(match["badge"])
                    boxes.append({
                        "x1": float(match["x1"]),
                        "y1": float(match["y1"]),
                        "x2": float(match["x2"]),
                        "y2": float(match["y2"]),
                        "label": f"{self.highlighted_panel_id} [{match['badge']}] ID:{tid}",
                        "color_hex": "#00e5ff",
                        "source": "track",       # 実線描画
                    })
                else:
                    # 欠損スロット補間（YOLO未検出フレーム）
                    boxes.append({
                        "x1": float(match["x1"]),
                        "y1": float(match["y1"]),
                        "x2": float(match["x2"]),
                        "y2": float(match["y2"]),
                        "label": f"{self.highlighted_panel_id} [{match['badge']} 補間]",
                        "color_hex": "#facc15",
                        "source": "projected",   # 破線描画
                    })

        # 4. 未解析・検出ゼロ時のみ座標逆投影の破線枠へフォールバック
        if not boxes and self.highlighted_panel_geom is not None and drone_x is not None and drone_y is not None:
            wx, wy, ww, wh = self.highlighted_panel_geom
            fw, fh = self._get_current_video_size()
            x1, y1, x2, y2 = project_map_box_to_video(
                world_x=wx,
                world_y=wy,
                world_w=ww,
                world_h=wh,
                frame_w=fw,
                frame_h=fh,
                drone_x=drone_x,
                drone_y=drone_y,
                drone_width=self.drone_width,
                drone_height=self.drone_height,
            )
            if x2 > 0.0 and x1 < fw and y2 > 0.0 and y1 < fh:
                boxes.append({
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "label": f"{self.highlighted_panel_id} (推定)",
                    "color_hex": "#fb923c",
                    "source": "projected",
                })
                self._last_highlight_info = {"source": "projected"}

        self.frame_player.set_highlight_boxes(boxes)

    def _clear_live_anomaly_items(self):
        for item in self.live_anomaly_items:
            if item.scene() is self.scene:
                self.scene.removeItem(item)
        self.live_anomaly_items.clear()

        for item in self.live_checked_panel_items:
            if item.scene() is self.scene:
                self.scene.removeItem(item)
        self.live_checked_panel_items.clear()

    def _update_live_anomaly_regions_on_map(self, frame_idx: int, drone_x: float, drone_y: float):
        self._clear_live_anomaly_items()
        if self.analysis_data is None:
            return

        anomaly_labels = {
            normalize_cls_label(lbl)
            for lbl in self.app_config.get("voting", {}).get(
                "anomaly_labels", ["cluster_disconnection", "hotspot", "crack"]
            )
        }
        regions = get_live_frame_anomalies(
            frame_idx=frame_idx,
            analysis_data=self.analysis_data,
            anomaly_labels=anomaly_labels,
            drone_x=drone_x,
            drone_y=drone_y,
            drone_width=self.drone_width,
            drone_height=self.drone_height,
            panel_items=self.panel_items,
        )

        checked_panel_ids: set[str] = set()

        for reg in regions:
            cat = reg["category"]
            wx, wy = reg["world_x"], reg["world_y"]
            ww = max(reg["world_w"], self.drone_width * 0.06)
            wh = max(reg["world_h"], self.drone_height * 0.06)
            nearest_pid = reg.get("nearest_panel_id")
            nearest_dist = reg.get("nearest_distance")

            rect_item = QGraphicsRectItem(wx - ww / 2.0, wy - wh / 2.0, ww, wh)
            fill_color = self.LIVE_ANOMALY_COLORS.get(cat, QColor(239, 68, 68, 110))
            border_color = self.LIVE_ANOMALY_BORDERS.get(cat, QColor(220, 38, 38, 240))
            rect_item.setBrush(QBrush(fill_color))
            rect_item.setPen(QPen(border_color, 2.5))
            rect_item.setZValue(2.5)
            rect_item.setAcceptedMouseButtons(Qt.NoButton)

            nearest_txt = f" / 最短パネル: {nearest_pid} (距離: {nearest_dist})" if nearest_pid else ""
            rect_item.setToolTip(
                f"現在検知中の異常: ID:{reg['track_id']} ({CATEGORY_LABELS_JP.get(cat, cat)}){nearest_txt}"
            )
            self.scene.addItem(rect_item)
            self.live_anomaly_items.append(rect_item)

            # 右の配置図に出している検知枠に最短のパネルをシアン枠でチェック表示
            if nearest_pid and nearest_pid not in checked_panel_ids and nearest_pid in self.panel_items:
                checked_panel_ids.add(nearest_pid)
                p_item = self.panel_items[nearest_pid]
                pad = 2.5
                check_rect = QGraphicsRectItem(
                    p_item.center_x - (p_item.panel_width / 2.0) - pad,
                    p_item.center_y - (p_item.panel_height / 2.0) - pad,
                    p_item.panel_width + pad * 2.0,
                    p_item.panel_height + pad * 2.0,
                )
                check_rect.setBrush(QBrush(QColor(6, 182, 212, 55)))
                check_rect.setPen(QPen(QColor(8, 145, 178, 255), 3.0))
                check_rect.setZValue(3.0)
                check_rect.setAcceptedMouseButtons(Qt.NoButton)
                check_rect.setToolTip(
                    f"検知枠の最短パネル: {nearest_pid} (対象ID:{reg['track_id']}, 距離:{nearest_dist})"
                )
                self.scene.addItem(check_rect)
                self.live_checked_panel_items.append(check_rect)

    def apply_detected_anomalies_to_map(self):
        """
        既存CSV配置図モード: 動画上の生の検出座標とCSVのパネル座標を直接照合し、最寄りパネルを異常へ自動変更する
        自動作成配置図モード(Debug専用): 解析結果から配置図CSVをプロジェクトフォルダへ再生成し、配置図とチェック状態を更新する
        """
        if self.analysis_data is None:
            self.add_log("解析データがないため、配置図への自動反映をスキップしました。")
            return
        if not self.simulation_data:
            self.add_log("ドローン位置推定データがないため、配置図への自動反映をスキップしました。")
            return

        if self.app_mode == "debug" and self.use_auto_generated_layout:
            self._generate_and_save_auto_layout_csv(display_after=True)
            return

        anomaly_labels = {
            normalize_cls_label(lbl)
            for lbl in self.app_config.get("voting", {}).get(
                "anomaly_labels", ["cluster_disconnection", "hotspot", "crack"]
            )
        }

        mappings = map_anomalies_to_nearest_panels(
            analysis_data=self.analysis_data,
            sim_by_frame=self.sim_by_frame,
            sim_times=self.sim_times,
            sim_data=self.simulation_data,
            drone_width=self.drone_width,
            drone_height=self.drone_height,
            panel_items=self.panel_items,
            anomaly_labels=anomaly_labels,
        )

        # いったん全パネルを normal にリセットしてから最新解析結果を反映
        for pid, item in self.panel_items.items():
            item.set_panel_type("normal")
            self.panel_types[pid] = "normal"

        # 同一パネルに複数IDが紐づいた場合は最短距離のものを優先して反映
        best_by_panel: dict[str, dict[str, Any]] = {}
        for m in mappings:
            pid = str(m["panel_id"])
            prev = best_by_panel.get(pid)
            if prev is None or float(m["distance"]) < float(prev["distance"]):
                best_by_panel[pid] = m

        for pid, m in best_by_panel.items():
            cat = m["category"]
            if pid in self.panel_items:
                norm = self.panel_items[pid].set_panel_type(cat)
                self.panel_types[pid] = norm

        if self.project_state is not None:
            self.project_state.anomaly_mappings = mappings
            ProjectManager.save_panel_states(self.project_state, self.panel_types)
            ProjectManager.save_project_meta(self.project_state)

        self._refresh_anomaly_summary_and_table()
        self.add_log(f"配置図への異常自動反映完了: {len(mappings)}件の異常トラックを最寄りパネルへ割り当てました。")

    # -----------------------------------------------------------------
    # 異常パネル一覧テーブル・サマリー更新・クリックジャンプ
    # -----------------------------------------------------------------
    def _refresh_anomaly_summary_and_table(self):
        counts = {"normal": 0, "cluster": 0, "hotspot": 0, "crack": 0}
        for ptype in self.panel_types.values():
            norm = normalize_panel_category(ptype)
            counts[norm] = counts.get(norm, 0) + 1

        self.lbl_summary_counts.setText(
            f"正常: {counts['normal']} | クラスタ断線: {counts['cluster']} | "
            f"ホットスポット: {counts['hotspot']} | クラック: {counts['crack']}"
        )

        mapping_by_panel: dict[str, dict[str, Any]] = {}
        if self.project_state and self.project_state.anomaly_mappings:
            for m in self.project_state.anomaly_mappings:
                pid = str(m.get("panel_id", ""))
                if not pid:
                    continue
                prev = mapping_by_panel.get(pid)
                if prev is None or float(m.get("distance", float("inf"))) < float(prev.get("distance", float("inf"))):
                    mapping_by_panel[pid] = m

        abnormal_panels = [
            (pid, normalize_panel_category(ptype))
            for pid, ptype in self.panel_types.items()
            if normalize_panel_category(ptype) != "normal"
        ]
        abnormal_panels.sort(key=lambda x: x[0])

        self.anomaly_table.setRowCount(len(abnormal_panels))
        for row_idx, (pid, cat) in enumerate(abnormal_panels):
            item_obj = self.panel_items.get(pid)
            if item_obj:
                lr_str = (
                    f" (左{item_obj.from_left}/右{item_obj.from_right})"
                    if item_obj.from_left is not None and item_obj.from_right is not None
                    else ""
                )
                coord_str = f"({item_obj.center_x:.1f}, {item_obj.center_y:.1f}){lr_str}"
            else:
                coord_str = "-"

            m_info = mapping_by_panel.get(pid)
            tid_str = (
                f"ID:{m_info['track_id']}"
                if m_info
                else ("自動生成" if (self.app_mode == "debug" and self.use_auto_generated_layout) else "手動/CSV")
            )
            frame_str = str(m_info["best_frame"]) if m_info and "best_frame" in m_info else "-"

            self.anomaly_table.setItem(row_idx, 0, QTableWidgetItem(pid))
            self.anomaly_table.setItem(row_idx, 1, QTableWidgetItem(CATEGORY_LABELS_JP.get(cat, cat)))
            self.anomaly_table.setItem(row_idx, 2, QTableWidgetItem(coord_str))
            self.anomaly_table.setItem(row_idx, 3, QTableWidgetItem(tid_str))
            self.anomaly_table.setItem(row_idx, 4, QTableWidgetItem(frame_str))

    def _on_anomaly_table_clicked(self, row: int, _col: int):
        pid_item = self.anomaly_table.item(row, 0)
        if not pid_item:
            return
        pid = pid_item.text()
        panel_item = self.panel_items.get(pid)
        if panel_item:
            self.handle_panel_right_clicked_event(pid, panel_item.center_x, panel_item.center_y)

    # -----------------------------------------------------------------
    # 配置図操作（映像範囲追従ON/OFF・全体表示・回転・CSV読込・パネルクリック）
    # -----------------------------------------------------------------
    def _apply_video_synced_view(self, center_x: float, center_y: float) -> None:
        target_h = self.frame_player.get_displayed_video_height()
        if target_h <= 0:
            target_h = float(self.view.viewport().height())
        self.view.align_to_video_frame(
            center_x=center_x,
            center_y=center_y,
            drone_scene_width=self.drone_width,
            target_view_height_px=target_h,
            aligned_rotation_deg=270,
        )

    def _on_toggle_follow_drone(self, checked: bool):
        self.follow_drone_enabled = bool(checked)
        self._update_follow_button_style(self.follow_drone_enabled)
        if self.follow_drone_enabled:
            if self.sync_video_view_enabled:
                self.btn_sync_video_view.blockSignals(True)
                self.btn_sync_video_view.setChecked(False)
                self.btn_sync_video_view.blockSignals(False)
                self.sync_video_view_enabled = False
                self._update_sync_video_button_style(False)
            if hasattr(self, "drone_marker") and self.drone_marker.isVisible():
                pos = self.drone_marker.pos()
                focus_rect = QRectF(
                    pos.x() - self.drone_width * 0.85,
                    pos.y() - self.drone_height * 0.85,
                    self.drone_width * 1.7,
                    self.drone_height * 1.7,
                )
                self.view.fit_rect_preserving_orientation(focus_rect)
                self.view.centerOn(pos.x(), pos.y())
            self.add_log("配置図の映像範囲追従を ON にしました。")
        else:
            self.add_log("配置図の映像範囲追従を OFF にしました。")

    def _on_toggle_sync_video_view(self, checked: bool):
        self.sync_video_view_enabled = bool(checked)
        self._update_sync_video_button_style(self.sync_video_view_enabled)
        if self.sync_video_view_enabled:
            if self.follow_drone_enabled:
                self.btn_follow_drone.blockSignals(True)
                self.btn_follow_drone.setChecked(False)
                self.btn_follow_drone.blockSignals(False)
                self.follow_drone_enabled = False
                self._update_follow_button_style(False)
            if hasattr(self, "drone_marker") and self.drone_marker.isVisible():
                pos = self.drone_marker.pos()
                self._apply_video_synced_view(pos.x(), pos.y())
            else:
                self.view.current_rotation = 270
                rect = self.scene.itemsBoundingRect()
                rect.adjust(-20, -20, 20, 20)
                self.view.fit_rect_preserving_orientation(rect)
            self.add_log("配置図の映像同期ズーム（向き・縦幅一致追従）を ON にしました。")
        else:
            self.add_log("配置図の映像同期ズームを OFF にしました。")

    def _update_follow_button_style(self, enabled: bool):
        if enabled:
            self.btn_follow_drone.setText("映像範囲追従: ON")
            self.btn_follow_drone.setStyleSheet(
                "QPushButton { background-color: #0284c7; color: white; font-weight: bold; padding: 3px 8px; border-radius: 3px; }"
            )
        else:
            self.btn_follow_drone.setText("映像範囲追従: OFF")
            self.btn_follow_drone.setStyleSheet("padding: 3px 8px;")

    def _update_sync_video_button_style(self, enabled: bool):
        if enabled:
            self.btn_sync_video_view.setText("映像同期ズーム: ON")
            self.btn_sync_video_view.setStyleSheet(
                "QPushButton { background-color: #7c3aed; color: white; font-weight: bold; padding: 3px 8px; border-radius: 3px; }"
            )
        else:
            self.btn_sync_video_view.setText("映像同期ズーム: OFF")
            self.btn_sync_video_view.setStyleSheet("padding: 3px 8px;")

    def fit_entire_map(self):
        if self.follow_drone_enabled:
            self.btn_follow_drone.setChecked(False)
        if self.sync_video_view_enabled:
            self.btn_sync_video_view.setChecked(False)
        rect = self.scene.itemsBoundingRect()
        rect.adjust(-20, -20, 20, 20)
        self.view.fit_rect_preserving_orientation(rect)

    def rotate_map(self):
        if self.sync_video_view_enabled:
            self.btn_sync_video_view.blockSignals(True)
            self.btn_sync_video_view.setChecked(False)
            self.btn_sync_video_view.blockSignals(False)
            self.sync_video_view_enabled = False
            self._update_sync_video_button_style(False)
        if hasattr(self, "view"):
            self.view.rotate_view(90)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.sync_video_view_enabled and hasattr(self, "drone_marker") and self.drone_marker.isVisible():
            pos = self.drone_marker.pos()
            self._apply_video_synced_view(pos.x(), pos.y())

    def setup_drone_marker(self):
        self.drone_marker = QGraphicsRectItem(
            -self.drone_width / 2.0, -self.drone_height / 2.0, self.drone_width, self.drone_height
        )
        self.drone_marker.setBrush(Qt.NoBrush)
        self.drone_marker.setPen(QPen(QColor(220, 38, 38), 4))
        self.drone_marker.setZValue(2.0)
        self.drone_marker.setAcceptedMouseButtons(Qt.NoButton)
        self.drone_marker.setVisible(False)
        self.scene.addItem(self.drone_marker)

        self.selected_panel_marker = QGraphicsRectItem()
        self.selected_panel_marker.setBrush(Qt.NoBrush)
        self.selected_panel_marker.setPen(QPen(QColor(0, 200, 255), 3.5, Qt.DashLine))
        self.selected_panel_marker.setZValue(3.5)
        self.selected_panel_marker.setAcceptedMouseButtons(Qt.NoButton)
        self.selected_panel_marker.setVisible(False)
        self.scene.addItem(self.selected_panel_marker)

    def load_simulation_data(self, csv_path: Path):
        self.simulation_data = []
        self.sim_times = []
        self.sim_by_frame = {}
        self.last_jumped_panel_id = None
        self.jump_candidate_times = []

        if not csv_path.is_file():
            self.add_log("位置推定データ(drone_loc.csv)が見つかりません。")
            return

        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    t = float(row["video_time_s"])
                    x = float(row["estimated_center_x"])
                    y = float(row["estimated_center_y"])
                    if not math.isnan(x) and not math.isnan(y):
                        self.simulation_data.append({"t": t, "x": x, "y": y})
                        self.sim_times.append(t)
                        if "frame_idx" in row and row["frame_idx"] != "":
                            self.sim_by_frame[int(float(row["frame_idx"]))] = (x, y)
                except (ValueError, KeyError):
                    pass

        self.add_log(f"位置推定データを読み込みました: {len(self.simulation_data)}フレーム分")

    def _find_best_pass_candidates(self, panel_x: float, panel_y: float) -> list[dict[str, Any]]:
        half_w = self.drone_width / 2.0
        half_h = self.drone_height / 2.0

        in_view_points = []
        for idx, pt in enumerate(self.simulation_data):
            dx = abs(pt["x"] - panel_x)
            dy = abs(pt["y"] - panel_y)
            if dx <= half_w and dy <= half_h:
                dist = math.hypot(dx, dy)
                in_view_points.append({"frame_idx": idx, "t": pt["t"], "x": pt["x"], "y": pt["y"], "dist": dist, "in_view": True})

        if in_view_points:
            passes: list[list[dict[str, Any]]] = [[in_view_points[0]]]
            for pt in in_view_points[1:]:
                if pt["t"] - passes[-1][-1]["t"] > 2.0:
                    passes.append([pt])
                else:
                    passes[-1].append(pt)

            best_per_pass = [min(group, key=lambda p: p["dist"]) for group in passes]
            best_per_pass.sort(key=lambda p: p["dist"])
            return best_per_pass

        nearest_idx = min(
            range(len(self.simulation_data)),
            key=lambda i: math.hypot(self.simulation_data[i]["x"] - panel_x, self.simulation_data[i]["y"] - panel_y),
        )
        nearest = self.simulation_data[nearest_idx]
        dist = math.hypot(nearest["x"] - panel_x, nearest["y"] - panel_y)
        return [{"frame_idx": nearest_idx, "t": nearest["t"], "x": nearest["x"], "y": nearest["y"], "dist": dist, "in_view": False}]

    def handle_panel_right_clicked_event(self, panel_id: str, panel_x: float, panel_y: float):
        item = self.panel_items.get(panel_id)
        if item and hasattr(self, "selected_panel_marker"):
            pad = 4.0
            self.selected_panel_marker.setRect(
                panel_x - (item.panel_width / 2.0) - pad,
                panel_y - (item.panel_height / 2.0) - pad,
                item.panel_width + pad * 2.0,
                item.panel_height + pad * 2.0,
            )
            self.selected_panel_marker.setVisible(True)

        # 右クリックごとにロックを解除してジャンプ先で新規グリッド照合させる
        self._highlight_locked_track_id = None
        self._highlight_lock_last_frame = None
        self._highlight_locked_badge = ""
        self._last_highlight_info = None

        if item is not None:
            self.highlighted_panel_id = panel_id
            if self.app_mode == "debug" and self.use_auto_generated_layout:
                self.highlighted_panel_track_id = self._resolve_track_id_for_panel(panel_id)
            else:
                # 事前作成済み配置図では常にグリッド順照合を優先
                self.highlighted_panel_track_id = None
            self.highlighted_panel_geom = (
                float(item.center_x),
                float(item.center_y),
                float(item.panel_width),
                float(item.panel_height),
            )
            if not hasattr(self.frame_player, "set_highlight_boxes") and not self._warned_missing_highlight_api:
                self._warned_missing_highlight_api = True
                self.add_log(
                    "※ 映像上のパネルハイライト表示には frame_player.py への set_highlight_boxes() / clear_highlight_boxes() 追加が必要です。"
                )

        if not self.simulation_data:
            self.view.centerOn(panel_x, panel_y)
            self._update_video_panel_highlight(self.frame_player.current_frame_idx, None, None)
            self.add_log(f"パネルID: {panel_id} を選択しました（位置データ未読込のため配置図中央へ移動）。")
            return

        if self.last_jumped_panel_id == panel_id and self.jump_candidate_times:
            self.jump_candidate_index = (self.jump_candidate_index + 1) % len(self.jump_candidate_times)
        else:
            self.last_jumped_panel_id = panel_id
            self.jump_candidate_times = self._find_best_pass_candidates(panel_x, panel_y)
            self.jump_candidate_index = 0

        target = self.jump_candidate_times[self.jump_candidate_index]
        self.frame_player.pause()
        self.frame_player.seek_time_s(target["t"], emit_signal=True)

        # 同一フレーム上で別パネルを右クリックした場合にも確実に再照合する
        if self._last_highlight_info is None:
            cur_f = self.frame_player.current_frame_idx
            cur_t = cur_f / max(self.frame_player.fps, 1e-6)
            dxy = self._get_drone_position_for_frame(cur_f, cur_t)
            if dxy is not None:
                self._update_video_panel_highlight(cur_f, dxy[0], dxy[1])
            else:
                self._update_video_panel_highlight(cur_f, None, None)

        if not self.follow_drone_enabled and not self.sync_video_view_enabled:
            self.view.centerOn(panel_x, panel_y)

        status_txt = "画角内" if target["in_view"] else "画角外(最寄り地点)"
        cand_info = f"候補 {self.jump_candidate_index + 1}/{len(self.jump_candidate_times)}"
        self.add_log(
            f"[ジャンプ] パネルID: {panel_id} ({status_txt}, {cand_info}) -> "
            f"時間: {target['t']:.2f}秒 (距離: {target['dist']:.1f})"
        )

        hl = self._last_highlight_info
        if hl is not None and hl.get("source") in ("grid_match", "grid_interp"):
            edges = [
                lbl
                for flag, lbl in (
                    (hl.get("top_edge_visible"), "上端"),
                    (hl.get("bottom_edge_visible"), "下端"),
                    (hl.get("left_edge_visible"), "左端"),
                    (hl.get("right_edge_visible"), "右端"),
                )
                if flag
            ]
            edge_str = "/".join(edges) if edges else "なし(中央付近)"
            mode_str = f"検出ID:{hl['track_id']}" if hl["source"] == "grid_match" else "欠損補間"
            self.add_log(
                f"  [照合] 配置図: 上{hl['map_row_from_top']}/下{hl['map_row_from_bottom']}行目 "
                f"・左{hl['map_col_from_left']}/右{hl['map_col_from_right']}個目 (可視端: {edge_str}) "
                f"-> 映像: 上{hl['vid_row_from_top']}行目/右{hl['vid_col_from_right']}個目 "
                f"({mode_str}, 基準: {hl['row_anchor']}/{hl['col_anchor']})"
            )

    def handle_panel_clicked_event(self, panel_id: str, new_type: str):
        self.panel_types[panel_id] = normalize_panel_category(new_type)
        self._refresh_anomaly_summary_and_table()
        if self.project_state is not None:
            if self.app_mode == "debug" and self.use_auto_generated_layout:
                self._sync_auto_csv_types()
            else:
                ProjectManager.save_panel_states(self.project_state, self.panel_types)
                ProjectManager.save_project_meta(self.project_state)

    def _sync_auto_csv_types(self) -> None:
        """
        自動作成配置図表示中に手動クリック変更があった際、プロジェクトフォルダ内の自動生成CSVのTypeも同期更新する。
        """
        if self.app_mode != "debug":
            return
        auto_csv = self._get_auto_layout_csv_path()
        if auto_csv is None or not auto_csv.is_file():
            return
        try:
            with open(auto_csv, mode="r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or []
                rows = list(reader)
            if not fieldnames:
                return
            for row in rows:
                pid = row.get("Final_ID", "")
                if pid in self.panel_types:
                    row["Type"] = normalize_panel_category(self.panel_types[pid])
            with open(auto_csv, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        except Exception:
            pass

    def load_panel_info_csv(self):
        default_dir = str(self.project_state.project_dir) if self.project_state else str(BASE_DIR)
        csv_path, _ = QFileDialog.getOpenFileName(
            self, "判定結果CSVを読み込む", default_dir, "CSVファイル (*.csv);;すべてのファイル (*)"
        )
        if not csv_path:
            return

        applied_count = 0
        unmatched_count = 0
        try:
            for enc in ("utf-8-sig", "utf-8", "shift_jis"):
                try:
                    with open(csv_path, mode="r", newline="", encoding=enc) as f:
                        rows = list(csv.DictReader(f))
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise UnicodeDecodeError("csv", b"", 0, 1, "文字コードを判別できませんでした")

            for row in rows:
                panel_id = (row.get("Final_ID") or row.get("panel_id") or row.get("ID") or "").strip()
                raw_type = (row.get("Type") or row.get("final_label") or row.get("label") or "").strip()
                if not panel_id:
                    continue
                if panel_id in self.panel_items:
                    norm_type = self.panel_items[panel_id].set_panel_type(raw_type)
                    self.panel_types[panel_id] = norm_type
                    applied_count += 1
                else:
                    unmatched_count += 1

            self._refresh_anomaly_summary_and_table()
            if self.project_state is not None:
                if self.app_mode == "debug" and self.use_auto_generated_layout:
                    self._sync_auto_csv_types()
                else:
                    ProjectManager.save_panel_states(self.project_state, self.panel_types)
                    ProjectManager.save_project_meta(self.project_state)

            self.add_log(
                f"CSV適用完了 ({os.path.basename(csv_path)}): 反映={applied_count}件 / 未一致ID={unmatched_count}件"
            )
        except Exception as e:
            self.add_log(f"CSV読み込みエラー: {e}")

    def load_panels_from_csv(self, filepath: str, layout_id: int):
        try:
            with open(filepath, newline="", encoding="utf-8-sig") as csvfile:
                reader = csv.DictReader(csvfile)
                offset_x = 600.0
                offset_y = -800.0

                for row in reader:
                    panel_id = row.get("Final_ID", "unknown")
                    x = float(row["x_coord"])
                    y = float(row["y_coord"])

                    panel_type = normalize_panel_category(row.get("Type", "normal"))
                    self.panel_types[panel_id] = panel_type

                    from_left = int(row["from_left"]) if row.get("from_left") not in (None, "") else None
                    from_right = int(row["from_right"]) if row.get("from_right") not in (None, "") else None
                    row_index = int(row["row_index"]) if row.get("row_index") not in (None, "") else None
                    raw_tid = row.get("track_id")
                    track_id = int(float(raw_tid)) if raw_tid not in (None, "") else None

                    custom_w = float(row["panel_width"]) if row.get("panel_width") not in (None, "") else None
                    custom_h = float(row["panel_height"]) if row.get("panel_height") not in (None, "") else None

                    if layout_id == 0:
                        pw = custom_w if custom_w is not None else PANEL_WIDTH_ID2
                        ph = custom_h if custom_h is not None else PANEL_HEIGHT_ID2
                        panel = SolarPanelItem(
                            panel_id, x, y, pw, ph,
                            from_left=from_left, from_right=from_right, row_index=row_index, track_id=track_id,
                        )
                    elif layout_id == 1:
                        pw = custom_w if custom_w is not None else PANEL_WIDTH_ID1
                        ph = custom_h if custom_h is not None else PANEL_HEIGHT_ID1
                        panel = SolarPanelItem(
                            panel_id, x, y, pw, ph,
                            from_left=from_left, from_right=from_right, row_index=row_index, track_id=track_id,
                        )
                    elif layout_id == 2:
                        x_r = -y + offset_x
                        y_r = x + offset_y
                        pw = custom_w if custom_w is not None else PANEL_WIDTH_ID2
                        ph = custom_h if custom_h is not None else PANEL_HEIGHT_ID2
                        panel = SolarPanelItem(
                            panel_id, x_r, y_r, pw, ph,
                            from_left=from_left, from_right=from_right, row_index=row_index, track_id=track_id,
                        )
                    else:
                        continue

                    panel.set_panel_type(panel_type)
                    panel.signals.clicked.connect(self.handle_panel_clicked_event)
                    panel.signals.right_clicked.connect(self.handle_panel_right_clicked_event)
                    self.scene.addItem(panel)
                    self.panel_items[panel_id] = panel
                    if track_id is not None:
                        self.panel_track_ids[panel_id] = track_id

        except FileNotFoundError:
            self.add_log(f"警告: 配置図CSVが見つかりませんでした ({filepath})")
        except KeyError as e:
            self.add_log(f"CSVの列名エラー: {e} という列が見つかりません。")

    def change_params_map(self, *_args, save_meta: bool = True):
        selected = self.combo_panel.currentText()
        if selected == "電気所1,2":
            self.timestamp_path = TIMESTAMP_CSV_PATH_ID2
            self.drone_width = DRONE_WIDTH_ID2
            self.drone_height = DRONE_HEIGHT_ID2
        elif selected == "電気所3,4":
            self.timestamp_path = TIMESTAMP_CSV_PATH_ID1
            self.drone_width = DRONE_WIDTH_ID1
            self.drone_height = DRONE_HEIGHT_ID1

        if self.app_mode == "debug" and self.use_auto_generated_layout:
            auto_csv = self._get_auto_layout_csv_path()
            if auto_csv is not None and auto_csv.is_file():
                self._load_auto_generated_layout(auto_csv)
            else:
                self.set_map(selected)
        else:
            self.set_map(selected)

        if save_meta and self.project_state is not None:
            self.project_state.map_selection = selected
            ProjectManager.save_project_meta(self.project_state)

    def set_map(self, selected_text: str):
        self.view.cancel_interaction()
        self._clear_video_panel_highlight()
        self._clear_live_anomaly_items()
        self.scene.clear()
        self.panel_items.clear()
        self.panel_types.clear()
        self.panel_track_ids.clear()
        self.last_jumped_panel_id = None
        self.jump_candidate_times = []

        self.view.resetTransform()
        self.view.current_rotation = 0

        if not (self.app_mode == "debug" and self.use_auto_generated_layout):
            if selected_text == "電気所1,2":
                self.load_panels_from_csv(PANEL_ID2_1_PATH, 0)
                self.load_panels_from_csv(PANEL_ID2_2_PATH, 2)
            elif selected_text == "電気所3,4":
                self.load_panels_from_csv(PANEL_ID1_PATH, 1)

        self.setup_drone_marker()
        self._refresh_anomaly_summary_and_table()
        rect = self.scene.itemsBoundingRect()
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0:
            rect = QRectF(-self.drone_width, -self.drone_height, self.drone_width * 2.0, self.drone_height * 2.0)
        rect.adjust(-20, -20, 20, 20)
        self.view.fit_rect_preserving_orientation(rect)

    # -----------------------------------------------------------------
    # 詳細設定・UI状態更新・ワーカーコールバック
    # -----------------------------------------------------------------
    def open_settings_dialog(self):
        dlg = SettingsDialog(self.app_config, self)
        if dlg.exec():
            self.app_config = dlg.get_config()
            if self.app_mode == "debug":
                self.app_config["auto_layout"] = dict(self.auto_layout_params)
            save_app_config(self.app_config)
            self.frame_player.set_app_config(self.app_config)
            self.add_log(
                f"設定を保存しました (プリセット: {self.app_config['model_preset']}, "
                f"分類形式: {self.app_config['paths'].get('cls_model_type', 'auto')}, "
                f"確定フレーム数: {self.app_config['voting']['confirm_threshold']})"
            )

    def _on_worker_progress(self, current: int, total: int, stage_name: str):
        self.lbl_progress_stage.setText(stage_name)
        if total > 0:
            pct = int(round((current / total) * 100))
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(max(0, min(100, pct)))

    def _on_worker_error(self, err_msg: str):
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.lbl_progress_stage.setText("エラー停止")
        self._set_controls_enabled(True)
        self.add_log(f"エラーが発生しました: {err_msg}")
        QMessageBox.critical(self, "処理エラー", err_msg)

    def _set_controls_enabled(self, enabled: bool):
        self.btn_new_project.setEnabled(enabled)
        self.btn_open_project.setEnabled(enabled)
        self.btn_settings.setEnabled(enabled)
        self.btn_auto_map.setEnabled(enabled)
        self.btn_load_csv.setEnabled(enabled)
        self.combo_panel.setEnabled(enabled)
        self.combo_layout_source.setEnabled(enabled and self.app_mode == "debug")
        self._update_debug_bar_enabled(enabled)
        if enabled:
            self._update_ui_state()
        else:
            self.btn_run_analysis.setEnabled(False)
            self.btn_export.setEnabled(False)

    def _update_ui_state(self):
        has_proj = self.project_state is not None
        self.btn_run_analysis.setEnabled(has_proj)
        self.btn_export.setEnabled(has_proj)
        if has_proj and self.project_state is not None:
            status_tag = "解析済" if self.analysis_data is not None else "未解析"
            vname = Path(self.project_state.video_path).name
            self.project_info_edit.setText(
                f"[{status_tag}] {self.project_state.project_name}  |  動画: {vname}  |  フォルダ: {self.project_state.project_dir}"
            )
        else:
            self.project_info_edit.clear()
        self._update_debug_bar_enabled(True)

    def add_log(self, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_area.append(f"[{ts}] {text}")
        cursor = self.log_area.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.log_area.setTextCursor(cursor)


def parse_cli_args() -> str:
    parser = argparse.ArgumentParser(description="PV-Anomaly-Detection GUI")
    parser.add_argument(
        "--mode",
        choices=["release", "debug"],
        default=None,
        help="起動モードを指定 (release: 既存CSV配置図, debug: 自動作成配置図と既存CSV配置図を切替可能)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="debugモードで起動する (--mode debug と同等)",
    )
    args, _ = parser.parse_known_args()
    if args.debug or args.mode == "debug":
        return "debug"
    return "release"


def main():
    app_mode = parse_cli_args()

    dirname = os.path.dirname(PySide6.__file__)
    plugin_path = os.path.join(dirname, "plugins", "platforms")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path

    app = QApplication(sys.argv)
    window = MainWindow(app_mode=app_mode)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()