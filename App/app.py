import os
import sys
import csv
import math
import bisect

import PySide6
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QFileDialog,
    QLineEdit,
    QTextEdit,
    QStackedWidget,
    QSlider,
    QGraphicsRectItem,
    QGraphicsView,
    QGraphicsScene,
    QComboBox,
)
from PySide6.QtGui import QBrush, QPen, QColor, QPainter, QTextCursor, QPdfWriter, QPageSize
from PySide6.QtCore import Qt, QUrl, QRectF, QObject, Signal
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget

from worker import BackProcessWorker
from config_manager import load_app_config, save_app_config
from settings_dialog import SettingsDialog

'''
各種定数設定
'''
WINDOW_WIDTH = 1600
WINDOW_HEIGHT = 750

PANEL_WIDTH_ID1 = 75
PANEL_HEIGHT_ID1 = 40
PANEL_WIDTH_ID2 = 24
PANEL_HEIGHT_ID2 = 12.8

DRONE_WIDTH_ID1 = 1184.192004
DRONE_HEIGHT_ID1 = 1494.789126
DRONE_WIDTH_ID2 = 380
DRONE_HEIGHT_ID2 = 500

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_MP4_PATH = os.path.join(BASE_DIR, "result/annotated_video.mp4")
OUTPUT_PDF_PATH = os.path.join(BASE_DIR, "result/panel_result.pdf")
OUTPUT_CSV_PATH = os.path.join(BASE_DIR, "result", "panel_result.csv")
PANEL_ID1_PATH = os.path.join(BASE_DIR, "data", "ID1.csv")
PANEL_ID2_1_PATH = os.path.join(BASE_DIR, "data", "ID2_1.csv")
PANEL_ID2_2_PATH = os.path.join(BASE_DIR, "data", "ID2_2.csv")
TIMESTAMP_CSV_PATH_ID1 = os.path.join(BASE_DIR, "data", "time_stamp1.csv")
TIMESTAMP_CSV_PATH_ID2 = os.path.join(BASE_DIR, "data", "time_stamp2.csv")
SIMULATION_CSV_PATH = os.path.join(BASE_DIR, "data", "drone_loc.csv")


def normalize_panel_type(raw_type: str) -> str:
    """
    CSVやクリックイベントのラベル表記ゆれを統一する
    """
    t = str(raw_type).strip().lower()
    if t in ("cluster", "cluster_disconnection"):
        return "cluster"
    if t in ("hotspot", "hot"):
        return "hotspot"
    if t == "crack":
        return "crack"
    return "normal"


class SolarPanelView(QGraphicsView):
    """
    操作可能なソーラーパネル表示用ビュー
    """

    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.is_panning = False
        self.pan_start_pos = None
        self.current_rotation = 0

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            scene_pos = self.mapToScene(event.position().toPoint())
            print(f"クリックしたシーン座標: X={scene_pos.x():.2f}, Y={scene_pos.y():.2f}")

            item = self.itemAt(event.position().toPoint())
            if item and isinstance(item, SolarPanelItem):
                super().mousePressEvent(event)
            else:
                self.is_panning = True
                self.pan_start_pos = event.position().toPoint()
                self.setCursor(Qt.ClosedHandCursor)
                event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.is_panning and self.pan_start_pos:
            current_pos = event.position().toPoint()
            delta = current_pos - self.pan_start_pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self.pan_start_pos = current_pos
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.is_panning:
            self.is_panning = False
            self.pan_start_pos = None
            self.setCursor(Qt.ArrowCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        angle = event.angleDelta().y()
        if angle == 0:
            return
        zoom_in_factor = 1.15
        zoom_out_factor = 1.0 / zoom_in_factor
        zoom_factor = zoom_in_factor if angle > 0 else zoom_out_factor
        self.scale(zoom_factor, zoom_factor)

    def rotate_view(self, angle):
        self.current_rotation = (self.current_rotation + angle) % 360
        self.rotate(angle)


class PanelSignals(QObject):
    """
    パネルクリック時のシグナル用クラス
    """
    clicked = Signal(str, str)
    right_clicked = Signal(str, float, float)


class SolarPanelItem(QGraphicsRectItem):
    """
    クリック可能なソーラーパネル用の四角形
    - 左クリック: 異常種別の切り替え
    - 右クリック: 該当パネルが映る動画・ドローン位置へジャンプ
    """

    TYPE_BRUSHES = {
        "normal": QColor(100, 150, 255, 180),   # 青
        "cluster": QColor(255, 100, 100, 180),  # 赤
        "hotspot": QColor(100, 255, 100, 180),  # 緑
        "crack": QColor(255, 255, 100, 180),    # 黄
    }

    def __init__(self, panel_id, x, y, width, height):
        super().__init__()
        self.signals = PanelSignals()

        self.center_x = float(x)
        self.center_y = float(y)
        self.panel_width = float(width)
        self.panel_height = float(height)

        top_left_x = x - (width / 2)
        top_left_y = y - (height / 2)
        self.setRect(top_left_x, top_left_y, width, height)
        self.panel_id = panel_id
        self.panel_type = "normal"

        self.set_panel_type("normal")
        self.setPen(QPen(QColor(50, 100, 200), 1))
        self.setAcceptHoverEvents(True)

    def set_panel_type(self, raw_type: str) -> str:
        norm = normalize_panel_type(raw_type)
        self.panel_type = norm
        color = self.TYPE_BRUSHES.get(norm, self.TYPE_BRUSHES["normal"])
        self.setBrush(QBrush(color))
        return norm

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            cycle = ["normal", "cluster", "hotspot", "crack"]
            next_idx = (cycle.index(self.panel_type) + 1) % len(cycle) if self.panel_type in cycle else 0
            self.set_panel_type(cycle[next_idx])
            print(f"パネルID: {self.panel_id} -> {self.panel_type}")
            self.signals.clicked.emit(self.panel_id, self.panel_type)
            event.accept()
            return

        if event.button() == Qt.RightButton:
            self.signals.right_clicked.emit(self.panel_id, self.center_x, self.center_y)
            event.accept()
            return

        super().mousePressEvent(event)


class MainWindow(QMainWindow):
    """
    アプリ本体のウィンドウ
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PV-Anomaly-Detection")
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)

        self.init_params()
        self.create_layout()
        self.set_map(self.combo_panel.currentText())

        container = QWidget()
        container.setLayout(self.main_layout)
        self.setCentralWidget(container)

    def init_params(self):
        self.app_config = load_app_config()
        self.video_path = None
        self.is_playing = False

        self.timestamp_path = TIMESTAMP_CSV_PATH_ID2
        self.drone_width = DRONE_WIDTH_ID2
        self.drone_height = DRONE_HEIGHT_ID2

        self.panel_types: dict[str, str] = {}
        self.panel_items: dict[str, SolarPanelItem] = {}

        # 右クリック連続ジャンプ用の状態管理
        self.last_jumped_panel_id: str | None = None
        self.jump_candidate_times: list[dict] = []
        self.jump_candidate_index: int = 0

    def create_layout(self):
        self.main_layout = QHBoxLayout()
        self.func_layout = QVBoxLayout()
        self.panel_layout = QVBoxLayout()
        self.btn_layout = QHBoxLayout()
        self.top_layout = QHBoxLayout()

        # シーンとビューのセットアップ
        self.scene = QGraphicsScene()
        self.view = SolarPanelView(self.scene)
        self.view.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)

        # ファイルパス表示用
        self.path_input = QLineEdit()
        self.path_input.setReadOnly(True)

        # 上部ボタン群
        self.btn_file = QPushButton("ファイルを開く")
        self.btn_file.clicked.connect(self.open_file)

        self.btn_run = QPushButton("実行")
        self.btn_run.clicked.connect(self.run_process)

        self.btn_play_file = QPushButton("動画再生")
        self.btn_play_file.clicked.connect(self.load_and_play_video)

        self.btn_settings = QPushButton("詳細設定")
        self.btn_settings.clicked.connect(self.open_settings_dialog)

        self.top_layout.addWidget(self.path_input)
        self.top_layout.addWidget(self.btn_file)
        self.top_layout.addWidget(self.btn_run)
        self.top_layout.addWidget(self.btn_play_file)
        self.top_layout.addWidget(self.btn_settings)

        # ログ表示部分
        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setMaximumHeight(150)

        # mp4ファイル表示部分
        self.stacked_widget = QStackedWidget()
        self.stacked_widget.setMinimumHeight(400)

        self.video_placeholder = QLabel("mp4表示エリア")
        self.video_placeholder.setAlignment(Qt.AlignCenter)
        self.video_placeholder.setStyleSheet("background-color: white; color: gray; font-size: 20px;")
        self.video_placeholder.setMinimumHeight(400)

        self.video_widget = QVideoWidget()
        self.video_widget.setMinimumHeight(400)

        self.stacked_widget.addWidget(self.video_placeholder)
        self.stacked_widget.addWidget(self.video_widget)

        # 動画プレイヤー
        self.media_player = QMediaPlayer()
        self.media_player.setVideoOutput(self.video_widget)

        # 再生・停止ボタン、シークバー
        self.control_layout = QHBoxLayout()

        self.btn_play_and_pause = QPushButton("再生 / 停止")
        self.btn_play_and_pause.clicked.connect(self.control_video)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)

        self.media_player.durationChanged.connect(self.slider.setMaximum)
        self.media_player.positionChanged.connect(self.slider.setValue)
        self.media_player.positionChanged.connect(self.update_drone_position)
        self.slider.sliderMoved.connect(self.media_player.setPosition)

        self.combo_speed = QComboBox()
        speeds = [f"{i * 0.25:.2f}x" for i in range(1, 13)]
        self.combo_speed.addItems(speeds)
        self.combo_speed.setCurrentText("1.00x")
        self.combo_speed.currentTextChanged.connect(self.change_playback_speed)

        self.control_layout.addWidget(self.btn_play_and_pause)
        self.control_layout.addWidget(self.slider)
        self.control_layout.addWidget(self.combo_speed)

        self.func_layout.addLayout(self.top_layout)
        self.func_layout.addWidget(self.log_area)
        self.func_layout.addWidget(self.stacked_widget)
        self.func_layout.addLayout(self.control_layout)

        # 右側：配置図選択・操作ボタン
        self.combo_panel = QComboBox()
        self.combo_panel.addItems(["電気所1,2", "電気所3,4"])
        self.combo_panel.currentTextChanged.connect(self.change_params_map)

        btn_rotate = QPushButton("回転")
        btn_rotate.clicked.connect(self.rotate_map)

        btn_load_csv = QPushButton("CSV読込")
        btn_load_csv.clicked.connect(self.load_panel_info_csv)

        btn_save = QPushButton("保存")
        btn_save.clicked.connect(self.save_scene)

        self.btn_layout.addWidget(btn_rotate)
        self.btn_layout.addWidget(btn_load_csv)
        self.btn_layout.addWidget(btn_save)

        self.panel_layout.addWidget(self.combo_panel)
        self.panel_layout.addWidget(self.view)
        self.panel_layout.addLayout(self.btn_layout)

        self.main_layout.addLayout(self.func_layout)
        self.main_layout.addLayout(self.panel_layout)

    def open_settings_dialog(self):
        dlg = SettingsDialog(self.app_config, self)
        if dlg.exec():
            self.app_config = dlg.get_config()
            save_app_config(self.app_config)
            self.add_log(
                f"設定を保存しました (プリセット: {self.app_config['model_preset']}, "
                f"分類形式: {self.app_config['paths'].get('cls_model_type', 'auto')}, "
                f"閾値: {self.app_config['voting']['compare_op']} {self.app_config['voting']['min_vote_confidence']}, "
                f"確定フレーム数: {self.app_config['voting']['confirm_threshold']})"
            )

    def setup_drone_marker(self):
        """
        ドローンの映像範囲と選択パネルハイライトの作成
        """
        self.drone_marker = QGraphicsRectItem(
            -self.drone_width / 2, -self.drone_height / 2, self.drone_width, self.drone_height
        )
        self.drone_marker.setBrush(Qt.NoBrush)
        self.drone_marker.setPen(QPen(Qt.red, 5))
        self.drone_marker.setZValue(2.0)
        self.drone_marker.setVisible(False)
        self.scene.addItem(self.drone_marker)

        self.selected_panel_marker = QGraphicsRectItem()
        self.selected_panel_marker.setBrush(Qt.NoBrush)
        self.selected_panel_marker.setPen(QPen(QColor(0, 220, 255), 3, Qt.DashLine))
        self.selected_panel_marker.setZValue(3.0)
        self.selected_panel_marker.setVisible(False)
        self.scene.addItem(self.selected_panel_marker)

    def open_file(self):
        self.video_path, _ = QFileDialog.getOpenFileName(
            self, "ファイルを開く", "", "動画ファイル (*.mp4 *.avi *.mov);;すべてのファイル(*)"
        )
        if self.video_path:
            self.path_input.setText(self.video_path)
            self.add_log(f"ファイルを選択しました: {self.video_path}")

    def save_scene(self):
        rect = self.scene.itemsBoundingRect()
        rect.adjust(-20, -20, 20, 20)

        self.save_panel_info()

        if OUTPUT_PDF_PATH.endswith(".pdf"):
            os.makedirs(os.path.dirname(OUTPUT_PDF_PATH), exist_ok=True)
            writer = QPdfWriter(OUTPUT_PDF_PATH)
            writer.setPageSize(QPageSize(QPageSize.A4))
            writer.setResolution(300)

            painter = QPainter(writer)
            target_rect = QRectF(0, 0, writer.width(), writer.height())
            painter.fillRect(target_rect, Qt.white)
            self.scene.render(painter, target=target_rect, source=rect)
            painter.end()

            self.add_log(f"PDFとして保存しました: {OUTPUT_PDF_PATH}")

    def save_panel_info(self):
        if not self.panel_types:
            self.add_log("出力するデータがありません。")
            return

        try:
            os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
            with open(OUTPUT_CSV_PATH, mode="w", newline="", encoding="utf-8") as csvfile:
                fieldnames = ["Final_ID", "Type"]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for panel_id, panel_type in self.panel_types.items():
                    writer.writerow({"Final_ID": panel_id, "Type": panel_type})

            self.add_log(f"CSVとして保存しました: {OUTPUT_CSV_PATH}")
        except Exception as e:
            self.add_log(f"CSV書き込みエラー: {e}")

    def load_panel_info_csv(self):
        """
        出力済みのCSVファイルを読み込み、配置図上のパネルの色・状態へ一括適用する
        """
        default_dir = os.path.dirname(OUTPUT_CSV_PATH) if os.path.exists(os.path.dirname(OUTPUT_CSV_PATH)) else BASE_DIR
        csv_path, _ = QFileDialog.getOpenFileName(
            self, "判定結果CSVを読み込む", default_dir, "CSVファイル (*.csv);;すべてのファイル (*)"
        )
        if not csv_path:
            return

        applied_count = 0
        unmatched_count = 0
        type_counts: dict[str, int] = {"normal": 0, "cluster": 0, "hotspot": 0, "crack": 0}

        try:
            # UTF-8 / Shift-JIS 両対応で読み込み
            for enc in ("utf-8-sig", "utf-8", "shift_jis"):
                try:
                    with open(csv_path, mode="r", newline="", encoding=enc) as f:
                        reader = csv.DictReader(f)
                        rows = list(reader)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise UnicodeDecodeError("csv", b"", 0, 1, "文字コードを判別できませんでした")

            for row in rows:
                panel_id = (
                    row.get("Final_ID")
                    or row.get("panel_id")
                    or row.get("ID")
                    or ""
                ).strip()
                raw_type = (
                    row.get("Type")
                    or row.get("final_label")
                    or row.get("label")
                    or ""
                ).strip()
                if not panel_id:
                    continue

                if panel_id in self.panel_items:
                    norm_type = self.panel_items[panel_id].set_panel_type(raw_type)
                    self.panel_types[panel_id] = norm_type
                    type_counts[norm_type] = type_counts.get(norm_type, 0) + 1
                    applied_count += 1
                else:
                    unmatched_count += 1

            self.scene.update()
            self.add_log(
                f"CSV適用完了 ({os.path.basename(csv_path)}): 反映={applied_count}件 / 未一致ID={unmatched_count}件 "
                f"[normal:{type_counts['normal']}, cluster:{type_counts['cluster']}, "
                f"hotspot:{type_counts['hotspot']}, crack:{type_counts['crack']}]"
            )
        except Exception as e:
            self.add_log(f"CSV読み込みエラー: {e}")

    def _set_buttons_enabled(self, enabled: bool):
        self.btn_file.setEnabled(enabled)
        self.btn_run.setEnabled(enabled)
        self.btn_play_file.setEnabled(enabled)
        self.btn_settings.setEnabled(enabled)

    def run_process(self):
        if not self.video_path:
            self.add_log("エラー: ファイルが選択されていません。")
            return

        if self.media_player.source().isValid():
            self.media_player.stop()
            self.media_player.setSource(QUrl())
            self.stacked_widget.setCurrentWidget(self.video_placeholder)
            self.is_playing = False

        self._set_buttons_enabled(False)
        QApplication.processEvents()

        self.worker = BackProcessWorker(
            input_path=self.video_path,
            output_path=OUTPUT_MP4_PATH,
            timestamp_csv_path=self.timestamp_path,
            simulation_csv_path=SIMULATION_CSV_PATH,
            config=self.app_config,
            only_location=False,
        )
        self.worker.info_signal.connect(self.add_log)
        self.worker.progress_signal.connect(self.update_log)
        self.worker.finished_signal.connect(self.on_video_process_finished)
        self.worker.error_signal.connect(self.on_process_error)
        self.worker.start()

    def add_log(self, text):
        self.log_area.append(text)
        QApplication.processEvents()

    def update_log(self, text):
        cursor = self.log_area.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.movePosition(QTextCursor.StartOfLine, QTextCursor.KeepAnchor)
        cursor.removeSelectedText()
        cursor.insertText(text)
        QApplication.processEvents()

    def on_video_process_finished(self, output_file_path, elapsed_time):
        self.add_log("処理が完了しました。")

        minutes, _ = divmod(elapsed_time, 60)
        if minutes < 1:
            self.add_log(f"処理時間: {elapsed_time:.1f}秒")
        else:
            self.add_log(f"処理時間: {minutes:.0f}分{elapsed_time % 60:.0f}秒")

        self.stacked_widget.setCurrentWidget(self.video_widget)
        self.media_player.setSource(QUrl.fromLocalFile(output_file_path))
        self.change_playback_speed(self.combo_speed.currentText())
        self.media_player.play()
        self.is_playing = True

        self.load_simulation_data()
        self._set_buttons_enabled(True)

    def on_process_error(self, e):
        self.add_log(f"エラーが発生しました: {e}")
        self._set_buttons_enabled(True)

    def control_video(self):
        if self.is_playing:
            self.media_player.pause()
            self.is_playing = False
        else:
            self.media_player.play()
            self.is_playing = True

    def load_and_play_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "動画を開く", "", "動画ファイル (*.mp4 *.avi *.mov);;すべてのファイル (*)"
        )
        if not file_path:
            return

        self.video_path = file_path
        self.path_input.setText(self.video_path)

        if self.media_player.source().isValid():
            self.media_player.stop()
            self.media_player.setSource(QUrl())
            self.stacked_widget.setCurrentWidget(self.video_placeholder)
            self.is_playing = False

        if hasattr(self, "drone_marker"):
            self.drone_marker.setVisible(False)

        self._set_buttons_enabled(False)
        QApplication.processEvents()

        self.worker = BackProcessWorker(
            input_path=self.video_path,
            output_path=OUTPUT_MP4_PATH,
            timestamp_csv_path=self.timestamp_path,
            simulation_csv_path=SIMULATION_CSV_PATH,
            config=self.app_config,
            only_location=True,
        )
        self.worker.info_signal.connect(self.add_log)
        self.worker.finished_signal.connect(self.on_location_process_finished)
        self.worker.error_signal.connect(self.on_process_error)
        self.worker.start()

    def on_location_process_finished(self, video_file_path, _elapsed_time):
        self.load_simulation_data()
        self.update_drone_position(0)

        self.stacked_widget.setCurrentWidget(self.video_widget)
        self.media_player.setSource(QUrl.fromLocalFile(video_file_path))
        self.change_playback_speed(self.combo_speed.currentText())
        self.media_player.play()
        self.is_playing = True

        self._set_buttons_enabled(True)

    def change_playback_speed(self, text):
        speed = float(text.replace("x", ""))
        self.media_player.setPlaybackRate(speed)

    def load_simulation_data(self):
        """
        ドローンの軌道をdrone_loc.csvから読み込む
        """
        self.simulation_data = []
        self.sim_times = []
        self.last_jumped_panel_id = None
        self.jump_candidate_times = []

        try:
            with open(SIMULATION_CSV_PATH, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        t = float(row["video_time_s"])
                        x = float(row["estimated_center_x"])
                        y = float(row["estimated_center_y"])
                        if not math.isnan(x) and not math.isnan(y):
                            self.simulation_data.append({"t": t, "x": x, "y": y})
                            self.sim_times.append(t)
                    except ValueError:
                        pass
            self.add_log(f"シミュレーションデータを読み込みました: {len(self.simulation_data)}フレーム分")
        except FileNotFoundError:
            self.add_log("シミュレーションデータが見つかりません。")

    def update_drone_position(self, position_ms):
        if not hasattr(self, "simulation_data") or not self.simulation_data:
            return

        current_time_s = position_ms / 1000.0
        idx = bisect.bisect_left(self.sim_times, current_time_s)

        if idx == 0:
            closest_idx = 0
        elif idx == len(self.sim_times):
            closest_idx = len(self.sim_times) - 1
        else:
            before_time = self.sim_times[idx - 1]
            after_time = self.sim_times[idx]
            closest_idx = idx - 1 if (current_time_s - before_time < after_time - current_time_s) else idx

        target_pos = self.simulation_data[closest_idx]
        self.drone_marker.setVisible(True)
        self.drone_marker.setPos(target_pos["x"], target_pos["y"])
        self.scene.update()

    def _find_best_pass_candidates(self, panel_x: float, panel_y: float) -> list[dict]:
        """
        ドローン映像範囲（矩形）内にパネル中心が含まれるフレームを通過パス単位で抽出し、
        各パスで最も画面中央に近くなる時刻を候補リストとして返す。
        """
        half_w = self.drone_width / 2.0
        half_h = self.drone_height / 2.0

        in_view_points = []
        for pt in self.simulation_data:
            dx = abs(pt["x"] - panel_x)
            dy = abs(pt["y"] - panel_y)
            if dx <= half_w and dy <= half_h:
                dist = math.hypot(dx, dy)
                in_view_points.append({"t": pt["t"], "x": pt["x"], "y": pt["y"], "dist": dist, "in_view": True})

        if in_view_points:
            # 連続する通過区間（時間間隔 2.0秒以上空いたら別パス）ごとに最良点を代表抽出
            passes: list[list[dict]] = [[in_view_points[0]]]
            for pt in in_view_points[1:]:
                if pt["t"] - passes[-1][-1]["t"] > 2.0:
                    passes.append([pt])
                else:
                    passes[-1].append(pt)

            best_per_pass = [min(group, key=lambda p: p["dist"]) for group in passes]
            best_per_pass.sort(key=lambda p: p["dist"])
            return best_per_pass

        # 画角内フレームがない場合は全軌道中の最寄り点をフォールバックとして返す
        nearest = min(
            self.simulation_data,
            key=lambda pt: math.hypot(pt["x"] - panel_x, pt["y"] - panel_y),
        )
        dist = math.hypot(nearest["x"] - panel_x, nearest["y"] - panel_y)
        return [{"t": nearest["t"], "x": nearest["x"], "y": nearest["y"], "dist": dist, "in_view": False}]

    def handle_panel_right_clicked_event(self, panel_id: str, panel_x: float, panel_y: float):
        """
        配置図上のパネルが右クリックされたとき、該当パネルが映る最適時刻へ動画と映像範囲を移動させる
        """
        if not hasattr(self, "simulation_data") or not self.simulation_data:
            self.add_log("位置データ未読込のためジャンプできません。先に動画を読み込むか解析を実行してください。")
            return

        # 同じパネルを連続で右クリックした場合は次の通過候補（例：復路など）へ巡回
        if self.last_jumped_panel_id == panel_id and self.jump_candidate_times:
            self.jump_candidate_index = (self.jump_candidate_index + 1) % len(self.jump_candidate_times)
        else:
            self.last_jumped_panel_id = panel_id
            self.jump_candidate_times = self._find_best_pass_candidates(panel_x, panel_y)
            self.jump_candidate_index = 0

        target = self.jump_candidate_times[self.jump_candidate_index]
        target_ms = int(round(target["t"] * 1000))

        # 動画プレイヤーとドローン映像範囲を移動
        if self.media_player.source().isValid():
            self.media_player.setPosition(target_ms)
        self.update_drone_position(target_ms)

        # 選択中パネルのハイライト表示
        item = self.panel_items.get(panel_id)
        if item and hasattr(self, "selected_panel_marker"):
            pad = 4.0
            self.selected_panel_marker.setRect(
                panel_x - (item.panel_width / 2) - pad,
                panel_y - (item.panel_height / 2) - pad,
                item.panel_width + pad * 2,
                item.panel_height + pad * 2,
            )
            self.selected_panel_marker.setVisible(True)

        status_txt = "画角内" if target["in_view"] else "画角外(最寄り地点)"
        cand_info = f"候補 {self.jump_candidate_index + 1}/{len(self.jump_candidate_times)}"
        self.add_log(
            f"[ジャンプ] パネルID: {panel_id} ({status_txt}, {cand_info}) -> "
            f"動画時間: {target['t']:.2f}秒 (中心距離: {target['dist']:.1f})"
        )

    def load_panels_from_csv(self, filepath, id):
        try:
            with open(filepath, newline="", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                offset_x = 600
                offset_y = -800

                for row in reader:
                    panel_id = row.get("Final_ID", "unknown")
                    x = float(row["x_coord"])
                    y = float(row["y_coord"])

                    panel_type = normalize_panel_type(row.get("Type", "normal"))
                    self.panel_types[panel_id] = panel_type

                    if id == 0:
                        panel = SolarPanelItem(panel_id, x, y, PANEL_WIDTH_ID2, PANEL_HEIGHT_ID2)
                    elif id == 1:
                        panel = SolarPanelItem(panel_id, x, y, PANEL_WIDTH_ID1, PANEL_HEIGHT_ID1)
                    elif id == 2:
                        x_r = -y + offset_x
                        y_r = x + offset_y
                        panel = SolarPanelItem(panel_id, x_r, y_r, PANEL_WIDTH_ID2, PANEL_HEIGHT_ID2)
                    else:
                        continue

                    panel.set_panel_type(panel_type)
                    panel.signals.clicked.connect(self.handle_panel_clicked_event)
                    panel.signals.right_clicked.connect(self.handle_panel_right_clicked_event)
                    self.scene.addItem(panel)
                    self.panel_items[panel_id] = panel

        except FileNotFoundError:
            print(f"エラー: {filepath} が見つかりませんでした。")
        except KeyError as e:
            print(f"CSVの列名エラー: {e} という列が見つかりません。")

    def handle_panel_clicked_event(self, panel_id, type):
        self.panel_types[panel_id] = type

    def change_params_map(self):
        if self.combo_panel.currentText() == "電気所1,2":
            self.timestamp_path = TIMESTAMP_CSV_PATH_ID2
            self.drone_width = DRONE_WIDTH_ID2
            self.drone_height = DRONE_HEIGHT_ID2
        elif self.combo_panel.currentText() == "電気所3,4":
            self.timestamp_path = TIMESTAMP_CSV_PATH_ID1
            self.drone_width = DRONE_WIDTH_ID1
            self.drone_height = DRONE_HEIGHT_ID1

        self.set_map(self.combo_panel.currentText())

    def rotate_map(self):
        if hasattr(self, "view"):
            self.view.rotate_view(90)

    def set_map(self, selected_text):
        self.scene.clear()
        self.panel_items.clear()
        self.panel_types.clear()
        self.last_jumped_panel_id = None
        self.jump_candidate_times = []

        self.view.resetTransform()
        if hasattr(self.view, "current_rotation"):
            self.view.current_rotation = 0

        if selected_text == "電気所1,2":
            self.load_panels_from_csv(PANEL_ID2_1_PATH, 0)
            self.load_panels_from_csv(PANEL_ID2_2_PATH, 2)
        elif selected_text == "電気所3,4":
            self.load_panels_from_csv(PANEL_ID1_PATH, 1)

        self.setup_drone_marker()
        self.view.fitInView(self.scene.itemsBoundingRect(), Qt.KeepAspectRatio)
        self.view.scale(1, -1)


def main():
    dirname = os.path.dirname(PySide6.__file__)
    plugin_path = os.path.join(dirname, "plugins", "platforms")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()