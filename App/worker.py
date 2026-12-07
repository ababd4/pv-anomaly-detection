from PySide6.QtCore import QThread, Signal

from core.video import analyze_video_with_config
from core.locEst import estimate_location


class BackProcessWorker(QThread):
    finished_signal = Signal(str, float)
    error_signal = Signal(str)
    progress_signal = Signal(str)
    info_signal = Signal(str)

    def __init__(
        self,
        input_path: str,
        output_path: str,
        timestamp_csv_path: str,
        simulation_csv_path: str,
        config: dict,
        only_location: bool = False,
    ):
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.timestamp_csv_path = timestamp_csv_path
        self.simulation_csv_path = simulation_csv_path
        self.config = config
        self.only_location = only_location

    def run(self):
        def handle_progress(frame_count: int, total_frames: int, stage_name: str):
            if total_frames > 0:
                percent = (frame_count / total_frames) * 100
                self.progress_signal.emit(f"[{stage_name}] 進行度: {percent:.1f}% ({frame_count}/{total_frames}フレーム)")

        try:
            self.info_signal.emit("位置推定を開始します...")
            estimate_location(
                input_video_path=self.input_path,
                timestamp_csv_path=self.timestamp_csv_path,
                output_csv_path=self.simulation_csv_path,
            )
            self.info_signal.emit("位置推定処理が終わりました。")
            self.info_signal.emit(f"出力: {self.simulation_csv_path}")

            if self.only_location:
                self.finished_signal.emit(self.input_path, 0.0)
                return

            self.info_signal.emit("異常検知・動画作成処理を開始します...")
            self.info_signal.emit("進行度: 準備中...")

            output_file_path, elapsed_time, summary = analyze_video_with_config(
                input_video_path=self.input_path,
                output_video_path=self.output_path,
                config=self.config,
                progress_callback=handle_progress,
            )

            mode_label = "画像のみ(YOLO分類)" if summary.get("cls_model_type") == "image_only" else "画像＋特徴量(TwoStage)"
            self.info_signal.emit(f"使用分類モデル: {mode_label} / クラス: {summary.get('cls_labels', [])}")
            self.info_signal.emit(
                f"検出パネル総数: {summary['total_tracked_panels']} / "
                f"異常確定数: {summary['total_confirmed_anomalies']} ({summary['confirmed_by_class']})"
            )
            self.finished_signal.emit(output_file_path, elapsed_time)

        except Exception as e:
            self.error_signal.emit(str(e))