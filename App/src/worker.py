from __future__ import annotations

from typing import Any

from PySide6.QtCore import QThread, Signal

from core.locEst import estimate_location
from core.video import export_annotated_video, run_video_analysis


class LocationProcessWorker(QThread):
    """
    動画のフレーム位置推定のみを実行してプロジェクトフォルダへ drone_loc.csv を保存するワーカー
    """
    finished_signal = Signal(str)
    error_signal = Signal(str)
    info_signal = Signal(str)

    def __init__(self, input_path: str, timestamp_csv_path: str, simulation_csv_path: str):
        super().__init__()
        self.input_path = input_path
        self.timestamp_csv_path = timestamp_csv_path
        self.simulation_csv_path = simulation_csv_path

    def run(self):
        try:
            self.info_signal.emit("ドローン位置推定を開始します...")
            estimate_location(
                input_video_path=self.input_path,
                timestamp_csv_path=self.timestamp_csv_path,
                output_csv_path=self.simulation_csv_path,
            )
            self.info_signal.emit(f"ドローン位置推定が完了しました: {self.simulation_csv_path}")
            self.finished_signal.emit(self.simulation_csv_path)
        except Exception as e:
            self.error_signal.emit(str(e))


class AnalysisProcessWorker(QThread):
    """
    解析実行ワーカー:
    位置推定 + 検出・トラッキング・異常分類を行い、動画ファイルではなく
    解析情報(analysis_results.json)をプロジェクトフォルダへ保存する。
    """
    finished_signal = Signal(dict, float)
    error_signal = Signal(str)
    progress_signal = Signal(int, int, str)
    info_signal = Signal(str)

    def __init__(
        self,
        input_path: str,
        analysis_json_path: str,
        timestamp_csv_path: str,
        simulation_csv_path: str,
        config: dict[str, Any],
    ):
        super().__init__()
        self.input_path = input_path
        self.analysis_json_path = analysis_json_path
        self.timestamp_csv_path = timestamp_csv_path
        self.simulation_csv_path = simulation_csv_path
        self.config = config

    def run(self):
        def handle_progress(frame_count: int, total_frames: int, stage_name: str):
            self.progress_signal.emit(frame_count, total_frames, stage_name)

        try:
            self.info_signal.emit("1/2: ドローン位置推定を実行中...")
            estimate_location(
                input_video_path=self.input_path,
                timestamp_csv_path=self.timestamp_csv_path,
                output_csv_path=self.simulation_csv_path,
            )
            self.info_signal.emit("ドローン位置推定が完了しました。")

            self.info_signal.emit("2/2: パネル検出・異常分類解析を実行中（解析データをプロジェクトへ保存）...")
            analysis_data, elapsed_time = run_video_analysis(
                input_video_path=self.input_path,
                analysis_json_path=self.analysis_json_path,
                config=self.config,
                progress_callback=handle_progress,
            )

            summary = analysis_data.get("summary", {})
            mode_label = "画像のみ(YOLO分類)" if summary.get("cls_model_type") == "image_only" else "画像＋特徴量(TwoStage)"
            self.info_signal.emit(f"使用分類モデル: {mode_label} / クラス: {summary.get('cls_labels', [])}")
            self.info_signal.emit(
                f"検出パネル総数: {summary.get('total_tracked_panels', 0)} / "
                f"異常確定数: {summary.get('total_confirmed_anomalies', 0)} ({summary.get('confirmed_by_class', {})})"
            )
            self.finished_signal.emit(analysis_data, elapsed_time)
        except Exception as e:
            self.error_signal.emit(str(e))


class ExportVideoWorker(QThread):
    """
    出力ボタン押下時に、保存済み解析情報から枠付きMP4動画を出力フォルダへ書き出すワーカー
    """
    finished_signal = Signal(str, float)
    error_signal = Signal(str)
    progress_signal = Signal(int, int, str)
    info_signal = Signal(str)

    def __init__(
        self,
        input_path: str,
        output_video_path: str,
        analysis_data: dict[str, Any] | None,
        config: dict[str, Any],
    ):
        super().__init__()
        self.input_path = input_path
        self.output_video_path = output_video_path
        self.analysis_data = analysis_data
        self.config = config

    def run(self):
        def handle_progress(frame_count: int, total_frames: int, stage_name: str):
            self.progress_signal.emit(frame_count, total_frames, stage_name)

        try:
            self.info_signal.emit("出力フォルダへ解析枠付きMP4動画を書き出しています...")
            out_path, elapsed_time = export_annotated_video(
                input_video_path=self.input_path,
                output_video_path=self.output_video_path,
                analysis_data=self.analysis_data,
                config=self.config,
                progress_callback=handle_progress,
            )
            self.finished_signal.emit(out_path, elapsed_time)
        except Exception as e:
            self.error_signal.emit(str(e))
