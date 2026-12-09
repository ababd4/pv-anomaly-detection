import copy
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config_manager import DEFAULT_APP_CONFIG


class SettingsDialog(QDialog):
    """
    動画作成・異常判定・描画の詳細設定ダイアログ
    """

    CLASS_DISPLAY_ITEMS = [
        ("normal", "正常 (normal)"),
        ("cluster_disconnection", "クラスタ断線 (cluster_disconnection)"),
        ("hotspot", "ホットスポット (hotspot)"),
        ("crack", "クラック (crack)"),
    ]

    def __init__(self, current_config: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("動画作成・異常判定 詳細設定")
        self.resize(700, 620)
        self.config = copy.deepcopy(current_config)
        self.color_values: dict[str, list[int]] = copy.deepcopy(self.config["colors"])
        self.color_buttons: dict[str, QPushButton] = {}
        self.class_visible_checks: dict[str, QCheckBox] = {}

        self._build_ui()
        self._load_values_to_ui(self.config)

    def _build_ui(self):
        root_layout = QVBoxLayout(self)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._create_model_tab(), "1. モデル・推論設定")
        self.tabs.addTab(self._create_voting_tab(), "2. 検出・投票・確定条件")
        self.tabs.addTab(self._create_drawing_tab(), "3. 動画描画・色設定")
        root_layout.addWidget(self.tabs)

        # 下部ボタン（デフォルトに戻す / OK / キャンセル）
        bottom_layout = QHBoxLayout()
        btn_reset = QPushButton("デフォルトに戻す")
        btn_reset.clicked.connect(self._reset_to_default)
        bottom_layout.addWidget(btn_reset)
        bottom_layout.addStretch()

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        bottom_layout.addWidget(button_box)

        root_layout.addLayout(bottom_layout)

    def _create_model_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # モデルグループ
        grp_model = QGroupBox("使用モデル・トラッカー設定")
        form_model = QFormLayout(grp_model)

        self.combo_preset = QComboBox()
        self.combo_preset.addItem("縦撮影モデル (vertical)", "vertical")
        self.combo_preset.addItem("横撮影モデル (horizontal)", "horizontal")
        self.combo_preset.addItem("カスタム指定 (custom)", "custom")
        self.combo_preset.currentIndexChanged.connect(self._on_preset_changed)
        form_model.addRow("モデルプリセット:", self.combo_preset)

        self.edit_det_model = QLineEdit()
        btn_det_browse = QPushButton("参照...")
        btn_det_browse.clicked.connect(lambda: self._browse_file(self.edit_det_model, "物体検出モデルを選択"))
        row_det = QHBoxLayout()
        row_det.addWidget(self.edit_det_model)
        row_det.addWidget(btn_det_browse)
        form_model.addRow("物体検出モデル (.pt/.engine):", row_det)

        self.edit_cls_model = QLineEdit()
        btn_cls_browse = QPushButton("参照...")
        btn_cls_browse.clicked.connect(lambda: self._browse_file(self.edit_cls_model, "異常分類モデルを選択"))
        row_cls = QHBoxLayout()
        row_cls.addWidget(self.edit_cls_model)
        row_cls.addWidget(btn_cls_browse)
        form_model.addRow("異常分類モデル (.pt/.engine/.onnx):", row_cls)

        self.combo_cls_type = QComboBox()
        self.combo_cls_type.addItem("自動判別 (auto)", "auto")
        self.combo_cls_type.addItem("画像のみ / YOLO分類モデル (image_only)", "image_only")
        self.combo_cls_type.addItem("画像＋特徴量融合モデル (two_stage)", "two_stage")
        form_model.addRow("分類モデル形式:", self.combo_cls_type)

        self.combo_tracker = QComboBox()
        self.combo_tracker.setEditable(True)
        self.combo_tracker.addItems(["bytetrack.yaml", "botsort.yaml"])
        form_model.addRow("トラッカー設定:", self.combo_tracker)

        self.combo_device = QComboBox()
        self.combo_device.addItem("自動 (GPU優先)", "auto")
        self.combo_device.addItem("GPU 0 (cuda:0)", "0")
        self.combo_device.addItem("CPU", "cpu")
        form_model.addRow("使用デバイス:", self.combo_device)

        layout.addWidget(grp_model)

        # 推論パフォーマンス設定
        grp_perf = QGroupBox("推論・出力パラメータ")
        form_perf = QFormLayout(grp_perf)

        self.spin_classify_every = QSpinBox()
        self.spin_classify_every.setRange(1, 60)
        form_perf.addRow("分類推論の間隔 (フレーム毎):", self.spin_classify_every)

        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(1, 512)
        form_perf.addRow("分類バッチサイズ:", self.spin_batch)

        self.spin_min_crop = QSpinBox()
        self.spin_min_crop.setRange(1, 200)
        form_perf.addRow("最小パネルクロップサイズ (px):", self.spin_min_crop)

        self.spin_stale_frames = QSpinBox()
        self.spin_stale_frames.setRange(0, 5000)
        form_perf.addRow("見失いトラック保持フレーム数:", self.spin_stale_frames)

        self.combo_neighbor_mode = QComboBox()
        self.combo_neighbor_mode.addItem("行単位で隣接探索 (row)", "row")
        self.combo_neighbor_mode.addItem("全体で隣接探索 (global)", "global")
        form_perf.addRow("隣接パネル探索モード:", self.combo_neighbor_mode)

        self.spin_row_tol = QDoubleSpinBox()
        self.spin_row_tol.setRange(0.05, 2.0)
        self.spin_row_tol.setSingleStep(0.05)
        self.spin_row_tol.setDecimals(2)
        form_perf.addRow("行判定の許容倍率 (row_tolerance):", self.spin_row_tol)

        self.edit_codec = QLineEdit()
        self.edit_codec.setMaxLength(8)
        form_perf.addRow("出力動画コーデック (例: mp4v):", self.edit_codec)

        layout.addWidget(grp_perf)
        layout.addStretch()
        return tab

    def _create_voting_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # 物体検出閾値
        grp_det = QGroupBox("物体検出（パネル検出）閾値")
        form_det = QFormLayout(grp_det)

        self.spin_det_conf = QDoubleSpinBox()
        self.spin_det_conf.setRange(0.01, 1.0)
        self.spin_det_conf.setSingleStep(0.05)
        self.spin_det_conf.setDecimals(2)
        form_det.addRow("検出信頼度閾値 (det_conf):", self.spin_det_conf)

        self.spin_det_iou = QDoubleSpinBox()
        self.spin_det_iou.setRange(0.05, 1.0)
        self.spin_det_iou.setSingleStep(0.05)
        self.spin_det_iou.setDecimals(2)
        form_det.addRow("NMS IoU閾値 (det_iou):", self.spin_det_iou)

        layout.addWidget(grp_det)

        # 分類投票・異常確定設定
        grp_vote = QGroupBox("異常分類の投票・確定ロジック")
        form_vote = QFormLayout(grp_vote)

        self.spin_min_vote_conf = QDoubleSpinBox()
        self.spin_min_vote_conf.setRange(0.0, 1.0)
        self.spin_min_vote_conf.setSingleStep(0.05)
        self.spin_min_vote_conf.setDecimals(2)
        form_vote.addRow("投票採用の信頼度閾値 (softmax):", self.spin_min_vote_conf)

        self.combo_compare_op = QComboBox()
        self.combo_compare_op.addItem("より大きい ( > ) [gt]", "gt")
        self.combo_compare_op.addItem("以上 ( >= ) [ge]", "ge")
        form_vote.addRow("閾値の比較方法:", self.combo_compare_op)

        self.chk_strict_threshold = QCheckBox("閾値を満たすクラスがないフレームは投票をスキップする (strict_threshold)")
        form_vote.addRow("", self.chk_strict_threshold)

        self.spin_confirm_th = QSpinBox()
        self.spin_confirm_th.setRange(1, 200)
        form_vote.addRow("異常確定に必要な投票フレーム数:", self.spin_confirm_th)

        self.edit_anomaly_labels = QLineEdit()
        self.edit_anomaly_labels.setPlaceholderText("カンマ区切り (例: cluster_disconnection, hotspot, crack)")
        form_vote.addRow("異常判定対象ラベル:", self.edit_anomaly_labels)

        layout.addWidget(grp_vote)

        note = QLabel(
            "※ 異常確定閾値に達したパネルのみ、動画冒頭（最初の検出フレーム）から遡及して描画されます。\n"
            "※ 正常または未確定のパネルは、各フレーム時点での判定結果が表示されます。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #555; padding: 6px;")
        layout.addWidget(note)
        layout.addStretch()
        return tab

    def _create_drawing_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)

        # 1. 表示するクラスの選択グループ
        grp_classes = QGroupBox("動画に表示するクラス（チェックを外すと非表示）")
        cls_layout = QVBoxLayout(grp_classes)

        grid_cls = QGridLayout()
        for idx, (key, text) in enumerate(self.CLASS_DISPLAY_ITEMS):
            chk = QCheckBox(text)
            self.class_visible_checks[key] = chk
            grid_cls.addWidget(chk, idx // 2, idx % 2)
        cls_layout.addLayout(grid_cls)

        btn_row_cls = QHBoxLayout()
        btn_all_on = QPushButton("すべて表示")
        btn_all_on.clicked.connect(lambda: self._set_all_classes_visible(True))
        btn_anomaly_only = QPushButton("異常クラスのみ表示")
        btn_anomaly_only.clicked.connect(self._set_anomaly_classes_only)
        btn_row_cls.addWidget(btn_all_on)
        btn_row_cls.addWidget(btn_anomaly_only)
        btn_row_cls.addStretch()
        cls_layout.addLayout(btn_row_cls)

        layout.addWidget(grp_classes)

        # 2. ID・ラベル・枠線の表示オプション
        grp_disp = QGroupBox("ID・ラベル・枠線表示オプション")
        form_disp = QFormLayout(grp_disp)

        self.chk_retroactive_anomaly = QCheckBox("異常確定したパネルを動画の最初から遡及表示する")
        form_disp.addRow("", self.chk_retroactive_anomaly)

        self.chk_show_collecting = QCheckBox("判定未確定（収集中）のパネルも描画する")
        form_disp.addRow("", self.chk_show_collecting)

        self.chk_show_box = QCheckBox("パネルの枠線（バウンディングボックス）を描画する")
        form_disp.addRow("", self.chk_show_box)

        self.chk_show_id = QCheckBox("トラッキングIDを表示する (ID:xx)")
        form_disp.addRow("", self.chk_show_id)

        self.chk_show_label = QCheckBox("判定ラベル名を表示する")
        form_disp.addRow("", self.chk_show_label)

        self.chk_show_ratio = QCheckBox("投票率・投票数を表示する")
        form_disp.addRow("", self.chk_show_ratio)

        self.chk_show_current_pred = QCheckBox("各フレーム単体のリアルタイム予測を表示する (now:...)")
        form_disp.addRow("", self.chk_show_current_pred)

        self.chk_show_confirmed_prefix = QCheckBox("確定異常ラベルに 'confirmed_' 接頭辞を付ける")
        form_disp.addRow("", self.chk_show_confirmed_prefix)

        self.chk_show_text_bg = QCheckBox("テキストの背景を黒塗りする")
        form_disp.addRow("", self.chk_show_text_bg)

        self.spin_line_width = QSpinBox()
        self.spin_line_width.setRange(1, 10)
        form_disp.addRow("枠線の太さ (px):", self.spin_line_width)

        self.spin_font_scale = QDoubleSpinBox()
        self.spin_font_scale.setRange(0.1, 3.0)
        self.spin_font_scale.setSingleStep(0.05)
        self.spin_font_scale.setDecimals(2)
        form_disp.addRow("文字サイズ倍率 (font_scale):", self.spin_font_scale)

        self.spin_font_thickness = QSpinBox()
        self.spin_font_thickness.setRange(1, 5)
        form_disp.addRow("文字の太さ:", self.spin_font_thickness)

        layout.addWidget(grp_disp)

        # 3. 色設定グループ
        grp_color = QGroupBox("クラス別枠線カラー設定（クリックで色選択）")
        form_color = QFormLayout(grp_color)

        for key, label_text in self.CLASS_DISPLAY_ITEMS:
            btn = QPushButton()
            btn.setFixedWidth(140)
            btn.clicked.connect(lambda _=False, k=key: self._pick_color(k))
            self.color_buttons[key] = btn
            form_color.addRow(f"{label_text}:", btn)

        layout.addWidget(grp_color)
        layout.addStretch()

        scroll.setWidget(container)
        return scroll

    def _set_all_classes_visible(self, visible: bool):
        for chk in self.class_visible_checks.values():
            chk.setChecked(visible)

    def _set_anomaly_classes_only(self):
        anomaly_set = {x.strip() for x in self.edit_anomaly_labels.text().split(",") if x.strip()}
        for key, chk in self.class_visible_checks.items():
            chk.setChecked(key in anomaly_set)

    def _browse_file(self, target_edit: QLineEdit, title: str):
        path, _ = QFileDialog.getOpenFileName(
            self, title, target_edit.text(), "モデルファイル (*.pt *.engine *.onnx);;すべてのファイル (*)"
        )
        if path:
            target_edit.setText(path)
            self.combo_preset.setCurrentIndex(self.combo_preset.findData("custom"))
            if target_edit is self.edit_cls_model:
                self.combo_cls_type.setCurrentIndex(self.combo_cls_type.findData("auto"))

    def _on_preset_changed(self):
        preset_key = self.combo_preset.currentData()
        if preset_key in ("vertical", "horizontal"):
            preset_data = self.config.get("presets", {}).get(preset_key, {})
            if preset_data.get("det_model"):
                self.edit_det_model.setText(preset_data["det_model"])
            if preset_data.get("cls_model"):
                self.edit_cls_model.setText(preset_data["cls_model"])
            self.combo_cls_type.setCurrentIndex(self.combo_cls_type.findData("auto"))

    def _pick_color(self, key: str):
        bgr = self.color_values.get(key, [0, 255, 0])
        initial = QColor(bgr[2], bgr[1], bgr[0])
        chosen = QColorDialog.getColor(initial, self, f"{key} の表示色を選択")
        if chosen.isValid():
            self.color_values[key] = [chosen.blue(), chosen.green(), chosen.red()]
            self._update_color_button_style(key)

    def _update_color_button_style(self, key: str):
        bgr = self.color_values.get(key, [0, 255, 0])
        r, g, b = bgr[2], bgr[1], bgr[0]
        brightness = (r * 299 + g * 587 + b * 114) / 1000
        text_color = "#000000" if brightness > 128 else "#FFFFFF"
        btn = self.color_buttons[key]
        btn.setText(f"RGB({r}, {g}, {b})")
        btn.setStyleSheet(f"background-color: rgb({r}, {g}, {b}); color: {text_color}; font-weight: bold;")

    def _load_values_to_ui(self, cfg: dict):
        preset_idx = self.combo_preset.findData(cfg.get("model_preset", "vertical"))
        self.combo_preset.setCurrentIndex(max(0, preset_idx))

        paths = cfg["paths"]
        self.edit_det_model.setText(paths.get("det_model", ""))
        self.edit_cls_model.setText(paths.get("cls_model", ""))
        cls_type_idx = self.combo_cls_type.findData(paths.get("cls_model_type", "auto"))
        self.combo_cls_type.setCurrentIndex(max(0, cls_type_idx))
        self.combo_tracker.setCurrentText(paths.get("tracker", "bytetrack.yaml"))

        inf = cfg["inference"]
        dev_idx = self.combo_device.findData(inf.get("device", "auto"))
        self.combo_device.setCurrentIndex(max(0, dev_idx))
        self.spin_classify_every.setValue(int(inf.get("classify_every", 3)))
        self.spin_batch.setValue(int(inf.get("batch", 64)))
        self.spin_min_crop.setValue(int(inf.get("min_crop_size", 10)))
        self.spin_stale_frames.setValue(int(inf.get("stale_after_frames", 300)))
        nb_idx = self.combo_neighbor_mode.findData(inf.get("neighbor_mode", "row"))
        self.combo_neighbor_mode.setCurrentIndex(max(0, nb_idx))
        self.spin_row_tol.setValue(float(inf.get("row_tolerance", 0.3)))
        self.edit_codec.setText(str(inf.get("codec", "mp4v")))

        self.spin_det_conf.setValue(float(inf.get("det_conf", 0.25)))
        self.spin_det_iou.setValue(float(inf.get("det_iou", 0.45)))

        vote = cfg["voting"]
        self.spin_min_vote_conf.setValue(float(vote.get("min_vote_confidence", 0.7)))
        op_idx = self.combo_compare_op.findData(vote.get("compare_op", "gt"))
        self.combo_compare_op.setCurrentIndex(max(0, op_idx))
        self.chk_strict_threshold.setChecked(bool(vote.get("strict_threshold", True)))
        self.spin_confirm_th.setValue(int(vote.get("confirm_threshold", 10)))
        self.edit_anomaly_labels.setText(", ".join(vote.get("anomaly_labels", ["cluster_disconnection", "hotspot", "crack"])))

        drw = cfg["drawing"]
        vis_cls = drw.get("visible_classes", {})
        for key, chk in self.class_visible_checks.items():
            chk.setChecked(bool(vis_cls.get(key, True)))

        self.chk_retroactive_anomaly.setChecked(bool(drw.get("retroactive_anomaly", True)))
        self.chk_show_collecting.setChecked(bool(drw.get("show_collecting_panel", False)))
        self.chk_show_box.setChecked(bool(drw.get("show_box", True)))
        self.chk_show_id.setChecked(bool(drw.get("show_id", True)))
        self.chk_show_label.setChecked(bool(drw.get("show_majority_label", True)))
        self.chk_show_ratio.setChecked(bool(drw.get("show_vote_ratio", False)))
        self.chk_show_current_pred.setChecked(bool(drw.get("show_current_prediction", False)))
        self.chk_show_confirmed_prefix.setChecked(bool(drw.get("show_confirmed_prefix", False)))
        self.chk_show_text_bg.setChecked(bool(drw.get("show_text_background", True)))
        self.spin_line_width.setValue(int(drw.get("line_width", 2)))
        self.spin_font_scale.setValue(float(drw.get("font_scale", 0.35)))
        self.spin_font_thickness.setValue(int(drw.get("font_thickness", 1)))

        self.color_values = copy.deepcopy(cfg["colors"])
        for key in self.color_buttons:
            self._update_color_button_style(key)

    def _reset_to_default(self):
        reply = QMessageBox.question(self, "確認", "すべての設定を初期値に戻しますか？")
        if reply == QMessageBox.Yes:
            self._load_values_to_ui(DEFAULT_APP_CONFIG)

    def _on_accept(self):
        anomaly_list = [x.strip() for x in self.edit_anomaly_labels.text().split(",") if x.strip()]
        if not anomaly_list:
            QMessageBox.warning(self, "入力エラー", "異常判定対象ラベルを1つ以上指定してください。")
            return

        preset_key = self.combo_preset.currentData()
        self.config["model_preset"] = preset_key
        if preset_key in ("vertical", "horizontal"):
            self.config["presets"][preset_key]["det_model"] = self.edit_det_model.text().strip()
            self.config["presets"][preset_key]["cls_model"] = self.edit_cls_model.text().strip()

        self.config["paths"] = {
            "det_model": self.edit_det_model.text().strip(),
            "cls_model": self.edit_cls_model.text().strip(),
            "cls_model_type": self.combo_cls_type.currentData(),
            "tracker": self.combo_tracker.currentText().strip() or "bytetrack.yaml",
        }
        self.config["inference"] = {
            "device": self.combo_device.currentData(),
            "det_conf": float(self.spin_det_conf.value()),
            "det_iou": float(self.spin_det_iou.value()),
            "classify_every": int(self.spin_classify_every.value()),
            "batch": int(self.spin_batch.value()),
            "neighbor_mode": self.combo_neighbor_mode.currentData(),
            "row_tolerance": float(self.spin_row_tol.value()),
            "min_crop_size": int(self.spin_min_crop.value()),
            "stale_after_frames": int(self.spin_stale_frames.value()),
            "codec": self.edit_codec.text().strip() or "mp4v",
        }
        self.config["voting"] = {
            "min_vote_confidence": float(self.spin_min_vote_conf.value()),
            "compare_op": self.combo_compare_op.currentData(),
            "strict_threshold": bool(self.chk_strict_threshold.isChecked()),
            "confirm_threshold": int(self.spin_confirm_th.value()),
            "anomaly_labels": anomaly_list,
        }
        self.config["drawing"] = {
            "visible_classes": {key: bool(chk.isChecked()) for key, chk in self.class_visible_checks.items()},
            "retroactive_anomaly": bool(self.chk_retroactive_anomaly.isChecked()),
            "show_collecting_panel": bool(self.chk_show_collecting.isChecked()),
            "show_box": bool(self.chk_show_box.isChecked()),
            "show_id": bool(self.chk_show_id.isChecked()),
            "show_majority_label": bool(self.chk_show_label.isChecked()),
            "show_vote_ratio": bool(self.chk_show_ratio.isChecked()),
            "show_current_prediction": bool(self.chk_show_current_pred.isChecked()),
            "show_confirmed_prefix": bool(self.chk_show_confirmed_prefix.isChecked()),
            "line_width": int(self.spin_line_width.value()),
            "font_scale": float(self.spin_font_scale.value()),
            "font_thickness": int(self.spin_font_thickness.value()),
            "show_text_background": bool(self.chk_show_text_bg.isChecked()),
        }
        self.config["colors"] = copy.deepcopy(self.color_values)
        self.accept()

    def get_config(self) -> dict:
        return self.config