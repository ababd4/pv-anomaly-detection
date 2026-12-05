#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""太陽光パネル分類結果を確認・修正するTkinterアプリ。

モード:
1. 要確認モード
   needs_review=Trueかつ、まだ人手確認していないパネルを順番に確認する。
2. 元画像一覧モード
   元画像上にパネルをラベル別の色で描画する。
   枠をクリックして対象パネルを選択し、数字キーで再分類できる。

操作:
    Tab       モード切り替え
    1         normal
    2         cluster_disconnection
    3         hotspot
    A / D     前後の元画像
    ← / →     前後の要確認パネル
    B         パネル枠の表示・非表示
    U         元に戻す
    Ctrl+S    保存
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageTk
import tkinter as tk
from tkinter import messagebox, ttk

LABELS = {"1": "normal", "2": "cluster_disconnection", "3": "hotspot"}
JP = {"normal": "正常", "cluster_disconnection": "クラスター断線", "hotspot": "ホットスポット"}
LABEL_COLORS = {
    "normal": (0, 220, 0),
    "cluster_disconnection": (255, 210, 0),
    "hotspot": (255, 40, 40),
}
VALID_LABELS = set(LABEL_COLORS)
MODE_REVIEW = "review"
MODE_OVERVIEW = "overview"
FILTER_ALL = "all"
FILTER_NAMES = {
    FILTER_ALL: "すべて",
    "normal": "正常のみ",
    "cluster_disconnection": "クラスター断線のみ",
    "hotspot": "ホットスポットのみ",
}
FILTER_DISPLAY_TO_VALUE = {display: value for value, display in FILTER_NAMES.items()}


def parse_args():
    parser = argparse.ArgumentParser(description="要確認パネルの順次分類と元画像上からのクリック修正")
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None, help="省略時は入力CSVを直接更新")
    parser.add_argument("--dataset-root", type=Path, default=Path("."), help="CSV内の相対画像パスの基準")
    parser.add_argument("--panel-col", default="panel_image")
    parser.add_argument("--source-col", default="source_image")
    parser.add_argument("--review-all", action="store_true", help="needs_reviewに関係なく未確認行を表示")
    parser.add_argument("--autosave-every", type=int, default=20)
    parser.add_argument("--start-mode", choices=[MODE_REVIEW, MODE_OVERVIEW], default=MODE_OVERVIEW)
    parser.add_argument("--show-confidence", action="store_true", help="元画像上に信頼度を表示")
    parser.add_argument("--show-label-text", action="store_true", help="元画像上にラベル名を表示")
    parser.add_argument("--hide-boxes", action="store_true", help="起動時にパネル枠を非表示")
    parser.add_argument(
        "--hide-selected-box-when-boxes-off",
        action="store_true",
        help="枠OFF時に選択中の白枠も非表示にする",
    )
    return parser.parse_args()


def as_bool(series: pd.Series):
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y"})


def resolve_path(value, root: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def atomic_save(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    df.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def safe_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def safe_text(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def load_font(size: int):
    for path in [
        Path("C:/Windows/Fonts/meiryo.ttc"),
        Path("C:/Windows/Fonts/YuGothM.ttc"),
        Path("C:/Windows/Fonts/msgothic.ttc"),
    ]:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


class Annotator:
    def __init__(self, root: tk.Tk, args):
        self.root = root
        self.args = args
        self.input = args.csv
        self.output = args.output or args.csv
        if not self.input.is_file():
            raise FileNotFoundError(f"CSVが見つかりません: {self.input}")

        load_path = self.output if self.output.exists() else self.input
        self.df = pd.read_csv(load_path, low_memory=False)
        print(f"読込CSV: {load_path}")
        print(f"保存CSV: {self.output}")

        self._validate_columns()
        self._prepare_columns()
        self.df["_source_key"] = self.df[self.args.source_col].map(safe_text)
        self.log_path = self.output.with_suffix(self.output.suffix + ".annotations.jsonl")
        self._replay_log()
        self._prepare_files()
        self._build_review_queue()
        self._build_source_list()

        self.mode = args.start_mode
        self.label_filter = FILTER_ALL
        self.filter_display_to_value = FILTER_DISPLAY_TO_VALUE.copy()
        self.show_panel_boxes = not args.hide_boxes
        self.keep_selected_box_when_hidden = not args.hide_selected_box_when_boxes_off

        self.review_pos = 0
        self.source_pos = 0
        self.selected_index = None
        self.unsaved = 0
        self.history = []
        self.source_original = None
        self.source_photo = None
        self.panel_photo = None
        self.source_scale = 1.0
        self.source_offset_x = 0.0
        self.source_offset_y = 0.0
        self.source_display_width = 0
        self.source_display_height = 0

        self.root.title("太陽光パネル 分類確認・修正")
        self.root.geometry("1600x900")
        self.root.minsize(1100, 700)
        self._build_ui()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self.refresh)

    def _validate_columns(self):
        required = {self.args.panel_col, self.args.source_col, "x1", "y1", "x2", "y2"}
        missing = required - set(self.df.columns)
        if missing:
            raise KeyError(f"CSVに必要な列がありません: {sorted(missing)}\nCSV列一覧: {self.df.columns.tolist()}")

    def _prepare_columns(self):
        for column in ["manual_label", "final_label", "label_source", "reviewed_at"]:
            values = (
                self.df[column].where(self.df[column].notna(), "").astype(str).tolist()
                if column in self.df.columns else [""] * len(self.df)
            )
            if column in self.df.columns:
                self.df.drop(columns=[column], inplace=True)
            self.df[column] = pd.Series(values, index=self.df.index, dtype=object)
        if "needs_review" not in self.df.columns:
            self.df["needs_review"] = True
        if "predicted_label" not in self.df.columns:
            self.df["predicted_label"] = ""
        if "predicted_confidence" not in self.df.columns:
            self.df["predicted_confidence"] = pd.NA

    def _prepare_files(self):
        if self.output != self.input and not self.output.exists():
            self.output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.input, self.output)
        backup = self.output.with_suffix(self.output.suffix + ".bak")
        if self.output.exists() and not backup.exists():
            shutil.copy2(self.output, backup)

    def _build_review_queue(self):
        reviewed = self.df["manual_label"].map(safe_text).isin(VALID_LABELS)
        eligible = ~reviewed
        if not self.args.review_all:
            eligible &= as_bool(self.df["needs_review"])
        self.review_queue = self.df.index[eligible].tolist()

    def _build_source_list(self):
        self.source_images = [v for v in self.df["_source_key"].drop_duplicates().tolist() if v]

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=8); top.pack(fill="x")
        self.mode_label = ttk.Label(top, font=("Yu Gothic UI", 13, "bold")); self.mode_label.pack(side="left")
        self.info_label = ttk.Label(top, font=("Yu Gothic UI", 11)); self.info_label.pack(side="left", padx=20)
        self.progress_label = ttk.Label(top, font=("Yu Gothic UI", 12, "bold")); self.progress_label.pack(side="right")

        toolbar = ttk.Frame(self.root, padding=(8, 0, 8, 4)); toolbar.pack(fill="x")
        ttk.Button(toolbar, text="モード切替 [Tab]", command=self.toggle_mode).pack(side="left")
        ttk.Button(toolbar, text="前の元画像 [A]", command=self.previous_source).pack(side="left", padx=(10, 2))
        ttk.Button(toolbar, text="次の元画像 [D]", command=self.next_source).pack(side="left", padx=2)
        ttk.Button(toolbar, text="1: 正常", command=lambda: self.annotate_selected("normal")).pack(side="left", padx=(20, 2))
        ttk.Button(toolbar, text="2: クラスター断線", command=lambda: self.annotate_selected("cluster_disconnection")).pack(side="left", padx=2)
        ttk.Button(toolbar, text="3: ホットスポット", command=lambda: self.annotate_selected("hotspot")).pack(side="left", padx=2)
        ttk.Button(toolbar, text="保存", command=self.save).pack(side="right")

        self.show_boxes_var = tk.BooleanVar(value=self.show_panel_boxes)
        ttk.Checkbutton(
            toolbar, text="パネル枠を表示 [B]", variable=self.show_boxes_var,
            command=self.on_show_boxes_changed,
        ).pack(side="right", padx=(10, 5))

        filter_frame = ttk.Frame(toolbar); filter_frame.pack(side="right", padx=(10, 20))
        ttk.Label(filter_frame, text="表示する枠:").pack(side="left", padx=(0, 5))
        self.filter_var = tk.StringVar(value=FILTER_NAMES[FILTER_ALL])
        self.filter_combo = ttk.Combobox(
            filter_frame, textvariable=self.filter_var, state="readonly", width=22,
            values=[FILTER_NAMES[FILTER_ALL], FILTER_NAMES["normal"],
                    FILTER_NAMES["cluster_disconnection"], FILTER_NAMES["hotspot"]],
        )
        self.filter_combo.pack(side="left")
        self.filter_combo.bind("<<ComboboxSelected>>", self.on_filter_changed)

        body = ttk.Panedwindow(self.root, orient="horizontal"); body.pack(fill="both", expand=True, padx=8, pady=4)
        left = ttk.Labelframe(body, text="選択パネル"); right = ttk.Labelframe(body, text="元画像・分類結果")
        body.add(left, weight=1); body.add(right, weight=3)
        self.panel_canvas = tk.Canvas(left, bg="#202020", highlightthickness=0); self.panel_canvas.pack(fill="both", expand=True)
        self.source_canvas = tk.Canvas(right, bg="#202020", highlightthickness=0, cursor="crosshair"); self.source_canvas.pack(fill="both", expand=True)

        bottom = ttk.Frame(self.root, padding=8); bottom.pack(fill="x")
        ttk.Label(
            bottom,
            text=("Tab: モード切替    クリック: パネル選択    1: 正常    2: クラスター断線    "
                  "3: ホットスポット    A/D: 元画像移動    ←/→: 要確認移動    "
                  "B: 枠表示切替    U: 元に戻す    Ctrl+S: 保存"),
            font=("Yu Gothic UI", 12, "bold"),
        ).pack()
        self.status_label = ttk.Label(bottom); self.status_label.pack(pady=(5, 0))
        self.panel_canvas.bind("<Configure>", lambda _e: self.refresh())
        self.source_canvas.bind("<Configure>", lambda _e: self.refresh())
        self.source_canvas.bind("<Button-1>", self.on_source_click)

    def _bind_keys(self):
        self.root.bind("<Tab>", self._on_tab)
        for key, label in LABELS.items():
            self.root.bind(key, lambda _e, value=label: self.annotate_selected(value))
        for key in ("a", "A"): self.root.bind(key, lambda _e: self.previous_source())
        for key in ("d", "D"): self.root.bind(key, lambda _e: self.next_source())
        for key in ("b", "B"): self.root.bind(key, lambda _e: self.toggle_panel_boxes())
        self.root.bind("<Right>", lambda _e: self.next_review())
        self.root.bind("<Left>", lambda _e: self.previous_review())
        for key in ("u", "U"): self.root.bind(key, lambda _e: self.undo())
        self.root.bind("<Control-s>", lambda _e: self.save())

    def _on_tab(self, _event=None):
        self.toggle_mode(); return "break"

    def on_show_boxes_changed(self):
        self.show_panel_boxes = bool(self.show_boxes_var.get())
        self.refresh()

    def toggle_panel_boxes(self):
        self.show_panel_boxes = not self.show_panel_boxes
        self.show_boxes_var.set(self.show_panel_boxes)
        self.refresh()

    def _replay_log(self):
        if not self.log_path.exists(): return
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line); index = int(record["index"])
                if index not in self.df.index: continue
                for column in ("manual_label", "final_label", "label_source", "reviewed_at"):
                    if column in record: self.df.at[index, column] = record[column]
            except Exception:
                continue

    def _write_log(self, index):
        record = {"index": int(index)}
        if "panel_id" in self.df.columns: record["panel_id"] = safe_text(self.df.at[index, "panel_id"])
        for column in ("manual_label", "final_label", "label_source", "reviewed_at"):
            record[column] = str(self.df.at[index, column])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n"); file.flush(); os.fsync(file.fileno())

    def get_display_label(self, row):
        for column, source in (("manual_label", "manual"), ("final_label", "final"), ("predicted_label", "prediction")):
            label = safe_text(row.get(column, ""))
            if label in VALID_LABELS: return label, source
        return None, None

    def label_is_visible(self, row):
        if self.mode == MODE_REVIEW or self.label_filter == FILTER_ALL: return True
        label, _ = self.get_display_label(row); return label == self.label_filter

    def on_filter_changed(self, _event=None):
        self.label_filter = self.filter_display_to_value.get(self.filter_var.get(), FILTER_ALL)
        self.mode = MODE_OVERVIEW
        if self.selected_index is not None and self.selected_index in self.df.index:
            if not self.label_is_visible(self.df.loc[self.selected_index]): self.selected_index = None
        self.refresh()

    def get_current_source_value(self):
        if not self.source_images: return None
        self.source_pos = max(0, min(self.source_pos, len(self.source_images) - 1))
        return self.source_images[self.source_pos]

    def get_current_review_index(self):
        if not self.review_queue or self.review_pos >= len(self.review_queue): return None
        return self.review_queue[self.review_pos]

    def get_source_rows(self, source_value):
        return self.df[self.df["_source_key"].eq(safe_text(source_value))]

    def source_has_visible_panel(self, source_value):
        if self.label_filter == FILTER_ALL: return True
        return any(self.label_is_visible(row) for _, row in self.get_source_rows(source_value).iterrows())

    def toggle_mode(self):
        if self.mode == MODE_REVIEW:
            self.mode = MODE_OVERVIEW; index = self.get_current_review_index()
            if index is not None:
                source = safe_text(self.df.at[index, self.args.source_col])
                if source in self.source_images: self.source_pos = self.source_images.index(source)
                self.selected_index = index
        else: self.mode = MODE_REVIEW
        self.refresh()

    def refresh(self):
        if self.mode == MODE_REVIEW: self._refresh_review_mode()
        else: self._refresh_overview_mode()

    def _refresh_review_mode(self):
        index = self.get_current_review_index(); self.mode_label.config(text="要確認モード")
        if index is None:
            self.panel_canvas.delete("all"); self.source_canvas.delete("all"); self.info_label.config(text="")
            self.progress_label.config(text=f"完了 {len(self.review_queue)}/{len(self.review_queue)}")
            self.status_label.config(text="要確認データの確認が完了しました。"); return
        self.selected_index = index; source = safe_text(self.df.at[index, self.args.source_col])
        if source in self.source_images: self.source_pos = self.source_images.index(source)
        self._display_selected_panel(index); self._display_source_image(source, index)
        row = self.df.loc[index]; conf = safe_float(row.get("predicted_confidence"))
        self.info_label.config(text=f"予測: {row.get('predicted_label','-')}    信頼度: {'-' if conf is None else f'{conf:.3f}'}    理由: {row.get('review_reason','-')}")
        self.progress_label.config(text=f"{self.review_pos + 1} / {len(self.review_queue)}")
        self.status_label.config(text=f"panel_id: {row.get('panel_id', index)}")

    def _refresh_overview_mode(self):
        self.mode_label.config(text="元画像一覧・クリック修正モード")
        source = self.get_current_source_value()
        if source is None:
            self.source_canvas.delete("all"); self.panel_canvas.delete("all"); self.info_label.config(text=""); self.status_label.config(text="source_imageがありません。"); return
        rows = self.get_source_rows(source)
        visible = [i for i, row in rows.iterrows() if self.label_is_visible(row)]
        if self.selected_index not in visible: self.selected_index = visible[0] if visible else None
        self._display_source_image(source, self.selected_index)
        if self.selected_index is not None:
            self._display_selected_panel(self.selected_index); self._update_selected_information()
        else:
            self.panel_canvas.delete("all"); self.info_label.config(text="表示対象のパネルはありません。")
        self.progress_label.config(text=f"元画像 {self.source_pos + 1} / {len(self.source_images)}")
        box_state = "表示" if self.show_panel_boxes else "非表示"
        self.status_label.config(text=f"全パネル数: {len(rows):,}    表示対象: {len(visible):,}    フィルター: {FILTER_NAMES.get(self.label_filter,self.label_filter)}    枠: {box_state}")

    def _display_source_image(self, source_value, selected_index=None):
        path = resolve_path(source_value, self.args.dataset_root)
        if not path.is_file():
            self.source_canvas.delete("all"); self.status_label.config(text=f"元画像が見つかりません: {path}"); return
        try:
            with Image.open(path) as opened: source = opened.convert("RGB")
        except Exception as error:
            self.source_canvas.delete("all"); self.status_label.config(text=f"元画像読込エラー: {error}"); return
        draw = ImageDraw.Draw(source, "RGBA"); rows = self.get_source_rows(source_value)
        line_width = max(3, round(min(source.size) / 300)); selected_width = max(line_width + 3, round(min(source.size) / 180)); font = load_font(max(11, round(min(source.size) / 90)))
        for index, row in rows.iterrows():
            if not self.label_is_visible(row): continue
            coords = [safe_float(row.get(c)) for c in ("x1", "y1", "x2", "y2")]
            if any(v is None for v in coords): continue
            x1, y1, x2, y2 = coords; left, top, right, bottom = min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2)
            label, source_kind = self.get_display_label(row); color = LABEL_COLORS.get(label, (220,220,220)); selected = index == selected_index

            # 枠OFF時は全色枠を消す。既定では選択中の白枠だけ残す。
            if selected and (self.show_panel_boxes or self.keep_selected_box_when_hidden):
                margin = selected_width + 2
                draw.rectangle((left-margin, top-margin, right+margin, bottom+margin), outline=(255,255,255,255), width=selected_width)
            if self.show_panel_boxes:
                draw.rectangle((left,top,right,bottom), outline=(*color,255), width=selected_width if selected else line_width)

            # テキストは枠表示とは独立。CLIオプション指定時だけ表示する。
            if self.args.show_label_text or self.args.show_confidence:
                parts=[]
                if self.args.show_label_text: parts.append(JP.get(label,label or "未分類"))
                confidence=safe_float(row.get("predicted_confidence"))
                if self.args.show_confidence and confidence is not None: parts.append(f"{confidence:.2f}")
                if source_kind == "prediction": parts.append("予測")
                text=" ".join(parts)
                if text:
                    bbox=draw.textbbox((left,top),text,font=font); text_y=max(0,top-(bbox[3]-bbox[1])-6); bg=draw.textbbox((left,text_y),text,font=font)
                    draw.rectangle((bg[0]-2,bg[1]-2,bg[2]+2,bg[3]+2),fill=(0,0,0,190)); draw.text((left,text_y),text,fill=(*color,255),font=font)
        self.source_original = source; self._place_source_on_canvas(source)

    def _place_source_on_canvas(self, source):
        cw=max(self.source_canvas.winfo_width(),100); ch=max(self.source_canvas.winfo_height(),100)
        scale=min((cw-12)/source.width,(ch-12)/source.height,1.0); dw=max(1,round(source.width*scale)); dh=max(1,round(source.height*scale))
        self.source_photo=ImageTk.PhotoImage(source.resize((dw,dh),Image.Resampling.LANCZOS))
        self.source_offset_x=(cw-dw)/2; self.source_offset_y=(ch-dh)/2; self.source_scale=scale; self.source_display_width=dw; self.source_display_height=dh
        self.source_canvas.delete("all"); self.source_canvas.create_image(cw/2,ch/2,image=self.source_photo,anchor="center")

    def _display_selected_panel(self, index):
        if index not in self.df.index: return
        path=resolve_path(self.df.at[index,self.args.panel_col],self.args.dataset_root)
        if not path.is_file():
            self.panel_canvas.delete("all"); self.panel_canvas.create_text(self.panel_canvas.winfo_width()/2,self.panel_canvas.winfo_height()/2,text=f"パネル画像がありません\n{path}",fill="white",justify="center"); return
        try:
            with Image.open(path) as opened: panel=opened.convert("RGB")
        except Exception as error:
            self.panel_canvas.delete("all"); self.panel_canvas.create_text(self.panel_canvas.winfo_width()/2,self.panel_canvas.winfo_height()/2,text=f"読込エラー\n{error}",fill="white"); return
        panel.thumbnail((max(self.panel_canvas.winfo_width()-12,100),max(self.panel_canvas.winfo_height()-12,100)),Image.Resampling.LANCZOS)
        self.panel_photo=ImageTk.PhotoImage(panel); self.panel_canvas.delete("all"); self.panel_canvas.create_image(self.panel_canvas.winfo_width()/2,self.panel_canvas.winfo_height()/2,image=self.panel_photo,anchor="center")

    def on_source_click(self, event):
        if self.mode != MODE_OVERVIEW or self.source_scale <= 0: return
        image_x=(event.x-self.source_offset_x)/self.source_scale; image_y=(event.y-self.source_offset_y)/self.source_scale
        if image_x<0 or image_y<0 or image_x>=self.source_display_width/self.source_scale or image_y>=self.source_display_height/self.source_scale: return
        containing=[]; nearest=[]
        for index,row in self.get_source_rows(self.get_current_source_value()).iterrows():
            if not self.label_is_visible(row): continue
            c=[safe_float(row.get(k)) for k in ("x1","y1","x2","y2")]
            if any(v is None for v in c): continue
            x1,y1,x2,y2=c; left,top,right,bottom=min(x1,x2),min(y1,y2),max(x1,x2),max(y1,y2); distance=math.hypot(image_x-(left+right)/2,image_y-(top+bottom)/2)
            nearest.append((distance,index))
            if left<=image_x<=right and top<=image_y<=bottom: containing.append(((right-left)*(bottom-top),distance,index))
        selected=None
        if containing: containing.sort(); selected=containing[0][2]
        elif nearest:
            nearest.sort()
            if nearest[0][0] <= max(20/self.source_scale,15): selected=nearest[0][1]
        if selected is None: self.status_label.config(text="クリック位置に表示対象のパネルがありません。"); return
        self.selected_index=selected; self.refresh()

    def _update_selected_information(self):
        if self.selected_index not in self.df.index: return
        row=self.df.loc[self.selected_index]; label,kind=self.get_display_label(row); conf=safe_float(row.get("predicted_confidence")); names={"manual":"人手修正","final":"確定","prediction":"モデル予測"}
        self.info_label.config(text=f"選択: {JP.get(label,label or '未分類')}    由来: {names.get(kind,'-')}    予測: {row.get('predicted_label','-')}    信頼度: {'-' if conf is None else f'{conf:.3f}'}")

    def annotate_selected(self, label):
        if label not in VALID_LABELS: return
        index=self.get_current_review_index() if self.mode==MODE_REVIEW else self.selected_index
        if index is None or index not in self.df.index: self.status_label.config(text="修正対象パネルが選択されていません。"); return
        cols=("manual_label","final_label","label_source","reviewed_at")
        self.history.append({"index":index,"old":{c:self.df.at[index,c] for c in cols},"mode":self.mode,"review_pos":self.review_pos,"source_pos":self.source_pos,"selected_index":self.selected_index})
        self.df.at[index,"manual_label"]=label; self.df.at[index,"final_label"]=label; self.df.at[index,"label_source"]="manual"; self.df.at[index,"reviewed_at"]=datetime.now().isoformat(timespec="seconds")
        self._write_log(index); self.unsaved+=1
        if self.unsaved>=self.args.autosave_every: self.save(silent=True)
        if self.mode==MODE_REVIEW: self.review_pos+=1
        elif not self.label_is_visible(self.df.loc[index]): self.selected_index=None
        panel_id=self.df.at[index,"panel_id"] if "panel_id" in self.df.columns else index
        self.refresh(); self.status_label.config(text=f"panel_id {panel_id} を {JP[label]} に変更しました。")

    def next_review(self):
        if self.mode==MODE_REVIEW and self.review_pos<len(self.review_queue): self.review_pos+=1; self.refresh()
    def previous_review(self):
        if self.mode==MODE_REVIEW and self.review_pos>0: self.review_pos-=1; self.refresh()

    def _move_source(self, step):
        if not self.source_images: return
        self.mode=MODE_OVERVIEW; pos=self.source_pos+step
        while 0<=pos<len(self.source_images):
            if self.source_has_visible_panel(self.source_images[pos]): self.source_pos=pos; self.selected_index=None; self.refresh(); return
            pos+=step
        self.status_label.config(text="この方向にフィルター対象の元画像はありません。")
    def next_source(self): self._move_source(1)
    def previous_source(self): self._move_source(-1)

    def undo(self):
        if not self.history: self.status_label.config(text="元に戻せる操作がありません。"); return
        op=self.history.pop(); index=op["index"]
        for c,v in op["old"].items(): self.df.at[index,c]=v
        self.mode=op["mode"]; self.review_pos=op["review_pos"]; self.source_pos=op["source_pos"]; self.selected_index=op["selected_index"]
        self._write_log(index); self.unsaved+=1; self.refresh(); self.status_label.config(text="直前の分類変更を元に戻しました。")

    def save(self, silent=False):
        try: atomic_save(self.df.drop(columns=["_source_key"],errors="ignore"),self.output)
        except PermissionError as error:
            if not silent: messagebox.showerror("保存エラー",f"CSVを保存できませんでした。Excelで開いていないか確認してください。\n\n{self.output}\n{error}")
            raise
        self.unsaved=0
        if not silent: self.status_label.config(text=f"保存しました: {self.output}")

    def close(self):
        try: self.save(silent=True)
        except Exception as error:
            if not messagebox.askyesno("保存エラー",f"CSVを保存できませんでした:\n{error}\n\n保存せず終了しますか？"): return
        self.root.destroy()


def main():
    args=parse_args()
    if args.autosave_every<1: raise ValueError("--autosave-every は1以上で指定してください")
    root=tk.Tk()
    try: Annotator(root,args)
    except Exception as error:
        root.withdraw(); messagebox.showerror("起動エラー",str(error)); root.destroy(); raise
    root.mainloop()


if __name__ == "__main__":
    main()
