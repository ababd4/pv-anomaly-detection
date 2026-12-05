# YOLO Panel Annotator

画像フォルダから矩形アノテーションを作成し、Ultralytics YOLOの学習形式へ直接出力するデスクトップアプリです。初期ラベルは `panel` です。

## 主な機能
- 画像フォルダの再帰読み込み（jpg/png/bmp/tiff/webp）
- ドラッグで矩形作成、クリック選択、Delete削除、前後移動、常時自動保存
- JSON設定、ラベル追加
- `best.pt` など既存Ultralytics検出モデルによる現在画像/全画像の自動アノテーション
- train/val/test分割、YOLO txt、`data.yaml`、再現用manifestの一括出力
- サブフォルダや同名画像に対応した衝突回避

## セットアップ
Python 3.10以上を推奨します。

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
python main.py --config config.json
```

LinuxではTkが無い場合 `sudo apt install python3-tk` が必要です。

## 最初の使い方
1. `config.json` の `model.path` を自作モデルの `.pt` に変更します。手動だけなら変更不要です。
2. 起動して「フォルダを開く」。
3. panelをドラッグで囲む。ラベルは画像フォルダ内 `.annotations/` に即時保存されます。
4. 必要に応じて「自動:現在」または「自動:全画像」。
5. 全件を目視修正してから「YOLO出力」。
6. 生成された `yolo_dataset/data.yaml` を指定して学習します。

```bash
yolo detect train data="/absolute/path/to/yolo_dataset/data.yaml" model=yolo11n.pt epochs=100 imgsz=640
```

## normal / cluster / hotspot モデルを使う場合
既存モデルの3クラスはすべて「パネル領域を検出した結果」として `panel` に統合できます。`config.json` には次の変換を設定済みです。

```json
"class_mapping": {
  "normal": "panel",
  "cluster": "panel",
  "hotspot": "panel",
  "panel": "panel"
}
```

自動アノテーション時は、元モデルが `normal`、`cluster`、`hotspot` のどれを予測しても、出力はクラスID 0の `panel` になります。大文字小文字は区別しません。これは「状態分類」ではなく「パネル位置だけを教師データにする」用途に適しています。複数クラスの予測boxが同じパネルに重なった場合は重複が残る可能性があるため、目視確認してください。

## ズーム操作
- マウスホイール: カーソル位置を中心に0.25～8倍でズーム
- マウス中ボタンドラッグ: 表示移動
- `0`キーまたは「表示を合わせる」: 全体表示へ戻す
- ズーム中もboxの作成・選択・削除が可能

## config.json
- `classes`: クラス順。先頭の `panel` はクラスID 0。
- `annotation_dir`: 作業ラベルの保存先。元画像は変更しません。
- `model.path`: 自作Ultralytics YOLO重み。相対パスは起動ディレクトリ基準。
- `confidence`: 自動ラベル採用しきい値。最初は0.25、誤検出が多いなら0.4前後へ。
- `iou`: NMSのIoUしきい値。
- `imgsz`: 推論画像サイズ。小さいpanelなら1024なども検討。ただし遅くなります。
- `device`: `null`は自動、`0`はCUDA GPU 0、`cpu`はCPU。
- `merge_mode`: `replace`は既存ラベル置換、`append`は追加。通常はreplace推奨。
- `class_mapping`: モデルのクラス名から本データセット名への変換。
- `export.split`: 比率。端数はtestへ入ります。test=0なら残差もtestに入る点に注意し、完全に不要なら train+val が全件になる比率と件数を確認してください。

## 品質チェックの実務上の注意
自動アノテーションは下書きです。全画像を確認し、見逃し、重複、画像外、極小boxを修正してください。panelが密集する画像では、低confidenceによる見逃しとNMSによる隣接panelの抑制が起きやすいため、confidence 0.15～0.30、iou 0.7～0.85も比較対象です。

## 出力構造
```
yolo_dataset/
  data.yaml
  manifest.json
  images/train, images/val, images/test
  labels/train, labels/val, labels/test
```
ラベル1行は `class_id x_center y_center width height` で、座標は0～1に正規化されます。未検出画像にも空のtxtを作ります。
