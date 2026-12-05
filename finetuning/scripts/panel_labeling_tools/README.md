# 太陽光パネル 半自動ラベリングツール

## 構成
- `predict_labels.py`: 学習済みYOLO ClassificationモデルでCSVに仮ラベル、各クラス確率、要確認フラグを書き込みます。
- `annotation_app.py`: `クラスター断線予測` または `低信頼度` の行を表示し、人手で確定します。

## インストール
```bash
pip install -r requirements.txt
```

## 1. 仮ラベル生成
モデル内のクラス名が normal / cluster_disconnection / hotspot に対応していれば自動判定します。クラス名が異なる場合は `--class-map` を指定してください。

```bash
python predict_labels.py ^
  --csv similarity_yolo.csv ^
  --model runs/classify/train/weights/best.pt ^
  --output similarity_yolo_labeled.csv ^
  --dataset-root C:\Lab2026\pv-anomaly-detection ^
  --threshold 0.80 ^
  --class-map "0=normal,1=cluster_disconnection,2=hotspot" ^
  --device 0
```

PowerShellでは `^` を使わず1行で実行するか、継続文字をバッククォートに変更してください。

## 2. 人手アノテーション
```bash
python annotation_app.py ^
  --csv similarity_yolo_labeled.csv ^
  --dataset-root C:\Lab2026\pv-anomaly-detection
```

### キー
- `1`: 正常
- `2`: クラスター断線
- `3`: ホットスポット
- `→`: 今は保留して次へ
- `←`: 前へ
- `U`: 直前の変更を元に戻す
- `Ctrl+S`: CSV保存

分類操作は即時に `.annotations.jsonl` に記録され、既定では20件ごとおよび終了時にCSVへ保存されます。初回起動時に `.bak` も作成します。

## 出力列
- `predicted_label`, `predicted_confidence`
- `prob_normal`, `prob_cluster_disconnection`, `prob_hotspot`
- `needs_review`, `review_reason`
- `manual_label`, `final_label`, `label_source`, `reviewed_at`

`final_label` を最終的な学習ラベルとして使用してください。要確認データは、人手確定前には空欄です。
