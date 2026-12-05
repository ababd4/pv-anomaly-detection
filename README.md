## Introduction
太陽光パネルの異常検知アプリです。


## Usage
`py -3.11 -m venv .venv`で仮想環境を作成したのち、`pip install -r requirements.txt`をプロジェクトフォルダ内で実行してください。

## Route
以下のように配置してください。\
`dataset/`, `.pt`はgoogle drive/teamsからダウンロードして使ってください。

```text
PV-ANOMALY-DETECTION/
├── finetuning/              
│   ├── configs/             # 学習設定ファイル群
│   ├── datasets/            # 画像・ラベルデータ
│   │   ├──horizontal_dataset/
│   │   ├──vertical_dataset/
│   │   └──merged_dataset/
│   └── finetuning.ipynb     # 学習実行用ノートブック
├── LocEstimation/           # 位置推定に関する処理
├── App
│   ├── app.py               # アプリケーションのメイン実行ファイル
│   ├── video.py             # 動画作成処理用ファイル
│   └── best.pt              # YOLOのモデルファイル
├── video                    # 動画ファイル用ディレクトリ
├── requirements.txt         # 必要なPythonパッケージ一覧
└── README.md                # プロジェクトの説明書 (このファイル)
```