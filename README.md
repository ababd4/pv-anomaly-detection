# PV Anomaly Detection

太陽光パネル（PV）の異常検知を行うデスクトップアプリケーション（GUI）および、検知・分類モデルの学習・評価実験用リポジトリです。

## ディレクトリ構成

```text
pv-anomaly-detection/
├── App/                        # 本番デスクトップGUIアプリケーション（PySide6）
│   ├── app.py                  # アプリケーション本体・エントリーポイント
│   ├── app_config.json         # アプリケーション設定ファイル
│   ├── config_manager.py       # 設定管理モジュール
│   ├── settings_dialog.py      # 設定画面UI
│   ├── worker.py               # バックグラウンド推論ワーカー
│   └── core/                   # 推論・位置推定・動画処理コアロジック
│       ├── locEst.py
│       └── video.py
├── finetuning/                 # モデル学習・精度検証・トラッキング実験
│   ├── notebooks/              # 学習・グリッドサーチ・比較検証用 Jupyter Notebook
│   └── scripts/                # 前処理・評価・トラッキング検証・アノテーションツール
├── pyproject.toml              # プロジェクト設定・依存ライブラリ定義（uv管理）
├── uv.lock                     # パッケージバージョン固定ファイル
└── .gitignore                  # ホワイトリスト方式のGit除外設定
```

## 動作要件・推奨環境

本番想定の NVIDIA RTX 50シリーズおよび検証用の RTX 40シリーズ双方での互換性を確保するため、**CUDA 12.8（`cu128`）** を基準に環境を統一しています。

* **OS:** Windows 10 / 11 (64-bit)
* **GPU:** NVIDIA 製 GPU（RTX 30 / 40 / 50 シリーズ等）
* **NVIDIA ドライバ:** **Ver. 570.00 以上**（`nvidia-smi` コマンドで確認可能）
* **Python:** 3.11 以上 3.13 未満（`uv` により自動導入されます）
* **パッケージ管理:** `uv`

## 環境構築手順

### 1. `uv` のインストール（未導入の場合のみ）

PowerShell を開き、以下のコマンドを実行して `uv` をインストールします。インストール後は PowerShell を再起動してください。

```powershell
powershell -ExecutionPolicy ByPass -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"
```

### 2. リポジトリのクローンと仮想環境の構築

```powershell
git clone [https://github.com/ababd4/pv-anomaly-detection.git](https://github.com/ababd4/pv-anomaly-detection.git)
cd pv-anomaly-detection
uv sync
```

### 3. GPU（CUDA 12.8）の動作確認

以下のコマンドを実行し、PyTorch から GPU が認識されていることを確認します。

```powershell
uv run python -c "import torch; print(torch.__version__, 'GPU:', torch.cuda.is_available())"
```

`2.7.x+cu128 GPU: True`（またはそれ以上のバージョンと `True`）と表示されれば構築完了です。

## データセット・学習済みモデルの配置

容量削減およびセキュリティ保護のため、以下のファイルは Git 管理対象外（`.gitignore`）となっています。別途共有されているストレージから取得し、所定のディレクトリへ配置してください。

* 学習済みモデル重みファイル（`*.pt`, `*.onnx`, `*.engine`）
* 学習・検証用画像データセットおよびテスト用動画ファイル（`*.mp4`, `*.avi` 等）
* 位置情報・実験出力ログファイル（`*.csv` 等）

## 実行方法

`uv run` を使用することで、仮想環境を手動で有効化（`activate`）せずに実行できます。

### デスクトップアプリの起動

```powershell
uv run python App/app.py
```

### 実験スクリプトの実行例

```powershell
uv run python finetuning/scripts/tracker_majority.py --config <設定JSONファイルのパス>
```

### Jupyter Notebook の利用

VS Code 等で `finetuning/notebooks/` 内の `.ipynb` ファイルを開き、画面右上のカーネル選択からプロジェクト内の `.venv`（Python 3.11/3.12）を選択して実行してください。

## 開発・Git運用上のルール

* **ライブラリの追加:** 新しいパッケージを導入する際は `pip install` ではなく `uv add <パッケージ名>` を使用し、`pyproject.toml` と `uv.lock` をコミットしてください。
* **ホワイトリスト方式の `.gitignore`:** 本リポジトリは意図しないデータや機密情報の誤プッシュを防ぐため、許可されたファイルのみを追跡する設定になっています。トップ階層に新しいディレクトリや設定ファイルを追加した場合は、`.gitignore` に許可ルールを追記してください。
* **Notebook の出力クリア:** `.ipynb` ファイルをコミットする際は、容量肥大を防ぐためセルの実行出力をクリアしてからプッシュしてください。