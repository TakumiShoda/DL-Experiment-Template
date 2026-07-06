# DL Experiment Template

最新モデルの検証、改修、訓練、精度検証を繰り返し実施するための Python 3.12 固定の深層学習実験テンプレートです。PyTorch、Hugging Face、分析、可視化、実験管理の主要パッケージを `pyproject.toml` に固定しています。

Python 自体には公式の LTS 区分がないため、このテンプレートでは ML フレームワークの wheel 対応が厚く、長期サポート OS で安定して利用しやすい Python 3.12 系を採用します。ローカル検証時点の基準は Python 3.12.3 です。

## システム要件

- OS: Linux x86_64 推奨
- Python: 3.12.x
- ディスク: GPU 対応 PyTorch を含むため 15 GB 以上の空き容量を推奨
- メモリ: 16 GB 以上推奨
- GPU: NVIDIA GPU は任意。GPU 利用時は `nvidia-smi` で認識できる NVIDIA ドライバが必要
- ネットワーク: 初回インストール時とサンプルデータセット取得時に必要

Ubuntu 系では次を先に導入します。

```bash
sudo apt update
sudo apt install -y \
  python3.12 python3.12-dev \
  build-essential git curl ffmpeg libgl1 libglib2.0-0
```

`python3.12` が OS パッケージで提供されない場合は、`pyenv` などで Python 3.12.x を導入してください。

```bash
curl https://pyenv.run | bash
pyenv install 3.12.3
pyenv local 3.12.3
```

## セットアップ

このテンプレートでは仮想環境作成と依存関係管理を uv に統一します。uv が未導入の場合は、公式の standalone installer で導入します。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version
```

リポジトリ直下で `.venv` を作成し、lockfile に基づいて依存関係を同期します。

```bash
uv sync --extra dev
```

Linux 向けの `torch==2.11.0` wheel は CUDA 13 系ランタイム依存関係を同時に解決します。NVIDIA GPU がない環境でも import と CPU 実行は可能です。GPU がある場合は、検証スクリプトが `torch.cuda.is_available()` と CUDA tensor 演算を確認します。

依存関係を変更した場合は、uv の lockfile と freeze 出力を更新します。

```bash
uv lock
uv pip freeze --python .venv/bin/python > requirements.lock
```

この作業環境では [uv.lock](uv.lock) と [requirements.lock](requirements.lock) を生成済みです。

## 環境検証

全主要ライブラリの import、PyTorch CUDA 認識、`pyproject.toml` の固定バージョンを確認します。

```bash
uv run python verify_environment.py --include-dev
```

GPU が利用できない環境では `torch.cuda.is_available: False` と表示されますが、import が成功していれば CPU 実験環境として利用できます。

## 主要パッケージ

- 深層学習: PyTorch, torchvision, torchaudio, Transformers, Accelerate, RF-DETR
- データ分析: NumPy, Polars, SciPy, scikit-learn
- 可視化: Matplotlib, Seaborn, Plotly, TensorBoard
- データセット/前処理: datasets, Pillow, OpenCV
- チューニング/管理: Optuna, MLflow
- 開発補助: JupyterLab, ipykernel, pytest, Ruff

依存関係の直接指定とバージョンは [pyproject.toml](pyproject.toml) に集約しています。

## RF-DETR インスタンスセグメンテーション

このテンプレートでは RF-DETR は `train.py` で学習し、`infer_official.py` で held-out split の精度評価、`model.predict()` ベースの推論、confusion matrix 生成をまとめて行います。学習タスクは `RFDETRSeg*` 系を使うため、インスタンスセグメンテーションです。データセットは instance mask を含む COCO 形式を前提にしてください。

`infer_official.py` は 1 本の入口ですが、内部では 2 段です。

- まず RF-DETR 公式の evaluation primitive (`trainer.validate(...)` / `trainer.test(...)`) を呼んで `metrics.json` の `official_metrics` を出す
- 次に notebook に近い `model.predict()` 経路で `predictions.jsonl`、`latency.json`、confusion matrix を出す

つまり、メトリクス算出を `pycocotools.COCOeval` で自前実装する必要はありません。RF-DETR 公式の evaluator が `bbox` / `segm` の mAP, mAR, F1 を返します。

予測済みの `predictions.jsonl` と COCO annotation から、mask IoU ベースの confusion matrix を作る補助スクリプトも用意しています。

```bash
uv run python scripts/build_confusion_matrix.py \
  --annotation data/test/_annotations.coco.json \
  --predictions artifacts/rfdetr_seg_nano/20260625_120000/test/predictions.jsonl \
  --output-dir artifacts/rfdetr_seg_nano/20260625_120000/test/confusion_matrix \
  --iou-threshold 0.5
```

出力:

- `confusion_matrix_counts.csv`
- `confusion_matrix_normalized.csv`
- `confusion_matrix.png`
- `confusion_matrix_summary.json`

学習:

```bash
uv run python train.py \
  --dataset-dir datasets/my_dataset \
  --output-dir artifacts/rfdetr_seg_medium/20260625_120000 \
  --model-size medium \
  --epochs 40 \
  --batch-size 2 \
  --grad-accum-steps 8 \
  --lr 3e-5 \
  --lr-encoder 1.5e-4 \
  --weight-decay 1e-4 \
  --warmup-epochs 0.0 \
  --use-ema \
  --eval-interval 1 \
  --resolution 648
```

公式 notebook に近い高レベル API で学習だけ回したい場合は、薄いラッパーの `train_official.py` も使えます。

```bash
uv run python train_official.py \
  --dataset-dir data \
  --model-size nano \
  --epochs 40 \
  --batch-size 4 \
  --grad-accum-steps 4 \
  --resolution 648
```

`--output-dir` を省略した場合は、`artifacts/rfdetr_seg_<model>_official/<YYYYmmdd_HHMMSS>/` が自動作成されます。  
固定の出力先を使いたい場合だけ `--output-dir ...` を明示してください。

`run_n.sh`, `run_s.sh`, `run_m.sh`, `run_l.sh` の学習ステップも、この `train_official.py` を呼ぶ形に揃えています。  
学習後は二段構えです。

- `export_tensorrt.py` / `benchmark_tensorrt.py`: `model.export(...)` で ONNX を出し、`trtexec` で FP16 / batch size 1 の TensorRT engine と latency を出す
- `infer_official.py`: 公式 evaluator で `metrics.json` を出し、続けて notebook に近い `model.predict()` 経路で `latency.json` と confusion matrix を出す

このラッパーは Roboflow COCO 形式を前提にします。最低限、次の構成が必要です。

```text
data/
  train/
    _annotations.coco.json
  valid/
    _annotations.coco.json
```

追加した主な学習パラメータ:

- `--warmup-epochs`: LR warmup の長さ
- `--weight-decay`: optimizer の weight decay
- `--use-ema` / `--no-use-ema`: EMA を使うか
- `--eval-interval`: validation metric の算出間隔
- `--lr-encoder`: backbone encoder 側の学習率

小規模データで forgetting を抑えたい場合の例:

```bash
uv run python train.py \
  --dataset-dir datasets/my_dataset \
  --output-dir artifacts/rfdetr_seg_medium/20260625_120000 \
  --model-size medium \
  --epochs 25 \
  --batch-size 2 \
  --grad-accum-steps 8 \
  --lr 1e-5 \
  --lr-encoder 5e-6 \
  --weight-decay 1e-4 \
  --warmup-epochs 1.0 \
  --use-ema \
  --eval-interval 1 \
  --resolution 648
```

TensorRT export / benchmark:

```bash
uv run python export_tensorrt.py \
  --weights artifacts/rfdetr_seg_medium/20260625_120000/checkpoint_best_total.pth \
  --model-size medium \
  --output-dir artifacts/rfdetr_seg_medium/20260625_120000/tensorrt \
  --batch-size 1 \
  --resolution 648

uv run python benchmark_tensorrt.py \
  --engine artifacts/rfdetr_seg_medium/20260625_120000/tensorrt/rfdetr-seg-medium.engine \
  --output-dir artifacts/rfdetr_seg_medium/20260625_120000/tensorrt
```

推論と評価:

```bash
uv run python infer_official.py \
  --dataset-dir datasets/my_dataset \
  --split test \
  --weights artifacts/rfdetr_seg_medium/20260625_120000/checkpoint_best_total.pth \
  --model-size medium \
  --resolution 648 \
  --threshold 0.5 \
  --batch-size 4 \
  --output-dir artifacts/rfdetr_seg_medium/20260625_120000/test \
  --save-annotated
```

出力:

- `artifacts/rfdetr_seg_medium/<timestamp>/tensorrt/export_metadata.json`: ONNX export 条件
- `artifacts/rfdetr_seg_medium/<timestamp>/tensorrt/engine_build.json`: `trtexec` による engine 化の記録
- `artifacts/rfdetr_seg_medium/<timestamp>/tensorrt/latency_tensorrt.json`: TensorRT engine の latency 集計
- `artifacts/rfdetr_seg_medium/<timestamp>/test/metrics.json`: 公式 evaluator が返す最終精度
- `artifacts/rfdetr_seg_medium/<timestamp>/test/predictions.jsonl`: 画像ごとの推論結果
- `artifacts/rfdetr_seg_medium/<timestamp>/test/latency.json`: `model.predict()` ベースのレイテンシー集計
- `artifacts/rfdetr_seg_medium/<timestamp>/test/annotated/`: mask と bbox を描画した画像
- `artifacts/rfdetr_seg_medium/<timestamp>/test/confusion_matrix_score_*`: predictions から生成した confusion matrix 一式

注意:

- `run_*.sh` では `tensorrt/` に ONNX/TensorRT 由来の出力、`test/` に `metrics.json`, `predictions.jsonl`, `latency.json`, `confusion_matrix_score_*/` をまとめて保存します。
- TensorRT 段は `trtexec` バイナリが必要です。PATH 上にない場合は `TRTEXEC_BIN=/path/to/trtexec` を指定してください。
- `infer_official.py` 単体で official evaluator と `model.predict()` の両方を呼びます。

`run_n.sh` などの学習ループは、既定で `artifacts/rfdetr_seg_<model>/<YYYYmmdd_HHMMSS>/` に出力します。  
そのため、古い run は既定では上書きされません。固定パスに出したい場合だけ `OUTPUT_DIR=...` を明示してください。

現在の `run_*.sh` の既定ハイパーパラメータは、`data/train` を 1000 枚に prune した前提で調整しています。  
特に `grad_accum_steps` と `warmup_epochs` は、train split 縮小で不足しやすい optimizer step 数を補う方向で見直しています。

`--resolution` を省略した場合は、まず checkpoint metadata から解決し、見つからなければ `648` を使います。学習時と同じ解像度を指定してください。

学習後に推論までまとめて回す場合:

```bash
./run_train_then_infer.sh
```

環境変数で主要パラメータを上書きできます。

```bash
MODEL_SIZE=small DATASET_DIR=datasets/my_dataset EPOCHS=30 ./run_train_then_infer.sh
```

## 画像分類サンプル

まずネットワークに依存しない `FakeData` で、小さな CNN の訓練ループ、TensorBoard、MLflow、モデル保存を確認します。

```bash
uv run python examples/train_image_classifier.py \
  --epochs 1 \
  --batch-size 16 \
  --workers 0 \
  --fake-data \
  --limit-train-batches 1 \
  --limit-val-batches 1
```

実データで確認する場合は CIFAR-10 を使います。初回実行時は `data/raw` にデータセットをダウンロードします。モデル、ログ、MLflow の出力は `.gitignore` 済みです。

```bash
uv run python examples/train_image_classifier.py \
  --epochs 1 \
  --batch-size 128 \
  --limit-train-batches 100 \
  --limit-val-batches 20
```

TensorBoard は次で確認できます。

```bash
uv run tensorboard --logdir logs/tensorboard
```

MLflow UI は次で確認できます。

```bash
uv run mlflow ui --backend-store-uri mlruns
```

## FiftyOne で GT 可視化

train split の GT bbox / instance mask をブラウザで確認する場合は、次を実行します。

```bash
uv sync --extra dev
uv run python scripts/launch_fiftyone_train_gt.py \
  --dataset-dir data/train \
  --labels-path data/train/_annotations.coco.json \
  --dataset-name train_gt_review \
  --port 5152
```

起動すると最後に `URL: http://localhost:5152/datasets/train_gt_review` のような URL が出ます。  
初回は 1000 枚分の import が走るため、数十秒ほどローディングが続きます。

もしブラウザがずっと待ち状態のままなら、まず依存関係を lockfile どおりに戻してください。

```bash
uv sync --extra dev
```

その後に再度起動します。FiftyOne は `uv` 管理下で使う前提です。`uv pip install` だけで一時的に入れると、次の `uv run` で依存が戻って再発します。

## 推奨ディレクトリ

```text
data/raw/          # 外部から取得した元データ
data/interim/      # 中間データ
data/processed/    # 学習用に加工済みのデータ
logs/              # TensorBoard などのログ
mlruns/            # MLflow ローカルトラッキング
artifacts/models/  # 学習済みモデル
checkpoints/       # 学習途中のチェックポイント
```

これらは実験ごとに大きくなりやすいため、`.gitignore` でリポジトリ管理対象から除外しています。
