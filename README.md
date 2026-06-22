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

- 深層学習: PyTorch, torchvision, torchaudio, Transformers, Accelerate
- データ分析: NumPy, Polars, SciPy, scikit-learn
- 可視化: Matplotlib, Seaborn, Plotly, TensorBoard
- データセット/前処理: datasets, Pillow, OpenCV
- チューニング/管理: Optuna, MLflow
- 開発補助: JupyterLab, ipykernel, pytest, Ruff

依存関係の直接指定とバージョンは [pyproject.toml](pyproject.toml) に集約しています。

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
