#!/usr/bin/env bash
# どこで: run_2xl.sh
# 何を: Bash 以外で起動された場合に Bash へ再実行する
# なぜ: 配列構文を使っているため、sh 実行だと構文エラーになるため
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DATASET_DIR="${DATASET_DIR:-data}"
MODEL_SIZE="${MODEL_SIZE:-2xlarge}"
RUN_TIMESTAMP="${RUN_TIMESTAMP:-$(date '+%Y%m%d_%H%M%S')}"
OUTPUT_ROOT="${OUTPUT_ROOT:-artifacts/rfdetr_seg_${MODEL_SIZE}}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${RUN_TIMESTAMP}}"
SPLIT="${SPLIT:-test}"
THRESHOLD="${THRESHOLD:-0.5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
INFER_DTYPE="${INFER_DTYPE:-float32}"
OPTIMIZE_INFERENCE="${OPTIMIZE_INFERENCE:-1}"
SAVE_ANNOTATED="${SAVE_ANNOTATED:-0}"
BUILD_CONFUSION_MATRIX="${BUILD_CONFUSION_MATRIX:-1}"
CONFUSION_SCORE_THRESHOLD="${CONFUSION_SCORE_THRESHOLD:-0.4}"
INFER_WARMUP_BATCHES="${INFER_WARMUP_BATCHES:-3}"
BUILD_TENSORRT="${BUILD_TENSORRT:-1}"
# TensorRT の trtexec バイナリ。未指定ならリポジトリ同梱の TensorRT-11.1.0.106 を自動検出する。
# なぜ: export 忘れでもパイプラインが動くようにするため（見つからなければ空のままで従来通り）。
TRTEXEC_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRTEXEC_DEFAULT="${TRTEXEC_REPO_DIR}/TensorRT-11.1.0.106/bin/trtexec"
if [[ -z "${TRTEXEC_BIN:-}" && -x "${TRTEXEC_DEFAULT}" ]]; then
  TRTEXEC_BIN="${TRTEXEC_DEFAULT}"
fi
TRTEXEC_BIN="${TRTEXEC_BIN:-}"
TRT_DRY_RUN="${TRT_DRY_RUN:-0}"
TRT_WORKSPACE_MIB="${TRT_WORKSPACE_MIB:-4096}"
TRT_WARMUP_MS="${TRT_WARMUP_MS:-500}"
TRT_AVG_RUNS="${TRT_AVG_RUNS:-1000}"
TRT_DURATION_S="${TRT_DURATION_S:-10}"
#
# 学習ハイパーパラメータの既定値。基本は run_l.sh と揃え、モデルサイズだけ 2xlarge に変更。
#   RESOLUTION              : large と比較可能にするため 960 に統一（block_size=patch12*windows2=24 の倍数）。
#                             公式既定は 768 だが、このデータは高解像度ほど精度が伸びるため 960 を既定に。
#   EPOCHS / EARLY_STOPPING : 50 上限＋早期停止 patience 10（ピーク後の無駄を削減）
#   WARMUP_EPOCHS           : 1.0（DETR系の初期安定化）
# 注意: 2xlarge は最大サイズ（dec_layers 6・num_queries 300）でVRAM消費が大きい。960 でOOMするなら
#       TRAIN_BATCH_SIZE を小さく指定するか RESOLUTION を下げること。LR・batch は公式既定のまま。
EPOCHS="${EPOCHS:-50}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-}"
LR="${LR:-}"
LR_ENCODER="${LR_ENCODER:-}"
WEIGHT_DECAY="${WEIGHT_DECAY:-}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-1.0}"
EVAL_INTERVAL="${EVAL_INTERVAL:-}"
RESOLUTION="${RESOLUTION:-1152}"
NUM_WORKERS="${NUM_WORKERS:-}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-10}"
USE_EMA="${USE_EMA:-}"
FREEZE_BACKBONE="${FREEZE_BACKBONE:-0}"
PROGRESS_BAR="${PROGRESS_BAR:-tqdm}"
# LETTERBOX: 学習・評価を letterbox（アス比保持＋黒パディング）で回す実験用スイッチ。
# 既定は 0（OFF＝square-stretch）。検証の結果 square-stretch の方が精度が高かったため既定OFF。
#   （letterbox: 既知micro precision 89.7% / 6000A↔B混同215 vs square: 92.1% / 176）
# LETTERBOX=1 で letterbox 学習を再現可能。ON時は学習と整合させるため推論も
# eval_letterbox.py(letterbox推論)に自動で切り替える。
LETTERBOX="${LETTERBOX:-0}"

mkdir -p "${OUTPUT_DIR}"
echo "[run] output_dir=${OUTPUT_DIR}"
CHECKPOINT_PATH="${OUTPUT_DIR}/checkpoint_best_total.pth"
TENSORRT_OUTPUT_DIR="${OUTPUT_DIR}/tensorrt"
INFER_OUTPUT_DIR="${OUTPUT_DIR}/${SPLIT}"

train_cmd=(
  uv run python train_official.py
  --dataset-dir "${DATASET_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --model-size "${MODEL_SIZE}"
  --progress-bar "${PROGRESS_BAR}"
)

if [[ -n "${TRAIN_BATCH_SIZE}" ]]; then
  train_cmd+=(--batch-size "${TRAIN_BATCH_SIZE}")
fi

if [[ -n "${GRAD_ACCUM_STEPS}" ]]; then
  train_cmd+=(--grad-accum-steps "${GRAD_ACCUM_STEPS}")
fi

if [[ -n "${EPOCHS}" ]]; then
  train_cmd+=(--epochs "${EPOCHS}")
fi

if [[ -n "${LR}" ]]; then
  train_cmd+=(--lr "${LR}")
fi

if [[ -n "${LR_ENCODER}" ]]; then
  train_cmd+=(--lr-encoder "${LR_ENCODER}")
fi

if [[ -n "${WEIGHT_DECAY}" ]]; then
  train_cmd+=(--weight-decay "${WEIGHT_DECAY}")
fi

if [[ -n "${WARMUP_EPOCHS}" ]]; then
  train_cmd+=(--warmup-epochs "${WARMUP_EPOCHS}")
fi

if [[ -n "${EVAL_INTERVAL}" ]]; then
  train_cmd+=(--eval-interval "${EVAL_INTERVAL}")
fi

if [[ -n "${RESOLUTION}" ]]; then
  train_cmd+=(--resolution "${RESOLUTION}")
fi

if [[ -n "${NUM_WORKERS}" ]]; then
  train_cmd+=(--num-workers "${NUM_WORKERS}")
fi

if [[ -n "${EARLY_STOPPING_PATIENCE}" ]]; then
  train_cmd+=(--early-stopping --early-stopping-patience "${EARLY_STOPPING_PATIENCE}")
fi

if [[ "${USE_EMA}" == "1" ]]; then
  train_cmd+=(--use-ema)
elif [[ "${USE_EMA}" == "0" ]]; then
  train_cmd+=(--no-use-ema)
fi

if [[ "${FREEZE_BACKBONE}" == "1" ]]; then
  echo "[warn] FREEZE_BACKBONE=1 was requested, but official RF-DETR .train() does not expose freeze_backbone. Ignoring."
fi

if [[ "${LETTERBOX}" == "1" ]]; then
  train_cmd+=(--letterbox)
fi

"${train_cmd[@]}"

if [[ "${BUILD_TENSORRT}" == "1" ]]; then
  export_cmd=(
    uv run python export_tensorrt.py
    --weights "${CHECKPOINT_PATH}"
    --output-dir "${TENSORRT_OUTPUT_DIR}"
    --model-size "${MODEL_SIZE}"
    --batch-size 1
    --workspace-mib "${TRT_WORKSPACE_MIB}"
    --warmup-ms "${TRT_WARMUP_MS}"
    --avg-runs "${TRT_AVG_RUNS}"
    --duration-s "${TRT_DURATION_S}"
  )

  if [[ -n "${TRTEXEC_BIN}" ]]; then
    export_cmd+=(--trtexec-bin "${TRTEXEC_BIN}")
  fi

  if [[ "${TRT_DRY_RUN}" == "1" ]]; then
    export_cmd+=(--dry-run)
  fi

  "${export_cmd[@]}"

  benchmark_cmd=(
    uv run python benchmark_tensorrt.py
    --engine "${TENSORRT_OUTPUT_DIR}/rfdetr-seg-${MODEL_SIZE}.engine"
    --output-dir "${TENSORRT_OUTPUT_DIR}"
    --workspace-mib "${TRT_WORKSPACE_MIB}"
    --warmup-ms "${TRT_WARMUP_MS}"
    --avg-runs "${TRT_AVG_RUNS}"
    --duration-s "${TRT_DURATION_S}"
  )

  if [[ -n "${TRTEXEC_BIN}" ]]; then
    benchmark_cmd+=(--trtexec-bin "${TRTEXEC_BIN}")
  fi

  if [[ "${TRT_DRY_RUN}" == "1" ]]; then
    benchmark_cmd+=(--dry-run)
  fi

  "${benchmark_cmd[@]}"
fi

if [[ "${LETTERBOX}" == "1" ]]; then
  # letterbox学習モデルは letterbox 推論で評価（学習と同一前処理＝不整合を避ける）。
  # eval_letterbox.py が letterbox前処理→per-query argmax→元座標へ逆変換→混同行列 を行う。
  infer_cmd=(
    uv run python eval_letterbox.py
    --dataset-dir "${DATASET_DIR}"
    --split "${SPLIT}"
    --weights "${CHECKPOINT_PATH}"
    --model-size "${MODEL_SIZE}"
    --output-dir "${INFER_OUTPUT_DIR}"
    --threshold "${CONFUSION_SCORE_THRESHOLD}"
    --confusion-score-threshold "${CONFUSION_SCORE_THRESHOLD}"
  )
  "${infer_cmd[@]}"
else
  # 既存経路（square-stretch 推論）
  infer_cmd=(
    uv run python infer_official.py
    --dataset-dir "${DATASET_DIR}"
    --split "${SPLIT}"
    --weights "${CHECKPOINT_PATH}"
    --output-dir "${INFER_OUTPUT_DIR}"
    --model-size "${MODEL_SIZE}"
    --threshold "${THRESHOLD}"
    --confusion-score-threshold "${CONFUSION_SCORE_THRESHOLD}"
    --batch-size "${BATCH_SIZE}"
    --dtype "${INFER_DTYPE}"
    --warmup-batches "${INFER_WARMUP_BATCHES}"
  )

  if [[ -n "${NUM_WORKERS}" ]]; then
    infer_cmd+=(--num-workers "${NUM_WORKERS}")
  fi

  if [[ "${OPTIMIZE_INFERENCE}" == "1" ]]; then
    infer_cmd+=(--optimize)
  else
    infer_cmd+=(--no-optimize)
  fi

  if [[ "${SAVE_ANNOTATED}" == "1" ]]; then
    infer_cmd+=(--save-annotated)
  fi

  if [[ "${BUILD_CONFUSION_MATRIX}" == "1" ]]; then
    infer_cmd+=(--build-confusion-matrix)
  else
    infer_cmd+=(--no-build-confusion-matrix)
  fi

  "${infer_cmd[@]}"
fi
