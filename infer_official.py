#!/usr/bin/env python3
"""Evaluate RF-DETR officially, then predict via the official high-level API.

Where:
  infer_official.py
What:
  Runs the official validation/test primitive to produce `metrics.json`, then
  uses `model.predict()` to write `predictions.jsonl`, `latency.json`, and an
  optional confusion matrix from those predictions.
Why:
  The repository only needs one public inference entrypoint. Precision comes
  from the official evaluator, while confusion and latency come from the
  official high-level predict path.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from rfdetr import (
    RFDETRSeg2XLarge,
    RFDETRSegLarge,
    RFDETRSegMedium,
    RFDETRSegNano,
    RFDETRSegSmall,
    RFDETRSegXLarge,
)
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from supervision import Detections


MODEL_CLASSES = {
    "nano": RFDETRSegNano,
    "small": RFDETRSegSmall,
    "medium": RFDETRSegMedium,
    "large": RFDETRSegLarge,
    "xlarge": RFDETRSegXLarge,
    "2xlarge": RFDETRSeg2XLarge,
}


def resolve_trainer_device_kwargs(device: Any) -> tuple[str | None, list[int] | None]:
    if device in (None, "auto"):
        return "auto", None
    return RFDETRSegMedium._resolve_trainer_device_kwargs(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-size", choices=sorted(MODEL_CLASSES), default="nano")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device")
    parser.add_argument("--progress-bar", choices=("tqdm", "rich", "none"))
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--optimize", dest="optimize", action="store_true")
    parser.add_argument("--no-optimize", dest="optimize", action="store_false")
    parser.set_defaults(optimize=None)
    parser.add_argument("--save-annotated", action="store_true")
    parser.add_argument("--build-confusion-matrix", dest="build_confusion_matrix", action="store_true")
    parser.add_argument("--no-build-confusion-matrix", dest="build_confusion_matrix", action="store_false")
    parser.set_defaults(build_confusion_matrix=True)
    parser.add_argument("--confusion-score-threshold", type=float, default=0.4)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--warmup-batches", type=int, default=3)
    return parser.parse_args()


def infer_resolution_from_checkpoint(weights_path: Path) -> int | None:
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)

    args = checkpoint.get("args")
    if isinstance(args, dict):
        resolution = args.get("resolution")
        if isinstance(resolution, int):
            return resolution

    hyper_parameters = checkpoint.get("hyper_parameters")
    if isinstance(hyper_parameters, dict):
        model_config = hyper_parameters.get("model_config")
        if isinstance(model_config, dict):
            resolution = model_config.get("resolution")
            if isinstance(resolution, int):
                return resolution

    # チェックポイント本体に解像度が無い場合のフォールバック。rfdetr は学習時に
    # 同じディレクトリへ training_config.json を書き出し、その model_config.resolution
    # に学習解像度（--resolution 上書きも反映）が残る。これを読むことで、非デフォルト
    # 解像度で学習した場合でも eval/export の解像度を学習と自動一致させられる。
    training_config_path = weights_path.parent / "training_config.json"
    if training_config_path.exists():
        try:
            training_config = json.loads(training_config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            training_config = {}
        model_config = training_config.get("model_config")
        if isinstance(model_config, dict):
            resolution = model_config.get("resolution")
            if isinstance(resolution, int):
                return resolution

    return None


def resolve_split_dir(dataset_dir: Path, split: str) -> Path:
    if split == "val":
        return dataset_dir / "valid"
    return dataset_dir / split


def apply_resolution_override(model: Any, resolution: int) -> None:
    block_size = model.model_config.patch_size * model.model_config.num_windows
    if resolution % block_size != 0:
        raise ValueError(
            f"resolution={resolution} is not divisible by patch_size ({model.model_config.patch_size}) * "
            f"num_windows ({model.model_config.num_windows}) = {block_size}."
        )

    current_pe = model.model_config.positional_encoding_size
    derived_pe = model.model_config.resolution // model.model_config.patch_size
    if current_pe == derived_pe:
        model.model_config.positional_encoding_size = resolution // model.model_config.patch_size
    model.model_config.resolution = resolution

    if hasattr(model.model, "resolution"):
        model.model.resolution = resolution
    if hasattr(model.model, "args"):
        if hasattr(model.model.args, "resolution"):
            model.model.args.resolution = resolution
        if hasattr(model.model.args, "positional_encoding_size"):
            model.model.args.positional_encoding_size = model.model_config.positional_encoding_size


def build_eval_stack(args: argparse.Namespace) -> tuple[Any, Any, Any, Any, Any]:
    # 学習時解像度をチェックポイントから復元し、その解像度でモデルを構築する。
    # 既定解像度で構築してから解像度だけ後付けで上書きすると、PE パラメータが既定グリッドの
    # まま残り、学習済み PE を一度既定へ落として評価時に再補間する「二重補間」で精度が劣化する。
    # resolution と positional_encoding_size を揃えて構築すれば、学習済み PE をそのまま使える。
    # （Seg モデルは PE = resolution // patch_size の関係。）外部からの解像度指定は廃止済み。
    resolution = infer_resolution_from_checkpoint(args.weights)
    if resolution is not None:
        patch_size = MODEL_CLASSES[args.model_size]._model_config_class().patch_size
        model = MODEL_CLASSES[args.model_size](
            pretrain_weights=str(args.weights),
            resolution=resolution,
            positional_encoding_size=resolution // patch_size,
        )
        apply_resolution_override(model, resolution)  # 各解像度属性を確実に同期
    else:
        model = MODEL_CLASSES[args.model_size](pretrain_weights=str(args.weights))

    # 選択を per-query argmax に一本化（重複検出の根絶。TRT焼き込み版と同一ロジック）
    install_argmax_selection(model)

    train_kwargs: dict[str, Any] = {
        "dataset_dir": str(args.dataset_dir),
        "output_dir": str(args.output_dir),
        "batch_size": 1 if args.batch_size is None else args.batch_size,
        "num_workers": 4 if args.num_workers is None else args.num_workers,
        "tensorboard": False,
        "wandb": False,
        "mlflow": False,
    }
    if args.progress_bar is not None:
        train_kwargs["progress_bar"] = None if args.progress_bar == "none" else args.progress_bar

    train_config = model.get_train_config(**train_kwargs)
    accelerator, devices = resolve_trainer_device_kwargs(args.device)

    module = RFDETRModelModule(model.model_config, train_config)
    datamodule = RFDETRDataModule(model.model_config, train_config)

    trainer_kwargs: dict[str, Any] = {"accelerator": accelerator}
    if devices is not None:
        trainer_kwargs["devices"] = devices

    trainer = build_trainer(train_config, model.model_config, **trainer_kwargs)
    return model, train_config, module, datamodule, trainer


def build_label_maps(annotation: dict[str, Any]) -> tuple[dict[int, int], dict[int, str], dict[int, str]]:
    categories = sorted(annotation["categories"], key=lambda item: int(item["id"]))
    label_to_category = {index: int(category["id"]) for index, category in enumerate(categories)}
    label_names = {index: str(category["name"]) for index, category in enumerate(categories)}
    category_names = {int(category["id"]): str(category["name"]) for category in categories}
    return label_to_category, label_names, category_names


def normalize_prediction_batch(batch_prediction: Any) -> list[dict[str, torch.Tensor]]:
    if isinstance(batch_prediction, list):
        return batch_prediction
    if isinstance(batch_prediction, tuple):
        return list(batch_prediction)
    return [batch_prediction]


class _ArgmaxSelection:
    """後処理のクラス選択を「クエリごとの argmax（実クラス1つに確定）」へ差し替えるラッパー。

    どこで/なぜ: RF-DETR の後処理は sigmoid + top-k で、酷似クラス（例 6000_A/B）では同一クエリの
    1つの箱が複数ラベルとして選ばれ、同じ箱が重複エントリになる（＝重複検出）。ここで各クエリの
    実クラス（末尾の no-object 列を除く 0..C-1）のうち最大スコアの1クラスだけを残すよう pred_logits
    をマスクすると、top-k は必然的に各クエリ1ラベルしか拾えなくなり、重複がそもそも発生しない。

    利点: TRT へ焼き込む argmax 版デプロイと「同一の選択ロジック」で評価できる。前処理・箱/マスクの
    後処理はライブラリ純正をそのまま流用（マスクするのは pred_logits のみ）。IoU閾値も不要。
    """

    def __init__(self, inner: Any) -> None:
        self.inner = inner  # 元の PostProcess インスタンス

    def __call__(self, outputs: dict[str, torch.Tensor], target_sizes: torch.Tensor) -> Any:
        logits = outputs["pred_logits"]              # [B, Q, C+1]（末尾列 = no-object）
        num_real = logits.shape[-1] - 1              # 実クラス数（no-object を除く）
        real = logits[..., :num_real]
        max_val, max_idx = real.max(dim=-1, keepdim=True)
        # 全クラスを強く抑制し、各クエリの argmax 実クラスだけ元のロジットに戻す
        masked = torch.full_like(logits, -1e4)
        masked.scatter_(-1, max_idx, max_val)
        new_outputs = dict(outputs)
        new_outputs["pred_logits"] = masked
        return self.inner(new_outputs, target_sizes=target_sizes)


def install_argmax_selection(model: Any) -> None:
    """model.predict の選択を per-query argmax に一本化する（重複検出を根絶）。

    ライブラリ本体は改変せず、実行時に PostProcess をラッパーへ差し替えるのみ。
    """
    pp = getattr(model.model, "postprocess", None)
    if pp is None or isinstance(pp, _ArgmaxSelection):
        return
    model.model.postprocess = _ArgmaxSelection(pp)


def sanitize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                sanitized[key] = float(value.detach().cpu().item())
            else:
                sanitized[key] = value.detach().cpu().tolist()
        else:
            sanitized[key] = value
    return sanitized


def encode_mask(mask: np.ndarray) -> dict[str, Any]:
    encoded = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    encoded["counts"] = encoded["counts"].decode("utf-8")
    return encoded


def filter_prediction(
    prediction: dict[str, torch.Tensor],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    # Kept for tests and any auxiliary tooling that consumes Lightning-style
    # outputs directly. NumPy does not consume bf16, so cast explicitly first.
    scores = prediction["scores"].detach().to(torch.float32).cpu()
    keep = scores >= threshold

    boxes = prediction["boxes"].detach().to(torch.float32).cpu()[keep].numpy()
    kept_scores = scores[keep].numpy()
    labels = prediction["labels"].detach().to(torch.int64).cpu()[keep].numpy()

    masks_tensor = prediction.get("masks")
    masks: np.ndarray | None = None
    if masks_tensor is not None:
        masks = masks_tensor.detach().to(torch.float32).cpu()[keep].numpy()
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks.squeeze(1)
        masks = masks > 0.5

    return boxes, kept_scores, labels, masks


def score_dir_name(threshold: float) -> str:
    value = f"{threshold:.6f}".rstrip("0").rstrip(".")
    return f"confusion_matrix_score_{value.replace('.', '_')}"


def resolve_prediction_thresholds(args: argparse.Namespace) -> tuple[float, float | None, float]:
    prediction_threshold = 0.5 if args.threshold is None else args.threshold
    confusion_threshold = args.confusion_score_threshold if args.build_confusion_matrix else None
    capture_threshold = prediction_threshold
    if confusion_threshold is not None:
        # 混同行列を 0.4 で作るため、保存用 JSONL には 0.4 まで残す。
        # そうしないと 0.5 未満の候補が先に捨てられて後から再集計できない。
        capture_threshold = min(prediction_threshold, confusion_threshold)
    return prediction_threshold, confusion_threshold, capture_threshold


def save_annotated_image(
    image_path: Path,
    output_path: Path,
    detections: Detections,
    label_names: dict[int, str],
) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    overlay = image.copy()
    if detections.mask is not None:
        for index, mask in enumerate(detections.mask):
            color = ((37 * (index + 1)) % 255, (91 * (index + 1)) % 255, (151 * (index + 1)) % 255)
            overlay[mask.astype(bool)] = color
        image = cv2.addWeighted(overlay, 0.35, image, 0.65, 0.0)

    confidences = detections.confidence if detections.confidence is not None else np.zeros((len(detections),))
    class_ids = detections.class_id if detections.class_id is not None else np.zeros((len(detections),), dtype=int)
    for box, score, label in zip(detections.xyxy, confidences, class_ids, strict=True):
        x1, y1, x2, y2 = [int(round(value)) for value in box]
        label_name = label_names.get(int(label), str(int(label)))
        cv2.rectangle(image, (x1, y1), (x2, y2), color=(0, 220, 0), thickness=2)
        cv2.putText(
            image,
            f"{label_name} {float(score):.2f}",
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 0),
            1,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def percentile(sorted_values: list[float], ratio: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, int(round((len(sorted_values) - 1) * ratio))))
    return sorted_values[index]


def run_official_evaluator(
    args: argparse.Namespace,
    model: Any,
    train_config: Any,
    module: Any,
    datamodule: Any,
    trainer: Any,
) -> dict[str, Any]:
    prediction_threshold, confusion_threshold, capture_threshold = resolve_prediction_thresholds(args)

    if args.split == "val":
        datamodule.setup("validate")
        dataloader = datamodule.val_dataloader()
        metrics = trainer.validate(module, dataloaders=dataloader)[0]
        dataset = datamodule._dataset_val
        split_stage = "validate"
    else:
        datamodule.setup("test")
        dataloader = datamodule.test_dataloader()
        metrics = trainer.test(module, dataloaders=dataloader)[0]
        dataset = datamodule._dataset_test
        split_stage = "test"

    if dataset is None:
        raise RuntimeError("Dataset was not initialized.")

    summary = {
        "dataset_dir": str(args.dataset_dir),
        "split": args.split,
        "evaluation_stage": split_stage,
        "weights": str(args.weights),
        "model_size": args.model_size,
        "resolution": int(model.model_config.resolution),
        "batch_size": train_config.batch_size,
        "num_workers": train_config.num_workers,
        "prediction_threshold": prediction_threshold,
        "confusion_score_threshold": confusion_threshold,
        "prediction_capture_threshold": capture_threshold,
        "selection": "per_query_argmax",
        "num_images": len(dataset),
        "official_metrics": sanitize_metrics(metrics),
    }
    return summary


def main() -> int:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.weights}")

    split_dir = resolve_split_dir(args.dataset_dir, args.split)
    annotation_path = split_dir / "_annotations.coco.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, train_config, module, datamodule, trainer = build_eval_stack(args)
    metrics_summary = run_official_evaluator(args, model, train_config, module, datamodule, trainer)

    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = sorted(annotation["images"], key=lambda item: int(item["id"]))
    label_to_category, label_names, category_names = build_label_maps(annotation)

    effective_prediction_threshold = float(metrics_summary["prediction_threshold"])
    effective_confusion_threshold = metrics_summary["confusion_score_threshold"]
    capture_threshold = float(metrics_summary["prediction_capture_threshold"])
    effective_batch_size = train_config.batch_size
    effective_dtype = "float32" if args.dtype is None else args.dtype
    optimize_for_inference = True if args.optimize is None else args.optimize

    if args.device is not None:
        model.model.device = torch.device(args.device)

    resolution = int(model.model_config.resolution)
    shape = (resolution, resolution)
    dtype = getattr(torch, effective_dtype)
    if optimize_for_inference:
        model.optimize_for_inference(batch_size=effective_batch_size, dtype=dtype)

    predictions_path = args.output_dir / "predictions.jsonl"
    predictions_path.write_text("", encoding="utf-8")

    annotated_dir = args.output_dir / "annotated"
    if args.save_annotated:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    batches = chunked(images, max(1, effective_batch_size))
    latencies_ms: list[float] = []
    all_latencies_ms: list[float] = []
    total_detections = 0

    with predictions_path.open("a", encoding="utf-8") as handle:
        for batch_index, image_batch in enumerate(batches):
            pil_images: list[Image.Image] = []
            for item in image_batch:
                image_path = split_dir / str(item["file_name"])
                with Image.open(image_path) as image:
                    pil_images.append(image.convert("RGB").copy())

            sync()
            start = time.perf_counter()
            predictions = model.predict(
                pil_images,
                threshold=capture_threshold,
                shape=shape,
                include_source_image=False,
            )
            sync()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            per_image_latency = elapsed_ms / len(image_batch)
            all_latencies_ms.extend([per_image_latency] * len(image_batch))
            if batch_index >= args.warmup_batches:
                latencies_ms.extend([per_image_latency] * len(image_batch))

            if isinstance(predictions, Detections):
                prediction_list = [predictions]
            else:
                prediction_list = list(predictions)

            if len(prediction_list) != len(image_batch):
                raise RuntimeError(f"Prediction batch mismatch: {len(prediction_list)} != {len(image_batch)}")

            for image_info, detections in zip(image_batch, prediction_list, strict=True):
                # 選択は per-query argmax（install_argmax_selection）で既に1クエリ1ラベル化されており、
                # 重複検出は発生しない。ここでの追加の重複除去は不要。
                image_id = int(image_info["id"])
                image_path = split_dir / str(image_info["file_name"])
                confidences = detections.confidence if detections.confidence is not None else np.zeros((len(detections),))
                class_ids = detections.class_id if detections.class_id is not None else np.zeros(
                    (len(detections),), dtype=int
                )
                masks = detections.mask

                records: list[dict[str, Any]] = []
                for index, (box, score, label_id) in enumerate(
                    zip(detections.xyxy, confidences, class_ids, strict=True)
                ):
                    category_id = int(label_to_category.get(int(label_id), int(label_id)))
                    detection: dict[str, Any] = {
                        "label_id": int(label_id),
                        "category_id": category_id,
                        "class_name": label_names.get(int(label_id), category_names.get(category_id, str(label_id))),
                        "score": float(score),
                        "bbox_xyxy": [float(value) for value in box.tolist()],
                    }
                    if masks is not None:
                        detection["segmentation"] = encode_mask(masks[index].astype(np.uint8))
                    records.append(detection)

                total_detections += len(records)
                handle.write(
                    json.dumps(
                        {
                            "image_id": image_id,
                            "image_path": str(image_path),
                            "file_name": str(image_info["file_name"]),
                            "detections": records,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                if args.save_annotated:
                    save_annotated_image(
                        image_path=image_path,
                        output_path=annotated_dir / Path(str(image_info["file_name"])).name,
                        detections=detections,
                        label_names=label_names,
                    )

    if not latencies_ms:
        latencies_ms = list(all_latencies_ms)
    sorted_latencies = sorted(latencies_ms)
    latency_summary = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "optimized_for_inference": optimize_for_inference,
        "dtype": effective_dtype,
        "batch_size": effective_batch_size,
        "resolution": resolution,
        "prediction_threshold": effective_prediction_threshold,
        "confusion_score_threshold": effective_confusion_threshold,
        "prediction_capture_threshold": capture_threshold,
        "num_images": len(images),
        "num_saved_detections": total_detections,
        "warmup_batches": args.warmup_batches,
        "mean_latency_ms": statistics.fmean(latencies_ms) if latencies_ms else 0.0,
        "median_latency_ms": statistics.median(latencies_ms) if latencies_ms else 0.0,
        "p95_latency_ms": percentile(sorted_latencies, 0.95),
        "min_latency_ms": min(latencies_ms) if latencies_ms else 0.0,
        "max_latency_ms": max(latencies_ms) if latencies_ms else 0.0,
        "fps": (1000.0 / statistics.fmean(latencies_ms)) if latencies_ms else 0.0,
        "note": "Latency uses official model.predict() and includes official postprocess. Warmup batches excluded.",
    }
    (args.output_dir / "latency.json").write_text(
        json.dumps(latency_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.build_confusion_matrix:
        confusion_dir = args.output_dir / score_dir_name(float(effective_confusion_threshold))
        subprocess.run(
            [
                sys.executable,
                "scripts/build_confusion_matrix.py",
                "--annotation",
                str(annotation_path),
                "--predictions",
                str(predictions_path),
                "--output-dir",
                str(confusion_dir),
                "--iou-threshold",
                str(args.iou_threshold),
                "--score-threshold",
                str(effective_confusion_threshold),
            ],
            check=True,
        )
        summary_path = confusion_dir / "confusion_matrix_summary.json"
        if summary_path.exists():
            print(summary_path.read_text(encoding="utf-8"))

    metrics_summary["num_saved_detections"] = total_detections
    metrics_summary["predictions_jsonl"] = str(predictions_path)
    metrics_summary["latency_json"] = str(args.output_dir / "latency.json")
    if args.save_annotated:
        metrics_summary["annotated_dir"] = str(annotated_dir)

    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics_summary, indent=2, ensure_ascii=False))
    print(json.dumps(latency_summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
