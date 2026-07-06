#!/usr/bin/env python3
"""Export a fine-tuned RF-DETR checkpoint to ONNX and optionally build TensorRT.

Where:
  export_tensorrt.py
What:
  Uses the official `model.export(...)` API to write ONNX, then calls
  `trtexec` with official-like flags to build an FP16 engine.
Why:
  Latency benchmarking should use the same family of artifacts that Roboflow's
  published benchmark flow uses, while keeping training and evaluation
  unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from rfdetr import (
    RFDETRSeg2XLarge,
    RFDETRSegLarge,
    RFDETRSegMedium,
    RFDETRSegNano,
    RFDETRSegSmall,
    RFDETRSegXLarge,
)

from tensorrt_common import (
    build_trtexec_flags,
    resolve_trtexec_bin,
    run_trtexec,
    trtexec_supports_flag,
    write_json,
)


MODEL_CLASSES = {
    "nano": RFDETRSegNano,
    "small": RFDETRSegSmall,
    "medium": RFDETRSegMedium,
    "large": RFDETRSegLarge,
    "xlarge": RFDETRSegXLarge,
    "2xlarge": RFDETRSeg2XLarge,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-size", choices=sorted(MODEL_CLASSES), default="nano")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--opset-version", type=int, default=17)
    parser.add_argument("--trtexec-bin")
    parser.add_argument("--workspace-mib", type=int, default=4096)
    parser.add_argument("--warmup-ms", type=int, default=500)
    parser.add_argument("--avg-runs", type=int, default=1000)
    parser.add_argument("--duration-s", type=int, default=10)
    parser.add_argument("--build-engine", dest="build_engine", action="store_true")
    parser.add_argument("--no-build-engine", dest="build_engine", action="store_false")
    parser.set_defaults(build_engine=True)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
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
    # 解像度で学習した場合でも export の解像度を学習と自動一致させられる。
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


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 学習時解像度をチェックポイントから復元し、その解像度で位置エンコーディング(PE)を
    # ネイティブに構築する。モデルを既定解像度で構築してしまうと、export 時に DINOv2 が
    # PE を antialias 付き bicubic で補間し、ONNX(opset<=17) が出力できず失敗する。
    # resolution と positional_encoding_size を揃えて構築すれば補間が起きず、学習済み PE も
    # そのまま使える。（Seg モデルは PE = resolution // patch_size の関係で pe_size を導ける。）
    resolution = infer_resolution_from_checkpoint(args.weights)
    if resolution is not None:
        patch_size = MODEL_CLASSES[args.model_size]._model_config_class().patch_size
        model = MODEL_CLASSES[args.model_size](
            pretrain_weights=str(args.weights),
            resolution=resolution,
            positional_encoding_size=resolution // patch_size,
        )
    else:
        model = MODEL_CLASSES[args.model_size](pretrain_weights=str(args.weights))
        resolution = int(getattr(model.model, "resolution", model.model_config.resolution))

    onnx_path = model.export(
        output_dir=str(args.output_dir),
        shape=(resolution, resolution),
        batch_size=args.batch_size,
        opset_version=args.opset_version,
        verbose=args.verbose,
        format="onnx",
    )

    metadata = {
        "weights": str(args.weights),
        "model_size": args.model_size,
        "resolution": resolution,
        "batch_size": args.batch_size,
        "opset_version": args.opset_version,
        "onnx_path": str(onnx_path),
        "engine_requested": args.build_engine,
    }
    write_json(args.output_dir / "export_metadata.json", metadata)

    if not args.build_engine:
        print(f"ONNX export complete: {onnx_path}")
        return 0

    if args.dry_run:
        trtexec_bin = args.trtexec_bin or os.environ.get("TRTEXEC_BIN") or "trtexec"
    else:
        trtexec_bin = resolve_trtexec_bin(args.trtexec_bin)
    engine_path = onnx_path.with_suffix(".engine")
    fp16_supported = True
    if not args.dry_run:
        fp16_supported = trtexec_supports_flag(trtexec_bin, "--fp16")

    if not fp16_supported:
        print("Warning: this trtexec build does not support --fp16. Building without explicit FP16 flag.")

    command = [
        trtexec_bin,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        *build_trtexec_flags(
            workspace_mib=args.workspace_mib,
            fp16=fp16_supported,
            use_cuda_graph=True,
            use_spin_wait=True,
            warmup_ms=args.warmup_ms,
            avg_runs=args.avg_runs,
            duration_s=args.duration_s,
            verbose=args.verbose,
            no_data_transfers=False,
        ),
    ]
    stats = run_trtexec(command, args.output_dir / "trtexec_build.log", args.dry_run)
    if args.dry_run:
        # The benchmark wrapper expects a tangible engine path. During dry-run we
        # create a placeholder so the shell pipeline can still be validated.
        engine_path.write_text("dry-run placeholder", encoding="utf-8")
    stats["engine_path"] = str(engine_path)
    stats["onnx_path"] = str(onnx_path)
    stats["fp16_requested"] = True
    stats["fp16_flag_supported"] = fp16_supported
    write_json(args.output_dir / "engine_build.json", stats)
    print(f"TensorRT engine build complete: {engine_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
