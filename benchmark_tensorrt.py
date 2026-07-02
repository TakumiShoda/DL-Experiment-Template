#!/usr/bin/env python3
"""Benchmark a TensorRT engine with official-like trtexec settings.

Where:
  benchmark_tensorrt.py
What:
  Runs `trtexec --loadEngine=...` and stores the parsed latency summary as JSON.
Why:
  This isolates model-forward latency from the PyTorch evaluation stack and
  from complex prediction postprocessing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from tensorrt_common import build_trtexec_flags, resolve_trtexec_bin, run_trtexec, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trtexec-bin")
    parser.add_argument("--workspace-mib", type=int, default=4096)
    parser.add_argument("--warmup-ms", type=int, default=500)
    parser.add_argument("--avg-runs", type=int, default=1000)
    parser.add_argument("--duration-s", type=int, default=10)
    parser.add_argument("--no-data-transfers", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.engine.exists():
        raise FileNotFoundError(f"TensorRT engine not found: {args.engine}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        trtexec_bin = args.trtexec_bin or os.environ.get("TRTEXEC_BIN") or "trtexec"
    else:
        trtexec_bin = resolve_trtexec_bin(args.trtexec_bin)
    command = [
        trtexec_bin,
        f"--loadEngine={args.engine}",
        *build_trtexec_flags(
            workspace_mib=args.workspace_mib,
            fp16=False,
            use_cuda_graph=True,
            use_spin_wait=True,
            warmup_ms=args.warmup_ms,
            avg_runs=args.avg_runs,
            duration_s=args.duration_s,
            verbose=args.verbose,
            no_data_transfers=args.no_data_transfers,
        ),
    ]
    stats = run_trtexec(command, args.output_dir / "trtexec_benchmark.log", args.dry_run)
    stats["engine_path"] = str(args.engine)
    stats["note"] = (
        "Latency comes from TensorRT engine execution only. "
        "PyTorch validation, RF-DETR predict postprocess, and confusion-matrix work are separate."
    )
    write_json(args.output_dir / "latency_tensorrt.json", stats)
    print(f"TensorRT benchmark complete: {args.output_dir / 'latency_tensorrt.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
