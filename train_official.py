#!/usr/bin/env python3
"""Train RF-DETR with the official high-level API used in the Roboflow notebook.

Where:
  train_official.py
What:
  Wraps `RFDETRSeg*.train(...)` with a small CLI so the official notebook flow
  can be reused against the local `data/` dataset.
Why:
  This keeps the training path close to the upstream notebook while still being
  repeatable from the repository root.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from rfdetr import (
    RFDETRSeg2XLarge,
    RFDETRSegLarge,
    RFDETRSegMedium,
    RFDETRSegNano,
    RFDETRSegSmall,
    RFDETRSegXLarge,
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
    parser.add_argument("--dataset-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-size", choices=sorted(MODEL_CLASSES), default="nano")
    # Leave official train defaults intact unless the caller explicitly
    # overrides them on the CLI.
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum-steps", type=int)
    parser.add_argument("--resolution", type=int, help="Override the model resolution used by official .train().")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device")
    parser.add_argument("--progress-bar", choices=("tqdm", "rich", "none"))
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lr-encoder", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--warmup-epochs", type=float)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--early-stopping", dest="early_stopping", action="store_true")
    parser.add_argument("--no-early-stopping", dest="early_stopping", action="store_false")
    parser.set_defaults(early_stopping=None)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--use-ema", dest="use_ema", action="store_true")
    parser.add_argument("--no-use-ema", dest="use_ema", action="store_false")
    parser.set_defaults(use_ema=None)
    parser.add_argument("--resume", type=Path)
    # letterbox（アス比保持＋黒パディング）で学習する。既定は公式の square-stretch のまま。
    # 縦長画像の歪みを避けたい実験用。ON時は学習/val/test 全経路が letterbox になる。
    parser.add_argument("--letterbox", action="store_true")
    return parser.parse_args()


def ensure_official_layout(dataset_dir: Path) -> None:
    required_files = [
        dataset_dir / "train" / "_annotations.coco.json",
        dataset_dir / "valid" / "_annotations.coco.json",
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Official Roboflow-style dataset layout is incomplete. Missing: " + ", ".join(missing)
        )


def resolve_output_dir(output_dir: Path | None, model_size: str) -> Path:
    # Keep explicit paths untouched so existing automation remains predictable.
    if output_dir is not None:
        return output_dir

    # Mirror the timestamped run layout used by the shell wrappers so repeated
    # official-API runs do not overwrite each other by default.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("artifacts") / f"rfdetr_seg_{model_size}_official" / timestamp


def main() -> int:
    args = parse_args()
    ensure_official_layout(args.dataset_dir)
    args.output_dir = resolve_output_dir(args.output_dir, args.model_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # letterbox学習: モデル構築・学習の前に前処理を差し替える（ライブラリ非改変・実行時パッチ）。
    # データは Roboflow形式・square_resize_div_64=True で make_coco_transforms_square_div_64 が
    # 使われるため、そこを letterbox 版に差し替える（install_letterbox_transforms が対応）。
    if args.letterbox:
        from letterbox_transforms import install_letterbox_transforms
        install_letterbox_transforms()
        print("[letterbox] 前処理をアス比保持＋黒パディング(固定res×res)に差し替えました。")

    model = MODEL_CLASSES[args.model_size]()
    train_kwargs: dict[str, object] = {
        "dataset_dir": str(args.dataset_dir),
        "output_dir": str(args.output_dir),
    }

    if args.epochs is not None:
        train_kwargs["epochs"] = args.epochs
    if args.batch_size is not None:
        train_kwargs["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        train_kwargs["grad_accum_steps"] = args.grad_accum_steps
    if args.num_workers is not None:
        train_kwargs["num_workers"] = args.num_workers
    if args.device is not None:
        train_kwargs["device"] = args.device
    if args.progress_bar is not None:
        train_kwargs["progress_bar"] = None if args.progress_bar == "none" else args.progress_bar

    # Keep this wrapper thin: only pass optional kwargs when the user asked for
    # them, so the upstream defaults remain in control.
    optional_args = {
        "resolution": args.resolution,
        "lr": args.lr,
        "lr_encoder": args.lr_encoder,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "eval_interval": args.eval_interval,
        "early_stopping": args.early_stopping,
        "early_stopping_patience": args.early_stopping_patience,
        "resume": str(args.resume) if args.resume else None,
    }
    for key, value in optional_args.items():
        if value is not None:
            train_kwargs[key] = value

    if args.gradient_checkpointing:
        train_kwargs["gradient_checkpointing"] = True
    if args.use_ema is not None:
        train_kwargs["use_ema"] = args.use_ema

    print("Training with official RF-DETR .train() API:")
    for key, value in train_kwargs.items():
        print(f"  {key}={value}")

    model.train(**train_kwargs)
    print(f"Training complete. Output dir: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
