#!/usr/bin/env python3
# どこで: eval_letterbox.py（フェーズ1: 再学習なしで letterbox 推論の精度を計測）
# 何を: 縦長画像を「アス比保持＋黒パディング」で res×res に letterbox し、
#       model.predict で推論 → 出力(箱/マスク)を元画像座標へ逆変換 → 予測JSONL + 混同行列。
# なぜ: 学習はアス比保持だが推論(predict)は正方形ストレッチで歪んでいた。letterbox に揃えると
#       学習時の物体形状に一致するため、再学習なしでも精度改善が期待できる（黒コンベア=黒パディングと相性良）。
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
import cv2
import torch
from PIL import Image

sys.path.insert(0, "/home/takumi_shoda/DL-experiment-template")
from infer_official import (
    MODEL_CLASSES, infer_resolution_from_checkpoint, apply_resolution_override,
    install_argmax_selection, build_label_maps, encode_mask, resolve_split_dir,
)
from supervision import Detections


def letterbox(pil: Image.Image, res: int):
    """アス比保持で res×res に収め、余白を黒(0)で埋める。逆変換パラメータも返す。"""
    W, H = pil.size
    scale = res / max(W, H)
    new_w, new_h = round(W * scale), round(H * scale)
    resized = pil.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (res, res), (0, 0, 0))  # 黒＝コンベア背景と同系
    pad_x, pad_y = (res - new_w) // 2, (res - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, dict(scale=scale, pad_x=pad_x, pad_y=pad_y, new_w=new_w, new_h=new_h, W=W, H=H)


def unletterbox_box(box, p):
    x1, y1, x2, y2 = box
    ux1 = np.clip((x1 - p["pad_x"]) / p["scale"], 0, p["W"])
    uy1 = np.clip((y1 - p["pad_y"]) / p["scale"], 0, p["H"])
    ux2 = np.clip((x2 - p["pad_x"]) / p["scale"], 0, p["W"])
    uy2 = np.clip((y2 - p["pad_y"]) / p["scale"], 0, p["H"])
    return [float(ux1), float(uy1), float(ux2), float(uy2)]


def unletterbox_mask(mask, p):
    """res×res のマスクから、パディングを除いた有効領域を切り出し元画像サイズへ戻す。"""
    m = mask[p["pad_y"]:p["pad_y"] + p["new_h"], p["pad_x"]:p["pad_x"] + p["new_w"]]
    return cv2.resize(m.astype(np.uint8), (p["W"], p["H"]), interpolation=cv2.INTER_NEAREST)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=Path("data"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--model-size", default="large")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.4)  # capture 閾値（混同行列は0.4で集計）
    ap.add_argument("--confusion-score-threshold", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=0)  # デバッグ用に枚数制限
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    res = infer_resolution_from_checkpoint(args.weights)
    patch = MODEL_CLASSES[args.model_size]._model_config_class().patch_size
    model = MODEL_CLASSES[args.model_size](
        pretrain_weights=str(args.weights), resolution=res, positional_encoding_size=res // patch)
    apply_resolution_override(model, res)
    install_argmax_selection(model)  # 選択は per-query argmax（重複なし）

    split_dir = resolve_split_dir(args.dataset_dir, args.split)
    ann = json.loads((split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    label_to_category, label_names, category_names = build_label_maps(ann)
    images = sorted(ann["images"], key=lambda x: int(x["id"]))
    if args.limit:
        images = images[:args.limit]

    pred_path = args.output_dir / "predictions.jsonl"
    total = 0
    with pred_path.open("w", encoding="utf-8") as f:
        for info in images:
            pil = Image.open(split_dir / str(info["file_name"])).convert("RGB")
            lb, p = letterbox(pil, res)
            det = model.predict([lb], threshold=args.threshold, shape=(res, res), include_source_image=False)
            det = det[0] if not isinstance(det, Detections) else det
            conf = det.confidence if det.confidence is not None else np.zeros((len(det),))
            cls = det.class_id if det.class_id is not None else np.zeros((len(det),), dtype=int)
            masks = det.mask
            recs = []
            for i, (box, sc, lid) in enumerate(zip(det.xyxy, conf, cls, strict=True)):
                cid = int(label_to_category.get(int(lid), int(lid)))
                rec = {
                    "label_id": int(lid), "category_id": cid,
                    "class_name": label_names.get(int(lid), category_names.get(cid, str(lid))),
                    "score": float(sc), "bbox_xyxy": unletterbox_box(box.tolist(), p),
                }
                if masks is not None:
                    rec["segmentation"] = encode_mask(unletterbox_mask(masks[i], p))
                recs.append(rec)
            total += len(recs)
            f.write(json.dumps({"image_id": int(info["id"]), "image_path": str(split_dir / str(info["file_name"])),
                                "file_name": str(info["file_name"]), "detections": recs}, ensure_ascii=False) + "\n")
    print(f"予測完了: {len(images)}枚 / 検出 {total}件 / resolution {res}")

    # 混同行列
    cm_dir = args.output_dir / "confusion_matrix_score_0_4"
    subprocess.run([
        "uv", "run", "python", "scripts/build_confusion_matrix.py",
        "--annotation", str(split_dir / "_annotations.coco.json"),
        "--predictions", str(pred_path), "--output-dir", str(cm_dir),
        "--score-threshold", str(args.confusion_score_threshold), "--iou-threshold", "0.5",
    ], check=True)
    print("混同行列:", cm_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
