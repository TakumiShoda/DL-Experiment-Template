#!/usr/bin/env python3
# どこで: letterbox_transforms.py（方式B: ライブラリ非改変で letterbox 前処理を注入）
# 何を: rfdetr の make_coco_transforms を「アス比保持＋黒パディングで固定 res×res」に差し替える版。
# なぜ: 学習/評価/推論を letterbox（マスク無し・固定サイズ）で統一するため。TRT入力(固定res×res・マスク無し)
#       と一致し、かつ正方形ストレッチのようなアス比歪みを避ける。黒(0)パディングは黒コンベア背景と同系。
#
# 使い方: train_official.py / infer 側で実行時に差し替える（install_letterbox_transforms を呼ぶ）:
#     import rfdetr.datasets.coco as _coco
#     _coco.make_coco_transforms = letterbox_make_coco_transforms
from __future__ import annotations
from typing import Any, Dict, List, Optional

import torch
from torchvision.transforms.v2 import Compose, ToDtype, ToImage

from rfdetr.datasets.aug_configs import AUG_CONFIG
from rfdetr.datasets.transforms import AlbumentationsWrapper, Normalize


def _letterbox_resize_wrappers(resolution: int):
    """長辺を resolution に合わせて縮小(比保持) → res×res に黒パディング(中央)。
    箱・マスクも Albumentations が同時変換する。border_mode=0=cv2.BORDER_CONSTANT, fill=0=黒。"""
    return AlbumentationsWrapper.from_config([
        {"LongestMaxSize": {"max_size": resolution}},
        {"PadIfNeeded": {
            "min_height": resolution, "min_width": resolution,
            "border_mode": 0, "fill": 0, "position": "center",
        }},
    ])


def letterbox_make_coco_transforms(
    image_set: str,
    resolution: int,
    multi_scale: bool = False,          # letterboxは固定res。スケール拡張はGPU側(on_train_batch_start)に委ねる
    expanded_scales: bool = False,
    skip_random_resize: bool = False,
    patch_size: int = 16,
    num_windows: int = 4,
    aug_config: Optional[Dict[str, Dict[str, Any]]] = None,
    gpu_postprocess: bool = False,
    keypoint_flip_pairs: Optional[List[int]] = None,
) -> Compose:
    """make_coco_transforms の letterbox 版。resize だけ letterbox に置換し、他は純正どおり。"""
    to_image = ToImage()
    to_float = ToDtype(torch.float32, scale=True)
    normalize = Normalize()
    resize_wrappers = _letterbox_resize_wrappers(resolution)

    if image_set == "train":
        cfg = aug_config if aug_config is not None else AUG_CONFIG
        pipeline = [*resize_wrappers]
        if not gpu_postprocess:
            aug_wrappers = AlbumentationsWrapper.from_config(cfg, keypoint_flip_pairs=keypoint_flip_pairs)
            pipeline += [*aug_wrappers]
        pipeline += [to_image, to_float]
        if not gpu_postprocess:
            pipeline += [normalize]
        return Compose(pipeline)

    if image_set in ("val", "test", "val_speed"):
        return Compose([*resize_wrappers, to_image, to_float, normalize])

    raise ValueError(f"unknown image_set: {image_set}")


def install_letterbox_transforms() -> None:
    """ライブラリ非改変で letterbox 前処理へ差し替える（実行時パッチ）。

    重要: このデータは Roboflow 形式・square_resize_div_64=True のため、実際に使われるのは
    ``make_coco_transforms_square_div_64``（正方形ストレッチ）。両関数を letterbox 版に差し替え、
    さらに参照を持つモジュール（yolo/o365/build経路）の名前も差し替える。
    """
    import rfdetr.datasets.coco as _coco
    # coco モジュール本体
    _coco.make_coco_transforms = letterbox_make_coco_transforms
    _coco.make_coco_transforms_square_div_64 = letterbox_make_coco_transforms  # 実際に使われる方
    # 他モジュールが from ... import で束縛済みの参照も差し替える
    for modname in ("rfdetr.datasets.yolo", "rfdetr.datasets.o365"):
        try:
            import importlib
            m = importlib.import_module(modname)
            if hasattr(m, "make_coco_transforms_square_div_64"):
                m.make_coco_transforms_square_div_64 = letterbox_make_coco_transforms
            if hasattr(m, "make_coco_transforms"):
                m.make_coco_transforms = letterbox_make_coco_transforms
        except ImportError:
            pass
