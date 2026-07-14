#!/usr/bin/env python3
# どこで: bake_argmax_into_onnx.py
# 何を: 学習済みモデルのONNXに「クエリごとの argmax（実クラス1つに確定）」を焼き込む。
# なぜ: RF-DETR は後処理に sigmoid+top-k のみで、酷似クラスにより「同じ箱が複数ラベル」で
#       出る重複（パターンA）が発生する。各クエリを argmax で1ラベルに確定すれば、重複は
#       そもそも生成されない。argmax は標準ONNXオペなので TRT にそのまま焼き込める（NMSと違い）。
#
# 変換: labels [B,Q,C+1] （末尾列 = no-object）
#   → 実クラス列 [0..C-1] のみで
#       best_label [B,Q] = argmax(logits[...,:C], axis=2)
#       best_score [B,Q] = max(sigmoid(logits[...,:C]), axis=2)
#   出力を dets / best_label / best_score / masks に差し替える。
#
# 使い方: python bake_argmax_into_onnx.py <in.onnx> <out.onnx>
from __future__ import annotations
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def bake(in_path: str, out_path: str) -> None:
    model = onnx.load(in_path)
    g = model.graph

    # labels 出力を特定（[B, Q, C+1]）
    labels_vi = next((o for o in g.output if o.name == "labels"), None)
    if labels_vi is None:
        raise ValueError("出力 'labels' が見つかりません。ONNXの出力名を確認してください。")
    dims = [d.dim_value for d in labels_vi.type.tensor_type.shape.dim]
    B, Q, Cp1 = dims[0], dims[1], dims[2]
    C = Cp1 - 1  # 実クラス数（末尾の no-object 列を除く）

    # Slice で実クラス列 [0..C-1] だけ取り出す（opset17: starts/ends/axes は入力）
    def const(name, arr):
        t = numpy_helper.from_array(np.array(arr, dtype=np.int64), name)
        g.initializer.append(t)
        return name

    starts = const("argmax_starts", [0])
    ends = const("argmax_ends", [C])
    axes = const("argmax_axes", [2])
    nodes = [
        helper.make_node("Slice", ["labels", starts, ends, axes], ["labels_real"], name="argmax_slice"),
        # argmax はロジットのままで可（sigmoid単調のため）
        helper.make_node("ArgMax", ["labels_real"], ["best_label"], name="argmax_label", axis=2, keepdims=0),
        # score は sigmoid → 実クラスの最大値
        helper.make_node("Sigmoid", ["labels_real"], ["scores_real"], name="argmax_sigmoid"),
        helper.make_node("ReduceMax", ["scores_real"], ["best_score"], name="argmax_score", axes=[2], keepdims=0),
    ]
    g.node.extend(nodes)

    # 出力を差し替え: labels を除き best_label / best_score を追加（dets/masks は維持）
    keep = [o for o in g.output if o.name != "labels"]
    del g.output[:]
    g.output.extend(keep)
    g.output.append(helper.make_tensor_value_info("best_label", TensorProto.INT64, [B, Q]))
    g.output.append(helper.make_tensor_value_info("best_score", TensorProto.FLOAT, [B, Q]))

    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    print(f"baked: {out_path}  (実クラス数 C={C}, クエリ数 Q={Q})")


if __name__ == "__main__":
    bake(sys.argv[1], sys.argv[2])
