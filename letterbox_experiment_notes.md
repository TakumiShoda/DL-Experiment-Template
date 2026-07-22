# letterbox 前処理の実験メモ（結論：不採用）

- 作成日: 2026-07-15
- 対象: RF-DETR-Seg large @960（8クラス, test 524枚）
- 目的: 縦長画像(2048×3072, アス比0.67)を正方形に潰す歪みを、letterbox（アス比保持＋黒パディング）で解消したら精度が上がるか検証。

## 前提の訂正（重要）

当初「学習=アス比保持 / 推論=square で不整合」と考えたが、これは誤り。
実際はこのデータは Roboflow 形式・`square_resize_div_64=True` で、**学習・評価・推論すべて square-stretch（正方形に引き伸ばし）で既に一致**していた。
（使われる関数は `make_coco_transforms_square_div_64`。`make_coco_transforms`（アス比保持）は不使用。）

→ よって letterbox は「不整合の修正」ではなく「**アス比保持 vs 引き伸ばし、どちらが良いか**」の実験。

## 実験方法（学習・推論を letterbox で統一）

- 学習: `make_coco_transforms_square_div_64` を実行時に letterbox 版へ差し替え（LongestMaxSize＋PadIfNeeded, 固定res×res, 黒パディング, マスク無し）。ライブラリ非改変。
- 推論: `eval_letterbox.py`（letterbox前処理→per-query argmax→元座標へ逆変換→混同行列）。
- 選択は両方 per-query argmax（NMS不使用）。前処理も選択も完全に揃えて比較。

## 結果（square-stretch vs letterbox, 同条件）

| 指標 | square-stretch | letterbox | 差 |
|---|---:|---:|:--:|
| class-agnostic precision（位置＋重複） | 99.4% | 99.5% | ほぼ同 |
| recall | 99.3% | 99.3% | 同 |
| 既知クラス micro precision（bg/unknown/B系除外） | **92.1%** | 89.7% | **−2.4** |
| シリーズ集約 precision 5000系 | 85.2% | 83.1% | −2.1 |
| シリーズ集約 precision 6000系 | 84.3% | 82.8% | −1.5 |
| 6000_A↔B 相互混同 | 176 | 215 | +39（悪化） |

## 結論：letterbox は不採用（square-stretch が優位）

- 位置検出（class-agnostic）はほぼ同じだが、**分類精度は letterbox で低下**。本丸の 6000 A/B 混同も増加。
- 理由（推定）: letterbox はパディングで**実効解像度が下がる**（縦長画像→640×960＋左右黒帯）。square-stretch は歪むが**物体が全画素を使える**。A/B判別は細部勝負のため、実効解像度が高い square-stretch が有利。

## 残す資産（再現用）

- `letterbox_transforms.py`: make_coco_transforms(_square_div_64) を letterbox 版へ差し替える実行時パッチ。
- `train_official.py --letterbox`: 学習を letterbox 化するフラグ。
- `eval_letterbox.py`: letterbox 推論＋逆変換＋混同行列。
- `run_l.sh / run_2xl.sh` の `LETTERBOX`（**既定0=OFF**）: `LETTERBOX=1` で letterbox 学習・評価を再現。

## 推奨

- **既定は square-stretch のまま**（現行 large: 既知micro 92.1%）。letterbox はスイッチとして残すが常用しない。
- 精度の本命は引き続き **6000 A/B のデータ・判別ポイント**（モデル/前処理では頭打ち）。
