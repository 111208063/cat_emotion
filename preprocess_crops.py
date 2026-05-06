"""
preprocess_crops.py
===================
用 YOLOv8 將訓練資料集中的貓咪區域裁切出來，
產生新的「對齊推論管線」的訓練資料集。

【為什麼要做這一步？】
  訓練/推論分佈對齊（Domain Alignment）：
    - 原始訓練：640x640 完整圖片 → 分類器
    - 原始推論：YOLO 裁切的貓咪小圖 → 分類器  ← 分佈不一致！
    - 改善後  ：YOLO 裁切的貓咪小圖 → 分類器  ← 訓練推論完全一致 ✓

【輸出目錄結構】
  Cat Emotions.v1i.multiclass_cropped/
  ├── train/
  │   ├── _classes.csv      ← 過濾後的標籤（只保留成功裁切的圖片）
  │   ├── crop_0001.jpg
  │   └── ...
  ├── valid/
  │   ├── _classes.csv
  │   └── ...
  └── test/
      ├── _classes.csv
      └── ...

【執行方式】
  python preprocess_crops.py
  python preprocess_crops.py --data_dir "./Cat Emotions.v1i.multiclass" --output_dir "./Cat Emotions.v1i.multiclass_cropped"
  python preprocess_crops.py --conf 0.30 --padding 0.15  # 降低門檻，增加 padding

【策略說明】
  - YOLO 有偵測到貓：裁切最大信心度的貓咪框（加 padding 保留更多脈絡）
  - YOLO 沒偵測到貓：使用整張圖作為 fallback（確保不丟失訓練樣本）
  - 每張圖只保留信心度最高的一隻貓（multi-cat 取最大者）
"""

import os
import csv
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────────────────────
# 預設設定
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_DATA_DIR   = "./Cat Emotions.v1i.multiclass"
DEFAULT_OUTPUT_DIR = "./Cat Emotions.v1i.multiclass_cropped"
DEFAULT_YOLO_MODEL = "yolov8n.pt"
DEFAULT_CONF       = 0.30       # YOLO 信心度門檻（低一點避免漏偵測）
DEFAULT_PADDING    = 0.15       # 邊框 padding 比例（保留更多脈絡資訊）
COCO_CAT_CLASS_ID  = 15         # COCO cat class（0-indexed）
SPLITS             = ["train", "valid", "test"]


def crop_cat_region(
    image: np.ndarray,
    yolo: YOLO,
    conf: float = 0.30,
    padding: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """
    使用 YOLO 從影像中裁切貓咪區域。

    Args:
        image   : OpenCV BGR 影像
        yolo    : 已載入的 YOLO 模型
        conf    : 偵測信心度門檻
        padding : BBox 外擴比例（0.15 = 邊框外各擴 15%）

    Returns:
        (裁切後的影像, 是否成功偵測到貓)
        若沒有偵測到貓，回傳原始影像與 False（fallback）
    """
    h, w = image.shape[:2]

    results = yolo.predict(image, classes=[COCO_CAT_CLASS_ID], conf=conf, verbose=False)

    if not results or len(results[0].boxes) == 0:
        # 沒有偵測到貓，使用整張圖作為 fallback
        return image, False

    boxes = results[0].boxes

    # 取信心度最高的貓咪 BBox
    best_idx = boxes.conf.argmax().item()
    x1, y1, x2, y2 = map(int, boxes.xyxy[best_idx].cpu().numpy())

    # 加上 padding（讓模型看到更多脈絡，類似耳朵、鬍鬚等）
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(bw * padding)
    pad_y = int(bh * padding)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    crop = image[y1:y2, x1:x2]
    return crop, True


def process_split(
    split_dir: str,
    output_dir: str,
    yolo: YOLO,
    conf: float,
    padding: float,
):
    """
    處理單一 split（train/valid/test）。

    Args:
        split_dir  : 原始 split 目錄
        output_dir : 輸出目錄
        yolo       : YOLO 模型
        conf       : 偵測信心度門檻
        padding    : BBox padding 比例
    """
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(split_dir, "_classes.csv")
    if not os.path.isfile(csv_path):
        print(f"  [跳過] 找不到 {csv_path}")
        return

    # 解析 CSV 標籤
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    # 準備輸出 CSV（標頭不變）
    out_csv_rows = [header]

    total        = len(rows)
    success_yolo = 0
    fallback     = 0
    saved        = 0

    for i, row in enumerate(rows, 1):
        filename = row[0].strip()
        img_path = os.path.join(split_dir, filename)

        if not os.path.isfile(img_path):
            continue

        # 讀取影像
        image = cv2.imread(img_path)
        if image is None:
            print(f"  [警告] 無法讀取：{filename}")
            continue

        # YOLO 裁切
        crop, detected = crop_cat_region(image, yolo, conf=conf, padding=padding)

        if detected:
            success_yolo += 1
        else:
            fallback += 1

        # 儲存裁切後的圖片（檔名加 crop_ 前綴）
        out_filename = f"crop_{i:05d}_{filename}"
        out_path = os.path.join(output_dir, out_filename)
        cv2.imwrite(out_path, crop)

        # 更新 CSV（用新檔名，保留原始標籤）
        new_row = [out_filename] + row[1:]
        out_csv_rows.append(new_row)
        saved += 1

        # 進度顯示
        if i % 50 == 0 or i == total:
            print(
                f"  [{i:4d}/{total}] YOLO成功={success_yolo}, "
                f"Fallback={fallback}, 已儲存={saved}"
            )

    # 寫入輸出 CSV
    out_csv_path = os.path.join(output_dir, "_classes.csv")
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(out_csv_rows)

    print(f"\n  --- 結果摘要 ---")
    print(f"  YOLO 成功裁切：{success_yolo}/{total} ({success_yolo/total:.1%})")
    print(f"  Fallback（用整張圖）：{fallback}")
    print(f"  已儲存樣本：{saved}")
    print(f"  輸出目錄：{output_dir}\n")


def main(args):
    # ── 載入 YOLO ──────────────────────────────────────────────────────
    print(f"[INFO] 載入 YOLO 模型：{args.yolo}")
    yolo = YOLO(args.yolo)

    # 選 GPU（加速裁切）
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 使用裝置：{device}")

    print(f"[INFO] 信心度門檻：{args.conf}，Padding：{args.padding}")
    print(f"[INFO] 輸入：{args.data_dir}")
    print(f"[INFO] 輸出：{args.output_dir}\n")

    # ── 處理各 split ─────────────────────────────────────────────────
    for split in SPLITS:
        split_input  = os.path.join(args.data_dir, split)
        split_output = os.path.join(args.output_dir, split)

        if not os.path.isdir(split_input):
            print(f"[跳過] {split} 目錄不存在")
            continue

        print(f"{'='*55}")
        print(f"  處理 {split}...")
        print(f"{'='*55}")

        process_split(
            split_dir=split_input,
            output_dir=split_output,
            yolo=yolo,
            conf=args.conf,
            padding=args.padding,
        )

    print(f"{'='*55}")
    print(f"  全部完成！")
    print(f"  接下來執行訓練：")
    print(f"  python train_classifier.py --data_dir \"{args.output_dir}\"")
    print(f"{'='*55}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="用 YOLO 預先裁切貓咪訓練資料，提升訓練/推論分佈一致性"
    )
    parser.add_argument("--data_dir",   type=str, default=DEFAULT_DATA_DIR,
                        help="原始資料集根目錄")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
                        help="裁切後資料集輸出目錄")
    parser.add_argument("--yolo",       type=str, default=DEFAULT_YOLO_MODEL,
                        help="YOLO 模型路徑（預設 yolov8n.pt）")
    parser.add_argument("--conf",       type=float, default=DEFAULT_CONF,
                        help="YOLO 偵測信心度門檻（預設 0.30）")
    parser.add_argument("--padding",    type=float, default=DEFAULT_PADDING,
                        help="BBox padding 比例，保留更多脈絡（預設 0.15）")
    args = parser.parse_args()
    main(args)
