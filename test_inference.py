"""
test_inference.py
=================
用 test 集的真實圖片驗證推論模組是否正常運作。
不需要 WebCam，直接讀取 test/ 目錄的圖片進行測試。

執行：
  python test_inference.py
  python test_inference.py --n 5   # 測試 5 張圖
"""

import os
import argparse
import glob
import cv2

from inference_engine import CatEmotionDetector

TEST_DIR = "./Cat Emotions.v1i.multiclass/test"


def main(args):
    # 初始化偵測器
    detector = CatEmotionDetector(
        yolo_model_path="yolov8n.pt",
        emotion_model_path="best_emotion_model.pth",
        class_names_path="class_names.txt",
    )

    # 取得 test 集圖片（排除 _classes.csv）
    images = sorted(glob.glob(os.path.join(TEST_DIR, "*.jpg")))[:args.n]
    if not images:
        print(f"[ERROR] 找不到測試圖片：{TEST_DIR}")
        return

    print(f"\n共測試 {len(images)} 張圖片：")
    print("=" * 60)

    for img_path in images:
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        _, detections = detector.process_frame(frame)

        if detections:
            for d in detections:
                print(
                    f"  {os.path.basename(img_path):<50} "
                    f"情緒: {d['emotion']:<30} "
                    f"信心: {d['confidence']:.0%}"
                )
        else:
            print(f"  {os.path.basename(img_path):<50} [未偵測到貓咪]")

    print("=" * 60)
    print("測試完成！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="測試圖片數量（預設 10）")
    args = parser.parse_args()
    main(args)
