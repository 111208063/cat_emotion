"""
inference_engine.py
===================
CatEmotionDetector — 貓咪情緒即時偵測核心推論模組

【流程】
  1. YOLOv8n 偵測畫面中所有貓咪（COCO class_id=16）
  2. 裁切每隻貓咪區域 → MobileNetV3-small 情緒分類
  3. 在原圖繪製 Bounding Box 與情緒標籤
  4. 同時回傳繪製後的影像與 JSON 格式的偵測結果

【效能優化】
  - 情緒分類模型使用 torch.no_grad() + torch.inference_mode()
  - YOLO 推論時關閉 verbose，減少 I/O 開銷
  - 支援 CUDA / MPS / CPU 自動選擇
  - 批次處理多隻貓咪（一次前向傳播）
"""

import os
import time
from typing import Tuple, List, Dict, Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────────────────────
# 常數設定
# ─────────────────────────────────────────────────────────────────────────────
COCO_CAT_CLASS_ID = 15   # COCO 資料集中貓的類別 ID（0-indexed → 15，即第 16 類）
YOLO_CONF_THRESHOLD = 0.40  # YOLO 偵測信心度門檻（低於此值忽略）
EMOTION_INPUT_SIZE  = 112   # 情緒分類模型輸入大小（與訓練時一致）
FONT_SCALE          = 0.65
FONT_THICKNESS      = 2
BOX_THICKNESS       = 2

# 各情緒對應的顯示顏色（BGR）
EMOTION_COLORS = {
    "angry":                      (0,   0,   255),  # 紅色
    "attentive":                  (0,   165, 255),  # 橘色
    "relaxed":                    (0,   200, 50),   # 綠色
    "sad":                        (180, 130, 70),   # 藍棕色
    "uncomfortable":              (255, 0,   180),  # 紫色
    "no clear emotion recognizable": (200, 200, 200),  # 灰色
}
DEFAULT_BOX_COLOR = (0, 220, 255)  # 預設：黃色


# ─────────────────────────────────────────────────────────────────────────────
# 情緒分類模型載入函式
# ─────────────────────────────────────────────────────────────────────────────
def _build_emotion_model(num_classes: int) -> nn.Module:
    """
    重建 MobileNetV3-small 分類頭結構（與訓練時完全相同），
    供載入 state_dict 使用。
    """
    model = models.mobilenet_v3_small(weights=None)  # 不需預訓練權重，只要結構
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 主推論類別
# ─────────────────────────────────────────────────────────────────────────────
class CatEmotionDetector:
    """
    貓咪情緒即時偵測器。

    整合 YOLOv8 物件偵測 + MobileNetV3-small 情緒分類。

    使用範例：
        detector = CatEmotionDetector(
            yolo_model_path="yolov8n.pt",
            emotion_model_path="best_emotion_model.pth"
        )
        frame_with_boxes, results = detector.process_frame(frame)
    """

    def __init__(
        self,
        yolo_model_path: str = "yolov8n.pt",
        emotion_model_path: str = "best_emotion_model.pth",
        class_names_path: str = "class_names.txt",
        device: str = "auto",
    ):
        """
        初始化偵測器，載入 YOLO 與情緒分類模型。

        Args:
            yolo_model_path    : YOLOv8 模型路徑（.pt）
            emotion_model_path : 訓練好的情緒分類模型路徑（.pth）
            class_names_path   : 類別名稱文字檔路徑
            device             : 'auto' | 'cuda' | 'mps' | 'cpu'
        """
        # ── 選擇裝置 ────────────────────────────────────────────────────
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        print(f"[CatEmotionDetector] 推論裝置：{self.device}")

        # ── 載入 YOLO 模型 ──────────────────────────────────────────────
        print(f"[CatEmotionDetector] 載入 YOLO：{yolo_model_path}")
        self.yolo = YOLO(yolo_model_path)
        # 預熱 YOLO（讓第一幀不計入延遲）
        self.yolo.predict(
            np.zeros((640, 640, 3), dtype=np.uint8),
            verbose=False,
            conf=YOLO_CONF_THRESHOLD,
        )

        # ── 載入類別名稱 ──────────────────────────────────────────────
        if os.path.isfile(class_names_path):
            with open(class_names_path, encoding="utf-8") as f:
                self.class_names = [line.strip() for line in f if line.strip()]
        else:
            # 若找不到 class_names.txt，嘗試從 checkpoint 讀取
            self.class_names = None

        # ── 載入情緒分類模型 ─────────────────────────────────────────
        print(f"[CatEmotionDetector] 載入情緒模型：{emotion_model_path}")
        if not os.path.isfile(emotion_model_path):
            raise FileNotFoundError(f"找不到情緒模型：{emotion_model_path}")

        checkpoint = torch.load(emotion_model_path, map_location=self.device)

        # 優先從 checkpoint 讀取類別名稱
        if "class_names" in checkpoint:
            self.class_names = checkpoint["class_names"]

        if self.class_names is None:
            raise ValueError("找不到類別名稱！請確認 class_names.txt 或 checkpoint 中包含 class_names。")

        num_classes = len(self.class_names)
        print(f"[CatEmotionDetector] 情緒類別（{num_classes} 類）：{self.class_names}")

        self.emotion_model = _build_emotion_model(num_classes).to(self.device)
        self.emotion_model.load_state_dict(checkpoint["model_state_dict"])
        self.emotion_model.eval()  # 切換為推論模式（關閉 BatchNorm/Dropout）

        # ── 影像前處理（與訓練 val_transform 完全一致）────────────────
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((EMOTION_INPUT_SIZE, EMOTION_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        print("[CatEmotionDetector] 初始化完成 ✅")

    # ─────────────────────────────────────────────────────────────────────
    # 核心推論方法
    # ─────────────────────────────────────────────────────────────────────
    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        對單幀 OpenCV 影像進行貓咪偵測與情緒分類。

        Args:
            frame : OpenCV BGR 格式影像 (H, W, 3)

        Returns:
            frame_with_boxes : 已繪製 BBox 與情緒標籤的影像
            detections       : 偵測結果列表，每個元素為：
                {
                    "bbox":       [x1, y1, x2, y2],   # 像素座標
                    "emotion":    str,                  # 情緒類別名稱
                    "confidence": float,                # 情緒信心度 (0~1)
                    "yolo_conf":  float,                # YOLO 偵測信心度
                    "cat_id":     int,                  # 本幀中第幾隻貓 (1-indexed)
                }
        """
        frame_out  = frame.copy()
        detections = []

        # ── Step 1：YOLO 偵測貓咪 ──────────────────────────────────────
        yolo_results = self.yolo.predict(
            frame,
            classes=[COCO_CAT_CLASS_ID],  # 只偵測貓
            conf=YOLO_CONF_THRESHOLD,
            verbose=False,
        )

        if not yolo_results or len(yolo_results[0].boxes) == 0:
            # 畫面中沒有偵測到貓咪
            self._draw_no_cat_message(frame_out)
            return frame_out, []

        boxes_data = yolo_results[0].boxes

        # ── Step 2：裁切所有貓咪區域，批次送入情緒分類模型 ─────────────
        cat_crops     = []  # 預處理後的 tensor
        valid_boxes   = []  # 有效的 bounding box 資訊

        h, w = frame.shape[:2]

        for box in boxes_data:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            # 邊界夾緊（確保不超出畫面）
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w, x2); y2 = min(h, y2)

            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue  # 裁切區域過小，略過

            # 裁切 BGR → RGB（PIL/torchvision 使用 RGB）
            cat_crop_bgr = frame[y1:y2, x1:x2]
            cat_crop_rgb = cv2.cvtColor(cat_crop_bgr, cv2.COLOR_BGR2RGB)

            cat_crops.append(self.preprocess(cat_crop_rgb))
            valid_boxes.append({
                "bbox":      [x1, y1, x2, y2],
                "yolo_conf": float(box.conf[0].cpu().numpy()),
            })

        if not cat_crops:
            self._draw_no_cat_message(frame_out)
            return frame_out, []

        # 堆疊成批次 tensor：(N, C, H, W)
        batch_tensor = torch.stack(cat_crops).to(self.device)

        # ── Step 3：批次情緒分類（關閉梯度以節省記憶體與加速）──────────
        with torch.inference_mode():
            logits      = self.emotion_model(batch_tensor)     # (N, num_classes)
            probs       = torch.softmax(logits, dim=1)         # 轉為機率
            confidences, pred_indices = probs.max(dim=1)       # 取最大機率

        # ── Step 4：繪製結果到影像，並組裝 JSON 輸出 ─────────────────
        for cat_id, (box_info, conf_val, pred_idx) in enumerate(
            zip(valid_boxes, confidences.cpu(), pred_indices.cpu()), start=1
        ):
            emotion_name = self.class_names[pred_idx.item()]
            emotion_conf = round(conf_val.item(), 4)
            x1, y1, x2, y2 = box_info["bbox"]

            # 繪製 Bounding Box
            box_color = EMOTION_COLORS.get(emotion_name, DEFAULT_BOX_COLOR)
            cv2.rectangle(frame_out, (x1, y1), (x2, y2), box_color, BOX_THICKNESS)

            # 繪製情緒標籤背景框（半透明感）
            label_text = f"#{cat_id} {emotion_name} {emotion_conf:.0%}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS
            )
            label_y1 = max(y1 - text_h - baseline - 4, 0)
            cv2.rectangle(
                frame_out,
                (x1, label_y1),
                (x1 + text_w + 4, label_y1 + text_h + baseline + 4),
                box_color,
                cv2.FILLED,
            )
            # 繪製情緒文字（白色）
            cv2.putText(
                frame_out,
                label_text,
                (x1 + 2, label_y1 + text_h + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (255, 255, 255),
                FONT_THICKNESS,
                cv2.LINE_AA,
            )

            # 組裝 JSON 輸出
            detections.append({
                "cat_id":     cat_id,
                "bbox":       box_info["bbox"],
                "emotion":    emotion_name,
                "confidence": emotion_conf,
                "yolo_conf":  round(box_info["yolo_conf"], 4),
            })

        # 右上角顯示偵測到的貓咪數量
        cat_count_text = f"Cats: {len(detections)}"
        cv2.putText(
            frame_out,
            cat_count_text,
            (frame_out.shape[1] - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )

        return frame_out, detections

    # ─────────────────────────────────────────────────────────────────────
    # 輔助方法
    # ─────────────────────────────────────────────────────────────────────
    def _draw_no_cat_message(self, frame: np.ndarray):
        """在畫面中央顯示「未偵測到貓咪」提示。"""
        h, w = frame.shape[:2]
        msg = "No cat detected"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(
            frame,
            msg,
            ((w - tw) // 2, (h + th) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 180, 255),
            2,
            cv2.LINE_AA,
        )

    def benchmark(self, num_frames: int = 50) -> float:
        """
        效能基準測試：用隨機黑色影像評估每幀平均推論時間。

        Args:
            num_frames : 測試幀數（預設 50）

        Returns:
            avg_ms : 每幀平均耗時（毫秒）
        """
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        start = time.perf_counter()
        for _ in range(num_frames):
            self.process_frame(dummy)
        elapsed_ms = (time.perf_counter() - start) * 1000
        avg_ms = elapsed_ms / num_frames
        fps = 1000 / avg_ms
        print(f"[Benchmark] {num_frames} 幀 | 平均 {avg_ms:.1f}ms/幀 | {fps:.1f} FPS")
        return avg_ms


# ─────────────────────────────────────────────────────────────────────────────
# 模組自測（直接執行此檔案時測試）
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[TEST] 初始化 CatEmotionDetector...")
    detector = CatEmotionDetector(
        yolo_model_path="yolov8n.pt",
        emotion_model_path="best_emotion_model.pth",
        class_names_path="class_names.txt",
    )
    # 效能基準測試
    detector.benchmark(num_frames=20)
    print("[TEST] 推論模組測試完成 ✅")
