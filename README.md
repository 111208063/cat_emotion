# 🐱 Cat Emotion Recognition System — 貓咪情緒即時辨識

> **Real-time cat emotion detection powered by YOLOv8 + MobileNetV3-Small**
> 
> 即時偵測畫面中的貓咪，並以深度學習模型分類其情緒狀態，支援網頁手機介面與本地 WebCam 兩種模式。

---

## 📸 Demo

| 模式 | 說明 |
|------|------|
| **WebCam 本地模式** | 直接開啟電腦攝影機即時辨識 |
| **手機網頁模式** | 透過 FastAPI + Cloudflare Tunnel，用手機掃 QR Code 即可使用 |
| **REST API 模式** | 支援 Base64 JSON 或圖片上傳兩種介面 |

---

## 🏗️ 系統架構

```
輸入影像 (WebCam / 手機上傳)
        │
        ▼
┌───────────────────┐
│    YOLOv8n        │  ← 偵測貓咪位置（COCO class 15）
│  物件偵測          │     信心度門檻：0.40
└────────┬──────────┘
         │  貓咪裁切區域 (BBox crops)
         ▼
┌───────────────────┐
│  MobileNetV3-small│  ← 情緒分類（6 類）
│  情緒分類器        │     輸入解析度：112×112
└────────┬──────────┘
         │  情緒標籤 + 信心度
         ▼
   結果呈現（影像繪製 / JSON 回傳）
```

### 專案檔案說明

```
cat-emotion-recognition/
├── app_main.py           # 🚀 主程式入口（WebCam / FastAPI 雙模式）
├── inference_engine.py   # 🔍 核心推論模組（CatEmotionDetector 類別）
├── train_classifier.py   # 🎓 情緒分類模型訓練腳本
├── preprocess_crops.py   # ✂️  資料預處理（YOLO 裁切 → 分佈對齊）
├── start.py              # ⚡  一鍵啟動（FastAPI + Cloudflare Tunnel + QR Code）
├── requirements.txt      # 📦 相依套件
├── class_names.txt       # 🏷️  情緒類別名稱（訓練後自動生成）
└── static/
    └── index.html        # 📱 手機 Web 介面（Vue-less 純 HTML/JS）
```

> **注意**：訓練好的模型權重（`*.pth`）與原始資料集因檔案較大，不包含在此 Repository 中，請依下方說明自行訓練或取得。

---

## 🎭 支援的情緒類別

| 類別 | 中文 | 顏色 |
|------|------|------|
| `angry` | 憤怒 | 🔴 紅色 |
| `attentive` | 專注 | 🟠 橘色 |
| `relaxed` | 放鬆 | 🟢 綠色 |
| `sad` | 悲傷 | 🔵 藍色 |
| `uncomfortable` | 不適 | 🟣 紫色 |
| `no clear emotion recognizable` | 情緒不明 | ⚫ 灰色 |

---

## ⚙️ 環境需求

- **Python**：3.10 ~ 3.12
- **GPU（選用）**：NVIDIA CUDA 11.8 / 12.1（無 GPU 可用 CPU，速度較慢）
- **作業系統**：Windows / Linux / macOS

---

## 🚀 快速開始

### 1. 安裝相依套件

```bash
# 建立虛擬環境（建議）
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 安裝套件（CPU 版）
pip install -r requirements.txt

# 如有 NVIDIA GPU，改安裝 CUDA 版 PyTorch：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. 準備資料集與訓練模型

若需要自行訓練，請至 [Roboflow](https://roboflow.com/) 下載 **Cat Emotions** 資料集（Multi-Class Classification 格式），並執行：

```bash
# Step 1：用 YOLO 預先裁切訓練資料（提升訓練/推論分佈一致性）
python preprocess_crops.py \
  --data_dir "./Cat Emotions.v1i.multiclass" \
  --output_dir "./Cat Emotions.v1i.multiclass_cropped"

# Step 2：訓練情緒分類器
python train_classifier.py \
  --data_dir "./Cat Emotions.v1i.multiclass_cropped" \
  --epochs 30 \
  --batch_size 32 \
  --lr 3e-4
```

訓練完成後會自動儲存 `best_emotion_model.pth` 與 `class_names.txt`。

---

## ▶️ 執行推論

### 模式 A：本地 WebCam 即時預覽

```bash
python app_main.py --mode webcam
# 使用第二個攝影機
python app_main.py --mode webcam --cam 1
```

快捷鍵：`q` / `ESC` 退出、`s` 截圖

---

### 模式 B：FastAPI HTTP Server（支援手機連線）

```bash
# 方法 1：一鍵啟動（自動建立 Cloudflare Tunnel + 顯示 QR Code）
python start.py

# 方法 2：手動啟動 API Server
python app_main.py --mode api --port 8000
```

啟動後開啟瀏覽器：
- 手機 Web 介面：`http://localhost:8000`
- Swagger API 文件：`http://localhost:8000/docs`

---

## 🔌 API 端點

| 方法 | 路徑 | 說明 |
|------|------|------|
| `POST` | `/predict_frame` | Base64 JSON 影像辨識 |
| `POST` | `/predict_frame/upload` | multipart 圖片上傳辨識 |
| `GET` | `/health` | 服務健康檢查 |
| `GET` | `/classes` | 取得情緒類別列表 |

### 範例：Base64 影像辨識

```bash
curl -X POST http://localhost:8000/predict_frame \
     -H "Content-Type: application/json" \
     -d '{"image_base64": "<base64_encoded_image>"}'
```

回應格式：
```json
{
  "cats": [
    {
      "cat_id": 1,
      "bbox": [120, 80, 400, 360],
      "emotion": "relaxed",
      "confidence": 0.8721,
      "yolo_conf": 0.9134
    }
  ],
  "total_cats": 1,
  "inference_ms": 38.5
}
```

### 範例：圖片檔案上傳

```bash
curl -X POST http://localhost:8000/predict_frame/upload \
     -F "file=@cat_photo.jpg"
```

---

## 🧠 模型細節

| 元件 | 模型 | 說明 |
|------|------|------|
| 貓咪偵測 | **YOLOv8n** | 輕量版，COCO 預訓練，class 15 = cat |
| 情緒分類 | **MobileNetV3-Small** | ImageNet 預訓練，替換分類頭 Fine-tune |

### 訓練策略

1. **Phase 1**：凍結 backbone，只訓練分類頭（前 1/3 Epoch）
2. **Phase 2**：解凍 backbone，以 1/10 學習率微調全模型
3. **資料增強**：隨機裁剪、水平翻轉、旋轉 ±15°、顏色擾動
4. **Loss**：CrossEntropyLoss + Label Smoothing (0.1)
5. **Scheduler**：CosineAnnealingLR
6. **AMP**：CUDA 環境自動啟用混合精度訓練

---

## 📱 手機使用方式

1. 執行 `python start.py`
2. 終端機會顯示 QR Code 與 HTTPS 公開網址
3. 用手機掃描 QR Code，開啟 Web 介面
4. 點擊「▶ 開始辨識」，對準貓咪即可

> **注意**：手機存取相機需要 HTTPS（由 Cloudflare Tunnel 提供），請確保電腦已安裝 [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)。
>
> ```bash
> # Windows 安裝 cloudflared
> winget install --id Cloudflare.cloudflared -e --source winget
> ```

---

## 📦 檔案不包含於 Repository

以下檔案因體積過大或版權因素，不包含在此 repo 中，請自行取得：

| 檔案 | 取得方式 |
|------|---------|
| `yolov8n.pt` | 執行任何 `ultralytics` 程式時會自動下載，或至 [Ultralytics](https://github.com/ultralytics/ultralytics) 手動下載 |
| `best_emotion_model.pth` | 依照上方步驟自行訓練 |
| `class_names.txt` | 訓練後自動生成，或手動建立（見下方） |
| 資料集 | 請至 [Roboflow Universe](https://universe.roboflow.com/) 搜尋 Cat Emotions 下載 |

**手動建立 `class_names.txt`（若不重新訓練）：**
```
angry
attentive
no clear emotion recognizable
relaxed
sad
uncomfortable
```

---

## 🛠️ 技術棧

- **深度學習**：PyTorch 2.1+、Torchvision
- **物件偵測**：Ultralytics YOLOv8
- **後端 API**：FastAPI + Uvicorn
- **影像處理**：OpenCV、Pillow
- **HTTPS 穿透**：Cloudflare Tunnel（cloudflared）
- **前端**：純 HTML / CSS / JavaScript（無框架）

---

## 📄 License

MIT License — 歡迎自由使用與修改，請保留原始授權聲明。
