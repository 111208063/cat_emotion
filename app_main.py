"""
app_main.py
===========
貓咪情緒即時辨識系統 — 應用程式入口

【執行模式】
  模式 A（本地 WebCam 預覽）：
    python app_main.py --mode webcam

  模式 B（FastAPI HTTP Server）：
    python app_main.py --mode api
    然後用瀏覽器開啟 http://localhost:8000/docs 測試

【API 端點】
  POST /predict_frame
    - 支援 Base64 影像（JSON body）
    - 支援 multipart/form-data 圖片上傳
    - 回傳：{cats: [...偵測結果...], total_cats: N, inference_ms: T}

  GET  /health   → 服務健康檢查
  GET  /classes  → 取得所有情緒類別
"""

import argparse
import base64
import io
import time

import cv2
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 共用：初始化偵測器（Lazy singleton，避免重複載入模型）
# ─────────────────────────────────────────────────────────────────────────────
_detector = None

def get_detector():
    """
    以 Singleton 模式取得 CatEmotionDetector 實例。
    FastAPI startup 時初始化；WebCam 模式也共用此函式。
    """
    global _detector
    if _detector is None:
        from inference_engine import CatEmotionDetector
        _detector = CatEmotionDetector(
            yolo_model_path="yolov8n.pt",
            emotion_model_path="best_emotion_model.pth",
            class_names_path="class_names.txt",
        )
    return _detector


# ─────────────────────────────────────────────────────────────────────────────
# 模式 A：本地 WebCam 即時預覽
# ─────────────────────────────────────────────────────────────────────────────
def run_webcam(camera_index: int = 0, show_fps: bool = True):
    """
    開啟電腦 WebCam 進行即時貓咪情緒辨識。

    Args:
        camera_index : 攝影機編號（通常 0 為內建）
        show_fps     : 是否在畫面顯示 FPS

    快捷鍵：
        q / ESC → 離開
        s       → 截圖（存到 snapshot.jpg）
    """
    detector = get_detector()

    # 嘗試開啟攝影機
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[ERROR] 無法開啟攝影機（index={camera_index}）")
        return

    # 設定攝影機解析度（建議 640×480 以確保 FPS）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("[WebCam] 啟動成功！按 'q' 或 ESC 退出，'s' 截圖。")

    # FPS 計算用
    fps_queue    = []
    fps_display  = 0.0
    frame_count  = 0

    while True:
        t_start = time.perf_counter()

        ret, frame = cap.read()
        if not ret:
            print("[WARNING] 無法讀取影像幀，重試中...")
            time.sleep(0.05)
            continue

        # ── 核心推論 ──────────────────────────────────────────────────
        frame_out, detections = detector.process_frame(frame)

        # ── FPS 顯示 ──────────────────────────────────────────────────
        elapsed = time.perf_counter() - t_start
        fps_queue.append(1.0 / max(elapsed, 1e-6))
        if len(fps_queue) > 20:
            fps_queue.pop(0)
        fps_display = sum(fps_queue) / len(fps_queue)

        if show_fps:
            fps_text = f"FPS: {fps_display:.1f}"
            cv2.putText(
                frame_out, fps_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 0), 2, cv2.LINE_AA
            )

        # ── 終端輸出偵測結果（每 30 幀一次，避免刷屏）─────────────────
        frame_count += 1
        if frame_count % 30 == 0 and detections:
            for d in detections:
                print(
                    f"  貓咪 #{d['cat_id']}: "
                    f"{d['emotion']} ({d['confidence']:.0%}) "
                    f"| BBox: {d['bbox']}"
                )

        # ── 顯示視窗 ──────────────────────────────────────────────────
        cv2.imshow("Cat Emotion Detector  [q=quit | s=snapshot]", frame_out)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):  # q 或 ESC 退出
            break
        elif key == ord("s"):      # s 截圖
            snap_path = f"snapshot_{int(time.time())}.jpg"
            cv2.imwrite(snap_path, frame_out)
            print(f"[截圖] 已儲存至 {snap_path}")

    cap.release()
    cv2.destroyAllWindows()
    print("[WebCam] 已關閉。")


# ─────────────────────────────────────────────────────────────────────────────
# 模式 B：FastAPI HTTP Server
# ─────────────────────────────────────────────────────────────────────────────
def create_app():
    """
    建立並回傳 FastAPI 應用實例。
    使用函式包裝，讓模組可選擇性地匯入 FastAPI（未安裝時不影響 WebCam 模式）。
    """
    import os
    from fastapi import FastAPI, UploadFile, File, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse
    from pydantic import BaseModel
    from contextlib import asynccontextmanager

    # ── Lifespan：啟動時預載模型 ─────────────────────────────────────
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        print("[API] 預載推論模型...")
        get_detector()
        print("[API] 模型預載完成，服務已就緒 ✅")
        yield
        print("[API] 服務關閉。")

    app = FastAPI(
        title="貓咪情緒即時辨識 API",
        description=(
            "即時偵測影像中的貓咪並辨識其情緒狀態。\n\n"
            "支援 Base64 JSON 或 multipart 圖片上傳兩種方式。"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # 允許跨域（供 Flutter/React Native App 呼叫）
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 掛載靜態檔案目錄（供手機瀏覽器測試用）
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    if os.path.isdir(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # 根路徑：導向手機測試頁面
    @app.get("/", include_in_schema=False)
    async def root():
        index_path = os.path.join(static_dir, "index.html")
        return FileResponse(index_path)

    # ── Request / Response Schema ─────────────────────────────────────
    class Base64ImageRequest(BaseModel):
        """Base64 編碼影像請求體。"""
        image_base64: str   # 純 Base64 字串（不含 data:image/jpeg;base64, 前綴亦可）

    class DetectionResult(BaseModel):
        cat_id:     int
        bbox:       list        # [x1, y1, x2, y2]
        emotion:    str
        confidence: float
        yolo_conf:  float

    class PredictResponse(BaseModel):
        cats:         list      # List[DetectionResult]
        total_cats:   int
        inference_ms: float

    # ── 工具：ndarray → Base64 JPEG ──────────────────────────────────
    def frame_to_base64(frame: np.ndarray) -> str:
        """將 OpenCV 影像編碼為 Base64 JPEG 字串（供回傳展示用）。"""
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    # ── 工具：bytes → OpenCV ndarray ─────────────────────────────────
    def bytes_to_frame(image_bytes: bytes) -> np.ndarray:
        """將原始圖片 bytes 轉換為 OpenCV BGR ndarray。"""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("無法解碼影像，請確認格式為有效的 JPG/PNG。")
        return frame

    # ──────────────────────────────────────────────────────────────────
    # 端點 1：POST /predict_frame（Base64 JSON）
    # ──────────────────────────────────────────────────────────────────
    @app.post(
        "/predict_frame",
        response_model=PredictResponse,
        summary="Base64 影像情緒辨識",
        description="接收 Base64 編碼的影像，回傳所有貓咪的情緒偵測結果。",
    )
    async def predict_frame_base64(request: Base64ImageRequest):
        """
        接收 Base64 圖片，偵測貓咪情緒。

        Request JSON：
            {"image_base64": "<base64 string>"}

        Response JSON：
            {
              "cats": [{"cat_id": 1, "bbox": [...], "emotion": "relaxed", ...}],
              "total_cats": 1,
              "inference_ms": 42.5
            }
        """
        # 去除 data URI 前綴（若有）
        b64_str = request.image_base64
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]

        try:
            image_bytes = base64.b64decode(b64_str)
            frame = bytes_to_frame(image_bytes)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Base64 解碼失敗：{e}")

        t0 = time.perf_counter()
        _, detections = get_detector().process_frame(frame)
        inference_ms = (time.perf_counter() - t0) * 1000

        return {
            "cats":         detections,
            "total_cats":   len(detections),
            "inference_ms": round(inference_ms, 2),
        }

    # ──────────────────────────────────────────────────────────────────
    # 端點 2：POST /predict_frame/upload（Multipart 圖片上傳）
    # ──────────────────────────────────────────────────────────────────
    @app.post(
        "/predict_frame/upload",
        response_model=PredictResponse,
        summary="圖片上傳情緒辨識",
        description="以 multipart/form-data 上傳圖片（.jpg/.png），回傳情緒偵測結果。",
    )
    async def predict_frame_upload(file: UploadFile = File(...)):
        """
        接收上傳的圖片檔，偵測貓咪情緒。

        使用 curl 測試：
            curl -X POST http://localhost:8000/predict_frame/upload \\
                 -F "file=@cat_photo.jpg"
        """
        # 驗證 Content-Type
        allowed_types = {"image/jpeg", "image/png", "image/jpg", "image/webp"}
        if file.content_type not in allowed_types:
            raise HTTPException(
                status_code=415,
                detail=f"不支援的檔案格式：{file.content_type}，請上傳 JPG/PNG。",
            )

        image_bytes = await file.read()

        try:
            frame = bytes_to_frame(image_bytes)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        t0 = time.perf_counter()
        _, detections = get_detector().process_frame(frame)
        inference_ms = (time.perf_counter() - t0) * 1000

        return {
            "cats":         detections,
            "total_cats":   len(detections),
            "inference_ms": round(inference_ms, 2),
        }

    # ──────────────────────────────────────────────────────────────────
    # 端點 3：GET /health（健康檢查）
    # ──────────────────────────────────────────────────────────────────
    @app.get("/health", summary="健康檢查")
    async def health():
        """回傳服務狀態，供 App 確認 Server 是否正常運作。"""
        return {"status": "ok", "model_loaded": _detector is not None}

    # ──────────────────────────────────────────────────────────────────
    # 端點 4：GET /classes（取得情緒類別列表）
    # ──────────────────────────────────────────────────────────────────
    @app.get("/classes", summary="取得情緒類別")
    async def get_classes():
        """回傳目前模型可辨識的所有貓咪情緒類別名稱。"""
        detector = get_detector()
        return {
            "classes":     detector.class_names,
            "num_classes": len(detector.class_names),
        }

    return app


# ─────────────────────────────────────────────────────────────────────────────
# 入口點
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="貓咪情緒即時辨識系統",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "範例：\n"
            "  python app_main.py --mode webcam          # 本地 WebCam 預覽\n"
            "  python app_main.py --mode webcam --cam 1  # 使用第二個攝影機\n"
            "  python app_main.py --mode api             # 啟動 FastAPI Server\n"
            "  python app_main.py --mode api --port 8080 # 指定 Port\n"
        ),
    )
    parser.add_argument(
        "--mode", choices=["webcam", "api"], default="webcam",
        help="執行模式：webcam（本地預覽）或 api（HTTP Server）"
    )
    parser.add_argument(
        "--cam", type=int, default=0,
        help="WebCam 攝影機編號（預設 0）"
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="API Server 綁定的 Host（預設 0.0.0.0）"
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help="API Server Port（預設 8000）"
    )
    parser.add_argument(
        "--no-fps", action="store_true",
        help="WebCam 模式：關閉 FPS 顯示"
    )
    args = parser.parse_args()

    if args.mode == "webcam":
        # ── 模式 A：本地 WebCam 預覽 ──
        print("=" * 55)
        print("  模式 A：本地 WebCam 即時預覽")
        print("=" * 55)
        run_webcam(camera_index=args.cam, show_fps=not args.no_fps)

    elif args.mode == "api":
        # ── 模式 B：FastAPI HTTP Server ──
        try:
            import uvicorn
        except ImportError:
            print("[ERROR] 請先安裝 uvicorn：pip install uvicorn")
            return

        print("=" * 55)
        print(f"  模式 B：FastAPI Server → http://{args.host}:{args.port}")
        print(f"  Swagger UI → http://localhost:{args.port}/docs")
        print("=" * 55)

        app = create_app()
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level="info",
        )


if __name__ == "__main__":
    main()
