"""
start.py
========
一鍵啟動腳本：自動同時啟動 FastAPI Server + cloudflared HTTPS 隧道，
並在終端機顯示可分享的網址與 QR Code。

使用方式：
  python start.py
  python start.py --port 8000
  python start.py --no-tunnel   # 僅啟動本地 server，不開 cloudflare 隧道

注意：
  - cloudflared 每次啟動會產生新的隨機網址（免費版限制）
  - 關閉此程式（Ctrl+C）會同時關閉 server 與隧道
"""

import argparse
import re
import shutil
import signal
import subprocess
import sys
import threading
import time


# ─────────────────────────────────────────────────────────────────────────────
# 1. 啟動 FastAPI Server（背景執行緒）
# ─────────────────────────────────────────────────────────────────────────────
def _run_api(port: int):
    """在背景執行緒中啟動 uvicorn FastAPI server。"""
    import uvicorn
    from app_main import create_app
    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


def start_api_thread(port: int) -> threading.Thread:
    t = threading.Thread(target=_run_api, args=(port,), daemon=True)
    t.start()
    return t


# ─────────────────────────────────────────────────────────────────────────────
# 2. 找 cloudflared 執行檔
# ─────────────────────────────────────────────────────────────────────────────
def find_cloudflared() -> str | None:
    """嘗試在常見路徑找到 cloudflared 執行檔。"""
    # 先用 PATH
    cf = shutil.which("cloudflared")
    if cf:
        return cf

    # winget 安裝的常見位置
    common = [
        r"C:\Program Files\cloudflared\cloudflared.exe",
        r"C:\Users\{}\AppData\Local\Microsoft\WinGet\Packages\Cloudflare.cloudflared_Microsoft.Winget.Source_8wekyb3d8bbwe\cloudflared.exe",
    ]
    import os
    for path in common:
        path = path.format(os.getenv("USERNAME", ""))
        if os.path.isfile(path):
            return path

    return None


# ─────────────────────────────────────────────────────────────────────────────
# 3. 印 QR Code 到終端機
# ─────────────────────────────────────────────────────────────────────────────
def print_qr(url: str):
    """在終端機用 ASCII 印出 QR Code。"""
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.make(fit=True)
        # 輸出到 stdout（純文字模式）
        qr.print_ascii(invert=True)
    except Exception:
        print("  （無法產生 QR Code，請手動輸入網址）")


# ─────────────────────────────────────────────────────────────────────────────
# 4. 主程式
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="貓咪情緒辨識系統 — 一鍵啟動")
    parser.add_argument("--port",      type=int,  default=8000, help="API Server Port（預設 8000）")
    parser.add_argument("--no-tunnel", action="store_true",     help="不啟動 cloudflared 隧道（僅本地使用）")
    args = parser.parse_args()

    # 捕捉 Ctrl+C 優雅結束
    cf_proc = None
    def _shutdown(sig, frame):
        print("\n\n[INFO] 正在關閉服務...")
        if cf_proc:
            cf_proc.terminate()
        sys.exit(0)
    signal.signal(signal.SIGINT, _shutdown)

    print("=" * 60)
    print("  貓咪情緒即時辨識系統 — 啟動中...")
    print("=" * 60)

    # ── 啟動 FastAPI ────────────────────────────────────────────────
    print(f"\n[1/2] 啟動 FastAPI Server (port {args.port})...")
    start_api_thread(args.port)
    time.sleep(3)   # 等待 server 就緒
    print(f"      本地網址：http://localhost:{args.port}")
    print(f"      Swagger ：http://localhost:{args.port}/docs")

    if args.no_tunnel:
        # 只跑本地，不開隧道
        local_ip = _get_local_ip()
        print(f"\n      區域網路：http://{local_ip}:{args.port}")
        print("\n[INFO] 僅啟動本地模式（--no-tunnel）。按 Ctrl+C 結束。\n")
        while True:
            time.sleep(60)
        return

    # ── 啟動 cloudflared ────────────────────────────────────────────
    print(f"\n[2/2] 啟動 cloudflared HTTPS 隧道...")
    cf_path = find_cloudflared()
    if not cf_path:
        print("  [警告] 找不到 cloudflared，請先執行：")
        print("    winget install --id Cloudflare.cloudflared -e --source winget")
        print(f"\n  目前只能用區域網路：http://{_get_local_ip()}:{args.port}")
        while True:
            time.sleep(60)
        return

    cf_proc = subprocess.Popen(
        [cf_path, "tunnel", "--url", f"http://localhost:{args.port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    # 解析 cloudflared 輸出，找到 HTTPS 網址
    tunnel_url = None
    print("      等待隧道建立", end="", flush=True)
    for line in cf_proc.stdout:
        print(".", end="", flush=True)
        match = re.search(r'https://[a-z0-9\-]+\.trycloudflare\.com', line)
        if match:
            tunnel_url = match.group(0)
            break
    print()  # 換行

    if not tunnel_url:
        print("  [錯誤] 無法取得隧道網址，請檢查網路連線。")
        while True:
            time.sleep(60)
        return

    # ── 顯示結果 ────────────────────────────────────────────────────
    local_ip = _get_local_ip()
    print("\n" + "=" * 60)
    print("  ✅ 服務已就緒！以下網址可供他人測試：")
    print("=" * 60)
    print(f"\n  [HTTPS 公開網址]  {tunnel_url}")
    print(f"  [區域網路網址]    http://{local_ip}:{args.port}")
    print(f"  [Swagger API]     http://localhost:{args.port}/docs")
    print()
    print("  ─── 掃描 QR Code 開啟手機辨識介面 ───")
    print()
    print_qr(tunnel_url)
    print()
    print("  注意：每次重啟會產生新的 HTTPS 網址（免費版限制）")
    print("  按 Ctrl+C 關閉所有服務")
    print("=" * 60 + "\n")

    # 持續監控 cloudflared（重印連線日誌）
    connected = 0
    for line in cf_proc.stdout:
        if "Registered tunnel connection" in line:
            connected += 1
            print(f"  [tunnel] 連線 #{connected} 已建立")
        elif "ERR" in line and "certificate" not in line:
            print(f"  [tunnel] {line.strip()}")

    print("\n[INFO] cloudflared 已結束。")


def _get_local_ip() -> str:
    """取得本機區域網路 IPv4 位址。"""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    main()
