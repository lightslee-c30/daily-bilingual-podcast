r"""
一次性本機授權工具：取得 YouTube Data API v3 的永久 Refresh Token（供 GitHub Actions 每天自動上傳 YouTube Shorts）。

使用方式：
  1. 從 Google Cloud Console 下載 Desktop App 的 OAuth 用戶端 JSON 檔（client_secret_xxx.json）
  2. 執行：
     .\.venv\Scripts\python.exe setup_youtube_oauth.py --client-secret-json "C:\path\to\client_secret.json"
  3. 在自動彈出的瀏覽器登入你的 YouTube 頻道 Google 帳號並點選允許
  4. 將終端機印出的 3 組值貼進 GitHub Repo -> Settings -> Secrets and variables -> Actions！
"""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import urllib.parse
import webbrowser
import requests

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
YOUTUBE_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
REDIRECT_PORT = 8765
REDIRECT_URI = f"http://localhost:{REDIRECT_PORT}/callback"


def _load_client_credentials(json_path: str | None) -> tuple[str, str]:
    if json_path:
        p = Path(json_path)
        if not p.exists():
            raise FileNotFoundError(f"找不到憑證檔案: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        block = data.get("installed") or data.get("web") or data
        cid = str(block.get("client_id", "")).strip()
        csec = str(block.get("client_secret", "")).strip()
        if cid and csec:
            return cid, csec
        raise ValueError("JSON 檔案中找不到 client_id 或 client_secret")

    print("請貼上從 Google Cloud Console 取得的 OAuth Desktop App 憑證：")
    cid = input("YOUTUBE_CLIENT_ID: ").strip()
    csec = input("YOUTUBE_CLIENT_SECRET: ").strip()
    if not cid or not csec:
        raise ValueError("client_id 與 client_secret 不可為空")
    return cid, csec


def main() -> int:
    parser = argparse.ArgumentParser(description="取得 YouTube Data API v3 永久 Refresh Token")
    parser.add_argument(
        "--client-secret-json",
        type=str,
        default="",
        help="從 Google Cloud Console 下載的 client_secret_xxx.json 路徑",
    )
    args = parser.parse_args()

    client_id, client_secret = _load_client_credentials(args.client_secret_json or None)

    auth_params = {
        "client_id": client_id,
        "redirect_uri": REDIRECT_URI,
        "response_type": "code",
        "scope": YOUTUBE_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
    }
    auth_url = f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(auth_params)}"

    captured: dict[str, str] = {}

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "code" in qs:
                captured["code"] = qs["code"][0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(
                    "<html><body style='font-family:sans-serif;text-align:center;padding:60px;'>"
                    "<h2>✅ YouTube 授權成功！</h2>"
                    "<p>請關閉此分頁並回到 PowerShell 視窗複製 GitHub Secrets。</p>"
                    "</body></html>".encode("utf-8")
                )
            else:
                captured["error"] = qs.get("error", ["unknown"])[0]
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(f"授權失敗: {captured['error']}".encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", REDIRECT_PORT), CallbackHandler)
    print("\n============================================================")
    print("正在開啟瀏覽器進行 Google / YouTube 官方 OAuth 授權...")
    print("（若瀏覽器沒有自動跳出，請手動複製以下網址貼到瀏覽器）：\n")
    print(auth_url)
    print("============================================================\n")
    webbrowser.open(auth_url)

    server.handle_request()
    server.server_close()

    if "code" not in captured:
        print(f"❌ 未取得授權碼: {captured.get('error', '使用者取消')}")
        return 1

    print("已收到授權碼，正在向 Google 換取永久 Refresh Token...")
    resp = requests.post(
        GOOGLE_TOKEN_URL,
        data={
            "code": captured["code"],
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": REDIRECT_URI,
            "grant_type": "authorization_code",
        },
        timeout=25,
    )
    if resp.status_code != 200:
        print(f"❌ 換取 Token 失敗 (HTTP {resp.status_code}): {resp.text}")
        return 1

    token_data = resp.json()
    refresh_token = token_data.get("refresh_token", "")
    if not refresh_token:
        print("❌ 回應中沒有 refresh_token，請至 Google 帳號權限移除此 App 後重新授權。")
        return 1

    print("\n============================================================")
    print("🎉 授權完成！請將以下 3 組 Secret 新增到 GitHub Repo：")
    print("   GitHub Repo -> Settings -> Secrets and variables -> Actions -> New repository secret")
    print("============================================================")
    print(f"YOUTUBE_CLIENT_ID      = {client_id}")
    print(f"YOUTUBE_CLIENT_SECRET  = {client_secret}")
    print(f"YOUTUBE_REFRESH_TOKEN  = {refresh_token}")
    print("============================================================\n")
    print("💡 小提醒：請確認 Google Cloud Console 的「OAuth 同意畫面」發佈狀態已按「發佈應用程式 (In production)」，")
    print("   否則測試模式的 Refresh Token 會在 7 天後過期喔！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
