import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List
import requests

logger = logging.getLogger(__name__)

GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
YOUTUBE_UPLOAD_URL = (
    "https://www.googleapis.com/upload/youtube/v3/videos"
    "?uploadType=resumable&part=snippet,status"
)


def get_youtube_oauth_credentials() -> Dict[str, str]:
    """從環境變數讀取 YouTube Data API v3 OAuth 憑證（GitHub Secrets 或 .env）。"""
    return {
        "client_id": os.environ.get("YOUTUBE_CLIENT_ID", "").strip(),
        "client_secret": os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip(),
        "refresh_token": os.environ.get("YOUTUBE_REFRESH_TOKEN", "").strip(),
    }


def has_youtube_credentials() -> bool:
    creds = get_youtube_oauth_credentials()
    return all(bool(v) for v in creds.values())


def refresh_youtube_access_token(
    client_id: str,
    client_secret: str,
    refresh_token: str,
    timeout: int = 25,
) -> str:
    """透過官方 Google OAuth 2.0 端點以 Refresh Token 換發短期 Access Token。"""
    resp = requests.post(
        GOOGLE_TOKEN_URL,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(
            f"Google OAuth 換發 Access Token 失敗 (HTTP {resp.status_code}): {resp.text[:300]}。"
            "若顯示 invalid_grant，請確認 Google Cloud OAuth 同意畫面已設為「正式上線 (In production)」並重新執行 setup_youtube_oauth.py。"
        )
    data = resp.json()
    token = data.get("access_token")
    if not token:
        raise RuntimeError(f"Google OAuth 回應缺少 access_token: {data}")
    return str(token)


def upload_video_to_youtube(
    video_path: Path,
    title: str,
    description: str,
    tags: List[str] | None = None,
    category_id: str = "27",
    privacy_status: str = "public",
    made_for_kids: bool = False,
    default_language: str = "zh-TW",
    timeout: int = 180,
) -> Dict[str, Any]:
    """
    透過 Google 官方 YouTube Data API v3 (Resumable Upload) 上傳 9:16 直式短片至 YouTube Shorts。
    完全不依賴額外套件，直接使用官方 HTTPS 端點與 OAuth 2.0 Bearer Token。
    """
    if not video_path.exists():
        raise FileNotFoundError(f"找不到欲上傳的影片檔: {video_path}")

    creds = get_youtube_oauth_credentials()
    if not all(creds.values()):
        raise ValueError(
            "尚未設定完整的 YouTube OAuth 環境變數 (YOUTUBE_CLIENT_ID / YOUTUBE_CLIENT_SECRET / YOUTUBE_REFRESH_TOKEN)。"
        )

    access_token = refresh_youtube_access_token(
        client_id=creds["client_id"],
        client_secret=creds["client_secret"],
        refresh_token=creds["refresh_token"],
    )

    file_size = video_path.stat().st_size
    safe_title = title.strip()[:100]
    if "#Shorts" not in safe_title and "#shorts" not in safe_title:
        safe_title = f"{safe_title[:90]} #Shorts"

    metadata = {
        "snippet": {
            "title": safe_title,
            "description": description.strip()[:4900],
            "tags": [t.strip() for t in (tags or ["Shorts", "Podcast"]) if t.strip()][:25],
            "categoryId": str(category_id or "27"),
            "defaultLanguage": default_language,
            "defaultAudioLanguage": default_language,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": bool(made_for_kids),
            "embeddable": True,
            "publicStatsViewable": True,
        },
    }

    # Step 1: 初始化官方 Resumable Upload Session
    logger.info(
        f"正在透過官方 YouTube Data API v3 初始化 Shorts 上傳 "
        f"({video_path.name}, {file_size / (1024 * 1024):.2f} MB, 隱私={privacy_status})..."
    )
    init_resp = requests.post(
        YOUTUBE_UPLOAD_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(file_size),
            "X-Upload-Content-Type": "video/mp4",
        },
        data=json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
        timeout=30,
    )
    if init_resp.status_code not in (200, 201):
        raise RuntimeError(
            f"YouTube API 初始化上傳失敗 (HTTP {init_resp.status_code}): {init_resp.text[:400]}"
        )

    upload_session_url = init_resp.headers.get("Location")
    if not upload_session_url:
        raise RuntimeError("YouTube API 未回傳 Resumable Upload Location 網址")

    # Step 2: 上傳 MP4 影片內容（短片約 5~15 MB，單次 PUT 穩定快速）
    logger.info("正在上傳 MP4 影片至 YouTube 伺服器...")
    with video_path.open("rb") as f:
        put_resp = requests.put(
            upload_session_url,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Length": str(file_size),
                "Content-Type": "video/mp4",
            },
            data=f,
            timeout=timeout,
        )

    if put_resp.status_code not in (200, 201):
        raise RuntimeError(
            f"YouTube 影片資料上傳失敗 (HTTP {put_resp.status_code}): {put_resp.text[:400]}"
        )

    result = put_resp.json()
    video_id = result.get("id", "")
    shorts_url = f"https://www.youtube.com/shorts/{video_id}" if video_id else ""
    logger.info(f"🎉 YouTube Shorts 上傳成功！影片網址: {shorts_url}")
    return {
        "video_id": video_id,
        "shorts_url": shorts_url,
        "watch_url": f"https://www.youtube.com/watch?v={video_id}" if video_id else "",
        "privacy_status": result.get("status", {}).get("privacyStatus", privacy_status),
    }
