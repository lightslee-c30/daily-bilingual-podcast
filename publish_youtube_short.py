"""
每日全自動 YouTube Shorts 製作與發布入口（供 GitHub Actions 與本機測試呼叫）。
- 影片僅在系統暫存目錄 (temp) 產出，上傳至 YouTube 後自動刪除，0 byte 寫入 GitHub Repo！
- 若尚未設定 YOUTUBE_REFRESH_TOKEN Secret，則友善跳過、絕不中斷每日 Podcast 發布流程。
"""

import argparse
import logging
from pathlib import Path
import sys
import tempfile
from dotenv import load_dotenv
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.short_clip_generator import build_daily_short_video
from src.youtube_uploader import has_youtube_credentials, upload_video_to_youtube


def find_latest_episode_date(episodes_dir: Path) -> str:
    json_files = sorted(episodes_dir.glob("*.json"), reverse=True)
    if not json_files:
        raise FileNotFoundError(f"在 {episodes_dir} 中找不到任何單集 JSON")
    return json_files[0].stem


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("publish_youtube_short")

    parser = argparse.ArgumentParser(description="全自動製作當日 9:16 雙語短片並上傳至 YouTube Shorts")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--date", default="", help="指定單集日期 YYYY-MM-DD（預設自動抓最新一集）")
    parser.add_argument("--dry-run", action="store_true", help="僅產出影片與標題文案，不實際上傳 YouTube")
    parser.add_argument("--keep-video", action="store_true", help="將產出的 MP4 保留在 output_clips/ 供本機檢查")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    config = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    yt_cfg = config.get("podcast", {}).get("youtube_shorts", {})

    if not yt_cfg.get("enabled", True):
        logger.info("config.yaml 中 youtube_shorts.enabled = false，略過 YouTube Shorts 發布。")
        return 0

    if not args.dry_run and not has_youtube_credentials():
        logger.info(
            "尚未設定 YouTube OAuth Secrets (YOUTUBE_CLIENT_ID / YOUTUBE_CLIENT_SECRET / YOUTUBE_REFRESH_TOKEN)，"
            "略過 YouTube Shorts 自動上傳（請先執行 setup_youtube_oauth.py 完成一次性授權）。"
        )
        return 0

    episodes_dir = PROJECT_ROOT / "docs" / "episodes"
    ep_date = args.date.strip() or find_latest_episode_date(episodes_dir)
    logger.info(f"準備製作並發布單集 {ep_date} 的 YouTube Shorts 導流短片...")

    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="daily_yt_short_")
    try:
        if args.keep_video:
            out_dir = PROJECT_ROOT / "output_clips"
            out_dir.mkdir(parents=True, exist_ok=True)
            mp4_path = out_dir / f"{ep_date}_youtube_short.mp4"
        else:
            mp4_path = Path(tmp_dir_obj.name) / f"{ep_date}_youtube_short.mp4"

        clip_info = build_daily_short_video(
            episode_date=ep_date,
            config=config,
            output_mp4_path=mp4_path,
            save_previews=args.dry_run and args.keep_video,
        )

        logger.info(f"📌 YouTube Shorts 標題: {clip_info['youtube_title']}")
        logger.info(f"⏱️ 短片長度: {clip_info['duration_seconds']} 秒 (段落 {clip_info['start_seg']}..{clip_info['end_seg']})")

        if args.dry_run:
            logger.info("🧪 --dry-run 模式：略過實際上傳。說明欄預覽如下：\n" + clip_info["youtube_description"])
            return 0

        upload_res = upload_video_to_youtube(
            video_path=mp4_path,
            title=clip_info["youtube_title"],
            description=clip_info["youtube_description"],
            tags=clip_info["youtube_tags"],
            category_id=str(yt_cfg.get("category_id", "27")),
            privacy_status=str(yt_cfg.get("privacy_status", "public")),
            made_for_kids=bool(yt_cfg.get("made_for_kids", False)),
            default_language="zh-TW",
        )
        logger.info(f"✅ 本日 YouTube Shorts 自動導流發布完成：{upload_res['shorts_url']}")
        return 0
    finally:
        # 確保暫存影片檔與分鏡圖全數銷毀，絕不佔用 GitHub Repo 空間
        tmp_dir_obj.cleanup()
        if not args.keep_video:
            logger.info("🧹 已自動清理暫存短片檔案（0 byte 寫入 Git）。")


if __name__ == "__main__":
    sys.exit(main())
