from datetime import datetime, timezone
from email.utils import format_datetime
import hashlib
import html
import json
import logging
import os
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List
from xml.sax.saxutils import escape

logger = logging.getLogger(__name__)


def ensure_podcast_cover(cover_path: Path, title: str) -> None:
    """確保存在符合 Apple Podcasts / Spotify 規範 (1600x1600 JPG) 的頻道封面圖。"""
    if cover_path.exists():
        return
    cover_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image, ImageDraw, ImageFont

        size = 1600
        img = Image.new("RGB", (size, size), color=(18, 24, 41))
        draw = ImageDraw.Draw(img)

        # 繪製漸層背景裝飾圓框與卡片
        draw.rounded_rectangle(
            [(80, 80), (size - 80, size - 80)],
            radius=64,
            fill=(28, 38, 66),
            outline=(99, 102, 241),
            width=8,
        )
        draw.ellipse([(480, 220), (920, 660)], fill=(79, 70, 229))
        # 繪製簡易麥克風圖示
        draw.rounded_rectangle([(640, 310), (760, 490)], radius=60, fill=(255, 255, 255))
        draw.arc([(600, 380), (800, 550)], start=0, end=180, fill=(255, 255, 255), width=18)
        draw.line([(700, 550), (700, 610)], fill=(255, 255, 255), width=18)
        draw.line([(630, 610), (770, 610)], fill=(255, 255, 255), width=18)

        font_large = ImageFont.load_default(size=68)
        font_sub = ImageFont.load_default(size=44)

        draw.text(
            (size // 2, 820),
            "DAILY BILINGUAL",
            fill=(255, 255, 255),
            anchor="mm",
            font=font_large,
        )
        draw.text(
            (size // 2, 920),
            "REDDIT & NEWS PODCAST",
            fill=(165, 180, 252),
            anchor="mm",
            font=font_large,
        )
        draw.text(
            (size // 2, 1060),
            "5-Min Chinese + English Highlights",
            fill=(203, 213, 225),
            anchor="mm",
            font=font_sub,
        )

        img.save(cover_path, format="JPEG", quality=92)
        logger.info(f"已自動建立預設 1400x1400 Podcast 封面圖: {cover_path}")
    except Exception as e:
        logger.warning(f"建立預設封面圖時發生警告: {e}")


def sync_versioned_cover(docs_dir: Path) -> str:
    """
    依據 docs/cover.jpg 的內容指紋（MD5 前 8 碼）產生帶版號的封面檔名（如 cover-363ed1e0.jpg），
    並自動清理舊版 cover-xxxxxxxx.jpg。
    目的：Spotify 與 Apple Podcasts 會以圖片網址檔名做長期快取，透過自動切換檔名可確保每次更換
    cover.jpg 後，各大 Podcast 平台都能立即辨識新網址並強制刷新封面！
    """
    master_cover = docs_dir / "cover.jpg"
    if not master_cover.exists():
        return "cover.jpg"

    digest = hashlib.md5(master_cover.read_bytes()).hexdigest()[:8]
    versioned_name = f"cover-{digest}.jpg"
    versioned_path = docs_dir / versioned_name

    if not versioned_path.exists() or versioned_path.stat().st_size != master_cover.stat().st_size:
        shutil.copy2(master_cover, versioned_path)
        logger.info(f"已產生防快取版本主封面: {versioned_path.name}")

    # 清理過期的舊版 cover-<8位hex>.jpg（絕不影響主檔 cover.jpg）
    for old_file in docs_dir.glob("cover-*.jpg"):
        if old_file.name != versioned_name and re.fullmatch(r"cover-[0-9a-f]{8}\.jpg", old_file.name):
            try:
                old_file.unlink()
                logger.info(f"已移除過期舊版封面快取檔: {old_file.name}")
            except OSError:
                pass

    return versioned_name


def format_duration_itunes(seconds: int) -> str:
    """將秒數轉為 HH:MM:SS 或 MM:SS 格式。"""
    mins, secs = divmod(max(1, int(seconds)), 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def build_episode_html_notes(ep: Dict[str, Any]) -> str:
    """產生顯示在 Podcast App (Show Notes) 裡的中英對照逐字稿與原文連結。"""
    parts: List[str] = []
    summary = ep.get("episode_summary", "")
    if summary:
        parts.append(f"<p>{html.escape(summary)}</p>")

    links = ep.get("selected_links", [])
    if links:
        parts.append("<h3>今日話題來源 (Sources)</h3><ul>")
        for link in links:
            t = html.escape(link.get("title", "Source"))
            u = html.escape(link.get("url", ""))
            if u:
                parts.append(f'<li><a href="{u}">{t}</a></li>')
            else:
                parts.append(f"<li>{t}</li>")
        parts.append("</ul>")

    segments = ep.get("segments", [])
    if segments:
        parts.append("<h3>中英雙語逐字稿 (Bilingual Transcript)</h3>")
        for idx, seg in enumerate(segments, start=1):
            zh = html.escape(seg.get("zh", ""))
            en = html.escape(seg.get("en", ""))
            spk_name = html.escape(seg.get("speaker_name") or seg.get("speaker") or "")
            spk_prefix = f"[{spk_name}] " if spk_name else ""
            parts.append(
                f"<p><strong>{idx}. {spk_prefix}</strong>{zh}<br/><em>{en}</em></p>"
            )

    return "\n".join(parts)


def prune_old_episodes(episodes_dir: Path, max_keep: int) -> List[Dict[str, Any]]:
    """讀取所有歷史單集 JSON 並依日期新到舊排序，若超過保留上限則自動清理舊檔。"""
    episodes_dir.mkdir(parents=True, exist_ok=True)
    json_files = sorted(episodes_dir.glob("*.json"), reverse=True)

    valid_episodes: List[Dict[str, Any]] = []
    for idx, jf in enumerate(json_files):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"讀取單集資訊失敗 ({jf}): {e}")
            continue

        mp3_file = episodes_dir / data.get("mp3_filename", f"{jf.stem}.mp3")
        ep_cover_name = data.get("cover_filename") or f"{jf.stem}.jpg"
        ep_cover_file = episodes_dir / ep_cover_name
        ep_vtt_name = data.get("transcript_vtt") or f"{jf.stem}.vtt"
        ep_vtt_file = episodes_dir / ep_vtt_name
        if idx >= max_keep:
            logger.info(f"清理超過保留上限 ({max_keep}) 的舊單集: {jf.stem}")
            jf.unlink(missing_ok=True)
            mp3_file.unlink(missing_ok=True)
            ep_cover_file.unlink(missing_ok=True)
            ep_vtt_file.unlink(missing_ok=True)
            continue

        if mp3_file.exists():
            valid_episodes.append(data)

    return valid_episodes


def update_feed_and_website(
    docs_dir: Path,
    config: Dict[str, Any],
) -> Path:
    """根據 docs/episodes 內的所有單集，重新產生符合 Apple/Spotify 標準的 feed.xml 與 index.html。"""
    pod_cfg = config.get("podcast", {})
    base_url = (
        os.environ.get("PODCAST_BASE_URL")
        or pod_cfg.get("base_url")
        or "https://YOUR_GITHUB_USERNAME.github.io/daily-bilingual-podcast"
    ).rstrip("/")
    email = (
        os.environ.get("PODCAST_EMAIL")
        or pod_cfg.get("email")
        or "your-email@example.com"
    ).strip()

    title = pod_cfg.get("title", "Reddit & News 每日五分鐘雙語精華")
    subtitle = pod_cfg.get("subtitle", "每天5分鐘，一句中文、一句英文")
    description = pod_cfg.get("description", subtitle)
    author = pod_cfg.get("author", "Daily Bilingual Podcast")
    language = pod_cfg.get("language", "zh-TW")
    category = pod_cfg.get("category", "News")
    subcategory = pod_cfg.get("subcategory", "Daily News")
    max_keep = int(pod_cfg.get("max_episodes_to_keep", 30))

    ensure_podcast_cover(docs_dir / "cover.jpg", title)
    cover_filename = sync_versioned_cover(docs_dir)

    episodes_dir = docs_dir / "episodes"
    episodes = prune_old_episodes(episodes_dir, max_keep=max_keep)

    feed_url = f"{base_url}/feed.xml"
    cover_url = f"{base_url}/{cover_filename}"
    new_feed_url = (
        os.environ.get("PODCAST_NEW_FEED_URL")
        or pod_cfg.get("new_feed_url")
        or ""
    ).strip()
    new_feed_xml = (
        f"    <itunes:new-feed-url>{escape(new_feed_url)}</itunes:new-feed-url>\n"
        if new_feed_url
        else ""
    )
    now_rfc2822 = format_datetime(datetime.now(timezone.utc))

    items_xml: List[str] = []
    for ep in episodes:
        ep_date = ep.get("date", "2026-01-01")
        ep_title = escape(ep.get("episode_title", f"Daily Bilingual ({ep_date})"))
        ep_summary = escape(ep.get("episode_summary", ""))
        mp3_filename = ep.get("mp3_filename", f"{ep_date}.mp3")
        mp3_url = f"{base_url}/episodes/{mp3_filename}"
        file_size = int(ep.get("file_size", 0))
        duration_str = format_duration_itunes(int(ep.get("duration_seconds", 300)))
        pub_date = ep.get("pub_date_rfc2822", now_rfc2822)
        guid = f"daily-bilingual-podcast-{ep_date}"
        html_notes = build_episode_html_notes(ep)

        ep_cover_filename = ep.get("cover_filename") or f"{ep_date}.jpg"
        ep_cover_tag = ""
        if (episodes_dir / ep_cover_filename).exists():
            ep_cover_url = f"{base_url}/episodes/{ep_cover_filename}"
            ep_cover_tag = f'\n      <itunes:image href="{escape(ep_cover_url)}"/>'

        ep_vtt_filename = ep.get("transcript_vtt") or f"{ep_date}.vtt"
        ep_transcript_tag = ""
        if (episodes_dir / ep_vtt_filename).exists():
            ep_vtt_url = f"{base_url}/episodes/{ep_vtt_filename}"
            ep_transcript_tag = (
                f'\n      <podcast:transcript url="{escape(ep_vtt_url)}" '
                f'type="text/vtt" language="{escape(language)}" rel="captions"/>'
            )

        items_xml.append(
            f"""    <item>
      <title>{ep_title}</title>
      <itunes:title>{ep_title}</itunes:title>
      <description>{ep_summary}</description>
      <itunes:summary>{ep_summary}</itunes:summary>
      <content:encoded><![CDATA[{html_notes}]]></content:encoded>
      <enclosure url="{escape(mp3_url)}" length="{file_size}" type="audio/mpeg"/>{ep_cover_tag}{ep_transcript_tag}
      <guid isPermaLink="false">{escape(guid)}</guid>
      <pubDate>{pub_date}</pubDate>
      <itunes:duration>{duration_str}</itunes:duration>
      <itunes:explicit>false</itunes:explicit>
      <itunes:episodeType>full</itunes:episodeType>
    </item>"""
        )

    joined_items = "\n".join(items_xml)
    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
     xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
     xmlns:podcast="https://podcastindex.org/namespace/1.0"
     xmlns:content="http://purl.org/rss/1.0/modules/content/"
     xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>{escape(title)}</title>
    <link>{escape(base_url)}/</link>
    <atom:link href="{escape(feed_url)}" rel="self" type="application/rss+xml"/>
{new_feed_xml}    <description>{escape(description)}</description>
    <itunes:subtitle>{escape(subtitle)}</itunes:subtitle>
    <itunes:summary>{escape(description)}</itunes:summary>
    <language>{escape(language)}</language>
    <itunes:author>{escape(author)}</itunes:author>
    <itunes:explicit>false</itunes:explicit>
    <itunes:type>episodic</itunes:type>
    <itunes:owner>
      <itunes:name>{escape(author)}</itunes:name>
      <itunes:email>{escape(email)}</itunes:email>
    </itunes:owner>
    <itunes:image href="{escape(cover_url)}"/>
    <image>
      <url>{escape(cover_url)}</url>
      <title>{escape(title)}</title>
      <link>{escape(base_url)}/</link>
    </image>
    <itunes:category text="{escape(category)}">
      <itunes:category text="{escape(subcategory)}"/>
    </itunes:category>
    <lastBuildDate>{now_rfc2822}</lastBuildDate>
{joined_items}
  </channel>
</rss>
"""

    feed_path = docs_dir / "feed.xml"
    feed_path.write_text(rss_xml, encoding="utf-8")
    logger.info(f"已更新 Podcast RSS Feed: {feed_path} (共 {len(episodes)} 集)")

    # 同步產生美觀的網頁版播放器與雙語逐字稿 (docs/index.html)
    generate_web_index(
        docs_dir=docs_dir,
        title=title,
        subtitle=subtitle,
        feed_url=feed_url,
        episodes=episodes,
        cover_filename=cover_filename,
    )
    # 防止 GitHub Pages 使用 Jekyll 忽略特定檔案
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    return feed_path


def generate_web_index(
    docs_dir: Path,
    title: str,
    subtitle: str,
    feed_url: str,
    episodes: List[Dict[str, Any]],
    cover_filename: str = "cover.jpg",
) -> None:
    """產生網站首頁，提供線上收聽、Spotify 同款即時滾動高亮雙語字幕、點句跳轉與 .vtt 下載。"""
    cards_html: List[str] = []
    for ep_idx, ep in enumerate(episodes):
        ep_date = html.escape(ep.get("date", ""))
        ep_title = html.escape(ep.get("episode_title", ""))
        ep_summary = html.escape(ep.get("episode_summary", ""))
        mp3_filename = html.escape(ep.get("mp3_filename", ""))
        duration_str = format_duration_itunes(int(ep.get("duration_seconds", 300)))

        # 建立 (segment_index, lang) -> (start_sec, end_sec) 查詢表供即時滾動字幕使用
        cue_map: Dict[tuple[int, str], tuple[float, float]] = {}
        for cue in ep.get("cues", []) or []:
            s_idx = int(cue.get("segment_index", -1))
            lang = str(cue.get("lang", "")).lower()
            if s_idx >= 0 and lang in ("zh", "en"):
                cue_map[(s_idx, lang)] = (
                    float(cue.get("start_ms", 0.0)) / 1000.0,
                    float(cue.get("end_ms", 0.0)) / 1000.0,
                )

        has_synced = bool(cue_map)
        transcript_rows: List[str] = []
        for idx_zero, seg in enumerate(ep.get("segments", [])):
            idx = idx_zero + 1
            zh = html.escape(seg.get("zh", ""))
            en = html.escape(seg.get("en", ""))
            spk_id = html.escape(str(seg.get("speaker") or ""))
            spk_name = html.escape(seg.get("speaker_name") or spk_id)
            badge_html = (
                f'<span class="spk spk-{spk_id.lower()}">{spk_name}</span> '
                if spk_name
                else ""
            )

            zh_attrs = ""
            if (idx_zero, "zh") in cue_map:
                st, ed = cue_map[(idx_zero, "zh")]
                zh_attrs = f' data-start="{st:.3f}" data-end="{ed:.3f}"'
            en_attrs = ""
            if (idx_zero, "en") in cue_map:
                st, ed = cue_map[(idx_zero, "en")]
                en_attrs = f' data-start="{st:.3f}" data-end="{ed:.3f}"'

            transcript_rows.append(
                f"""<div class="pair">
                  <div class="cue-line zh"{zh_attrs}><span class="num">{idx}.</span> {badge_html}<span class="cue-text">{zh}</span></div>
                  <div class="cue-line en"{en_attrs}><span class="cue-text">{en}</span></div>
                </div>"""
            )
        joined_transcript = "\n".join(transcript_rows)

        ep_cover_filename = ep.get("cover_filename") or f"{ep.get('date', '')}.jpg"
        cover_thumb_html = ""
        if ep_cover_filename and (docs_dir / "episodes" / ep_cover_filename).exists():
            cover_thumb_html = (
                f'<img class="ep-cover" src="episodes/{html.escape(ep_cover_filename)}" alt="{ep_title}" />'
            )

        ep_vtt_filename = ep.get("transcript_vtt") or f"{ep.get('date', '')}.vtt"
        vtt_link_html = ""
        if ep_vtt_filename and (docs_dir / "episodes" / ep_vtt_filename).exists():
            vtt_link_html = (
                f'<a class="vtt-btn" href="episodes/{html.escape(ep_vtt_filename)}" download>⬇️ 下載時間軸字幕 (.vtt)</a>'
            )

        live_caption_html = (
            '<div class="live-caption" aria-live="polite">'
            '<span class="live-dot"></span>'
            '<span class="live-text">按下播放即可顯示即時同步雙語字幕（點擊下方任一句可跳轉重聽）</span>'
            "</div>"
            if has_synced
            else ""
        )
        details_open = " open" if ep_idx == 0 and has_synced else ""
        summary_label = (
            f'✨ 即時同步雙語字幕 · 點擊句子可跳轉 ({len(ep.get("segments", []))} 組句子)'
            if has_synced
            else f'展開中英雙語逐字稿 ({len(ep.get("segments", []))} 組句子)'
        )

        cards_html.append(
            f"""
            <article class="card" data-synced="{str(has_synced).lower()}">
              <div class="card-head">
                {cover_thumb_html}
                <div class="card-info">
                  <div class="meta-row">
                    <span class="meta">{ep_date} · 長度 {duration_str}</span>
                    {vtt_link_html}
                  </div>
                  <h2>{ep_title}</h2>
                  <p class="summary">{ep_summary}</p>
                </div>
              </div>
              <audio controls preload="none" src="episodes/{mp3_filename}"></audio>
              {live_caption_html}
              <details{details_open}>
                <summary>{summary_label}</summary>
                <div class="transcript">
                  {joined_transcript}
                </div>
              </details>
            </article>
            """
        )

    joined_cards = "\n".join(cards_html) or "<p>尚無單集，請先執行產生腳本。</p>"

    index_html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)}</title>
  <link rel="alternate" type="application/rss+xml" title="{html.escape(title)}" href="feed.xml" />
  <style>
    :root {{
      --bg: #0f172a;
      --card: #1e293b;
      --accent: #6366f1;
      --sky: #38bdf8;
      --text: #f8fafc;
      --muted: #94a3b8;
    }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }}
    .container {{
      max-width: 820px;
      margin: 0 auto;
      padding: 40px 20px;
    }}
    header {{
      display: flex;
      gap: 24px;
      align-items: center;
      margin-bottom: 36px;
      flex-wrap: wrap;
    }}
    header img {{
      width: 120px;
      height: 120px;
      border-radius: 20px;
      box-shadow: 0 10px 25px rgba(0,0,0,0.4);
    }}
    h1 {{ margin: 0 0 8px 0; font-size: 1.8rem; }}
    .sub {{ color: var(--muted); margin: 0 0 14px 0; }}
    .rss-box {{
      background: rgba(99, 102, 241, 0.15);
      border: 1px solid var(--accent);
      padding: 10px 14px;
      border-radius: 10px;
      font-size: 0.9rem;
      display: inline-flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
    }}
    .rss-box code {{ color: #c7d2fe; word-break: break-all; }}
    .card {{
      background: var(--card);
      border-radius: 16px;
      padding: 24px;
      margin-bottom: 24px;
      box-shadow: 0 4px 16px rgba(0,0,0,0.25);
    }}
    .card-head {{
      display: flex;
      gap: 18px;
      align-items: flex-start;
      margin-bottom: 14px;
    }}
    .ep-cover {{
      width: 112px;
      height: 112px;
      border-radius: 14px;
      object-fit: cover;
      flex-shrink: 0;
      box-shadow: 0 6px 16px rgba(0,0,0,0.35);
    }}
    .card-info {{ flex: 1; min-width: 0; }}
    .meta-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 6px;
    }}
    .meta {{ color: var(--muted); font-size: 0.85rem; }}
    .vtt-btn {{
      font-size: 0.78rem;
      color: #bae6fd;
      background: rgba(56, 189, 248, 0.14);
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 999px;
      padding: 2px 10px;
      text-decoration: none;
      transition: background 0.18s;
    }}
    .vtt-btn:hover {{ background: rgba(56, 189, 248, 0.28); }}
    .card h2 {{ margin: 0 0 10px 0; font-size: 1.35rem; }}
    .summary {{ color: #cbd5e1; margin-bottom: 16px; }}
    audio {{ width: 100%; margin-bottom: 12px; }}
    .live-caption {{
      display: flex;
      align-items: center;
      gap: 10px;
      background: linear-gradient(135deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.92));
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 12px;
      padding: 12px 16px;
      margin-bottom: 14px;
      min-height: 28px;
      font-size: 1.04rem;
      font-weight: 500;
      color: #e2e8f0;
      transition: border-color 0.2s, box-shadow 0.2s;
    }}
    .live-caption.is-playing {{
      border-color: var(--sky);
      box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.18);
      color: #ffffff;
    }}
    .live-dot {{
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: #475569;
      flex-shrink: 0;
    }}
    .live-caption.is-playing .live-dot {{
      background: #22c55e;
      box-shadow: 0 0 8px #22c55e;
    }}
    details summary {{
      cursor: pointer;
      color: #a5b4fc;
      font-weight: 600;
      user-select: none;
    }}
    .transcript {{
      margin-top: 14px;
      border-top: 1px solid #334155;
      padding-top: 12px;
      max-height: 380px;
      overflow-y: auto;
      padding-right: 6px;
      scroll-behavior: smooth;
    }}
    .pair {{
      margin-bottom: 10px;
      padding-bottom: 8px;
      border-bottom: 1px dashed #334155;
    }}
    .cue-line {{
      padding: 6px 10px;
      border-radius: 8px;
      border-left: 3px solid transparent;
      transition: background 0.18s ease, border-color 0.18s ease, color 0.18s ease;
    }}
    .cue-line[data-start] {{
      cursor: pointer;
    }}
    .cue-line[data-start]:hover {{
      background: rgba(148, 163, 184, 0.14);
    }}
    .cue-line.active {{
      background: rgba(56, 189, 248, 0.2);
      border-left-color: var(--sky);
      color: #ffffff !important;
      font-weight: 600;
    }}
    .zh {{ font-weight: 500; color: #f1f5f9; }}
    .en {{ color: #93c5fd; font-size: 0.96rem; margin-top: 2px; }}
    .num {{ color: var(--muted); margin-right: 4px; }}
    .spk {{
      display: inline-block;
      font-size: 0.78rem;
      padding: 1px 8px;
      border-radius: 999px;
      margin-right: 6px;
      font-weight: 600;
      background: #334155;
      color: #e2e8f0;
    }}
    .spk-a {{ background: rgba(59, 130, 246, 0.25); color: #93c5fd; border: 1px solid rgba(59, 130, 246, 0.5); }}
    .spk-b {{ background: rgba(236, 72, 153, 0.25); color: #f9a8d4; border: 1px solid rgba(236, 72, 153, 0.5); }}
    .spk-c {{ background: rgba(16, 185, 129, 0.25); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.5); }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <img src="{html.escape(cover_filename)}" alt="Podcast Cover" />
      <div>
        <h1>{html.escape(title)}</h1>
        <p class="sub">{html.escape(subtitle)}</p>
        <div class="rss-box">
          <span>📡 Podcast RSS 訂閱網址：</span>
          <code>{html.escape(feed_url)}</code>
        </div>
      </div>
    </header>
    <main>
      {joined_cards}
    </main>
  </div>
  <script>
    (function () {{
      const cards = Array.from(document.querySelectorAll('article.card'));
      const allAudios = cards.map((c) => c.querySelector('audio')).filter(Boolean);

      cards.forEach((card) => {{
        const audio = card.querySelector('audio');
        const transcriptBox = card.querySelector('.transcript');
        const liveCaption = card.querySelector('.live-caption');
        const liveText = card.querySelector('.live-text');
        const details = card.querySelector('details');
        const cueEls = Array.from(card.querySelectorAll('.cue-line[data-start]'));
        if (!audio || cueEls.length === 0) return;

        const cues = cueEls.map((el) => ({{
          el,
          start: parseFloat(el.dataset.start),
          end: parseFloat(el.dataset.end),
          text: (el.querySelector('.cue-text') || el).textContent.trim(),
        }}));

        let activeIdx = -1;
        let rafId = null;

        function setActive(idx) {{
          if (idx === activeIdx) return;
          if (activeIdx >= 0 && cues[activeIdx]) {{
            cues[activeIdx].el.classList.remove('active');
          }}
          activeIdx = idx;
          if (idx >= 0 && cues[idx]) {{
            const activeEl = cues[idx].el;
            activeEl.classList.add('active');
            if (liveText) {{
              liveText.textContent = cues[idx].text;
            }}
            if (transcriptBox && details && details.open) {{
              const targetTop =
                activeEl.offsetTop -
                transcriptBox.offsetTop -
                transcriptBox.clientHeight / 2 +
                activeEl.clientHeight / 2;
              transcriptBox.scrollTo({{ top: Math.max(0, targetTop), behavior: 'smooth' }});
            }}
          }}
        }}

        function sync() {{
          const t = audio.currentTime;
          let found = -1;
          for (let i = 0; i < cues.length; i++) {{
            if (t >= cues[i].start - 0.05 && t <= cues[i].end + 0.25) {{
              found = i;
              break;
            }}
          }}
          if (found !== -1) {{
            setActive(found);
          }}
        }}

        function tick() {{
          sync();
          if (!audio.paused && !audio.ended) {{
            rafId = requestAnimationFrame(tick);
          }}
        }}

        audio.addEventListener('play', () => {{
          allAudios.forEach((other) => {{
            if (other !== audio && !other.paused) other.pause();
          }});
          if (details && !details.open) details.open = true;
          if (liveCaption) liveCaption.classList.add('is-playing');
          sync();
          if (rafId) cancelAnimationFrame(rafId);
          rafId = requestAnimationFrame(tick);
        }});

        audio.addEventListener('pause', () => {{
          if (liveCaption) liveCaption.classList.remove('is-playing');
          if (rafId) cancelAnimationFrame(rafId);
        }});

        audio.addEventListener('ended', () => {{
          if (liveCaption) liveCaption.classList.remove('is-playing');
          if (rafId) cancelAnimationFrame(rafId);
        }});

        audio.addEventListener('seeked', sync);
        audio.addEventListener('timeupdate', sync);

        cues.forEach((c) => {{
          c.el.addEventListener('click', () => {{
            audio.currentTime = Math.max(0, c.start);
            audio.play().catch(() => {{}});
            sync();
          }});
        }});
      }});
    }})();
  </script>
</body>
</html>
"""
    (docs_dir / "index.html").write_text(index_html, encoding="utf-8")
