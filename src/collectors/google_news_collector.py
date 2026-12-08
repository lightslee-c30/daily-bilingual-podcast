import logging
import re
import time
from typing import Any, Dict, List
from urllib.parse import quote_plus
import feedparser
import requests
from src.collectors.base import (
    BaseCollector,
    clean_html,
    is_topic_already_covered,
    is_topic_safe_for_audience,
    load_recent_episode_history,
    titles_are_too_similar,
)

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
}


def build_google_news_rss_url(
    query: str,
    hl: str = "zh-TW",
    gl: str = "TW",
    ceid: str = "TW:zh-Hant",
    when: str = "2d",
) -> str:
    """組合 Google News 搜尋 RSS 網址，支援地區語言與時間區間篩選（例如最近 2 天內）。"""
    q = query.strip()
    if when and "when:" not in q:
        q = f"{q} when:{when}"
    encoded_q = quote_plus(q)
    return f"https://news.google.com/rss/search?q={encoded_q}&hl={hl}&gl={gl}&ceid={ceid}"


def strip_publisher_suffix(title: str) -> tuple[str, str]:
    """從 Google News 標題分離純新聞標題與媒體名稱（例如 '標題 - 聯合新聞網'）。"""
    if " - " in title:
        parts = title.rsplit(" - ", 1)
        return parts[0].strip(), parts[1].strip()
    return title.strip(), ""


class GoogleNewsCollector(BaseCollector):
    """
    透過 Google News RSS 搜尋台灣與全球熱門趣味話題（包含社群熱議、冷知識、科技趣聞、職場生活等）。
    完全免登入、不需 API Key，且在 GitHub Actions 雲端環境下極度穩定。
    """

    collector_type = "google_news"

    def collect(self) -> List[Dict[str, Any]]:
        queries = self.cfg.get("queries", [])
        hl = self.cfg.get("hl", "zh-TW")
        gl = self.cfg.get("gl", "TW")
        ceid = self.cfg.get("ceid", "TW:zh-Hant")
        when = self.cfg.get("when", "2d")
        max_candidates = int(self.cfg.get("max_candidates", 6))

        if not queries:
            queries = [
                {"label": "台灣社群熱議", "query": "Threads OR 網友熱議 OR 爆紅 趣聞", "limit": 3},
                {"label": "科技與冷知識", "query": "AI 趣聞 OR 科學發現 OR 冷知識", "limit": 3},
            ]

        exclude_kws = (
            self.global_config.get("sources", {})
            .get("safety_filter", {})
            .get("exclude_keywords", [])
        )
        lookback = int(self.global_config.get("sources", {}).get("dedup_lookback_episodes", 21))
        history = self.global_config.get("_recent_history") or load_recent_episode_history(
            lookback_episodes=lookback
        )

        collected: List[Dict[str, Any]] = []
        seen_titles: List[str] = []
        filtered_count = 0
        repeat_count = 0

        for q_item in queries:
            if isinstance(q_item, str):
                label = q_item
                query_str = q_item
                limit = 3
            else:
                label = q_item.get("label") or q_item.get("query", "Google News")
                query_str = q_item.get("query", "")
                limit = int(q_item.get("limit", 3))

            if not query_str:
                continue

            rss_url = build_google_news_rss_url(
                query=query_str, hl=hl, gl=gl, ceid=ceid, when=when
            )
            logger.info(f"[{self.name}] 正在透過 Google News RSS 搜尋「{label}」...")
            try:
                resp = requests.get(rss_url, headers=HEADERS, timeout=12)
                if resp.status_code != 200:
                    logger.warning(f"Google News RSS ({label}) 回傳 HTTP {resp.status_code}")
                    continue
                feed = feedparser.parse(resp.text)
                added_for_query = 0
                for idx, entry in enumerate(feed.entries):
                    raw_title = entry.get("title", "").strip()
                    if not raw_title:
                        continue
                    pure_title, publisher = strip_publisher_suffix(raw_title)
                    norm_key = re.sub(r"\W+", "", pure_title)[:16].lower()
                    if not norm_key:
                        continue

                    # 1. 與本次已收入的其他新聞比對語意相似度（避免不同媒體報導同一件事重複出現）
                    if any(titles_are_too_similar(pure_title, st) for st in seen_titles):
                        continue

                    summary = clean_html(entry.get("summary", "") or entry.get("description", ""))
                    if len(summary) > 450:
                        summary = summary[:450] + "..."

                    # 2. 兒少安全濾網
                    if not is_topic_safe_for_audience(pure_title, summary, exclude_kws):
                        filtered_count += 1
                        continue

                    link = entry.get("link", "")
                    published = entry.get("published", "")

                    source_label = (
                        f"Google News｜{label} ({publisher})"
                        if publisher
                        else f"Google News｜{label}"
                    )
                    candidate = {
                        "topic_id": f"gnews:{norm_key}",
                        "collector_type": self.collector_type,
                        "collector_name": self.name,
                        "pick_quota": self.pick_quota,
                        "source": source_label,
                        "title": pure_title,
                        "summary": f"{summary} (發布時間: {published})" if published else summary,
                        "url": link,
                        "permalink": "",
                        "score": 800 - idx * 30,
                        "num_comments": 100 - idx * 5,
                        "top_comments": [],
                    }

                    # 3. 跨日防重複檢查：比對過去 21 集的 URL、topic_id 與中英文標題相似度
                    if is_topic_already_covered(candidate, history):
                        repeat_count += 1
                        continue

                    seen_titles.append(pure_title)
                    collected.append(candidate)
                    added_for_query += 1
                    if added_for_query >= limit:
                        break
            except Exception as e:
                logger.warning(f"抓取 Google News RSS ({label}) 失敗: {e}")
            time.sleep(1.0)

        selected = collected[:max_candidates]
        if filtered_count > 0:
            logger.info(f"[{self.name}] 已自動過濾 {filtered_count} 則不適合 11 歲聽眾的沉重或敏感新聞。")
        if repeat_count > 0:
            logger.info(f"[{self.name}] 已自動跳過 {repeat_count} 則近期已經播報過的重複舊聞。")
        logger.info(f"[{self.name}] 共蒐集到 {len(selected)} 則全新、輕鬆有趣的 Google News 話題候選。")
        return selected
