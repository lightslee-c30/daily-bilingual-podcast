import logging
import time
from typing import Any, Dict, List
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
    "User-Agent": "windows:daily-bilingual-podcast:v1.0.0 (by /u/daily_bilingual_pod)"
}

_REDDIT_JSON_BLOCKED = False


def fetch_top_comments(permalink_or_url: str, max_comments: int = 3) -> List[str]:
    """抓取 Reddit 文章底下的高讚熱門留言，支援 JSON 與 RSS 雙通道。"""
    if permalink_or_url.startswith("http"):
        base_post_url = permalink_or_url.rstrip("/")
    else:
        base_post_url = f"https://www.reddit.com{permalink_or_url}".rstrip("/")

    if not _REDDIT_JSON_BLOCKED:
        url = f"{base_post_url}.json?limit=10&sort=top"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and len(data) >= 2:
                    children = data[1].get("data", {}).get("children", [])
                    comments: List[str] = []
                    for child in children:
                        if child.get("kind") != "t1":
                            continue
                        c_data = child.get("data", {})
                        body = c_data.get("body", "").strip()
                        author = c_data.get("author", "")
                        if (
                            not body
                            or body in ("[deleted]", "[removed]")
                            or author == "AutoModerator"
                            or c_data.get("stickied", False)
                        ):
                            continue
                        if len(body) > 350:
                            body = body[:350] + "..."
                        comments.append(body)
                        if len(comments) >= max_comments:
                            break
                    if comments:
                        return comments
        except Exception as e:
            logger.debug(f"無法透過 JSON 抓取留言 ({base_post_url}): {e}")

    rss_url = f"{base_post_url}/.rss?limit={max_comments + 3}"
    try:
        resp = requests.get(rss_url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return []
        feed = feedparser.parse(resp.text)
        comments = []
        for entry in feed.entries[1:]:
            author = entry.get("author", "")
            if "AutoModerator" in author:
                continue
            body = clean_html(
                entry.get("summary", "") or entry.get("content", [{}])[0].get("value", "")
            )
            if not body or body in ("[deleted]", "[removed]"):
                continue
            if len(body) > 350:
                body = body[:350] + "..."
            comments.append(body)
            if len(comments) >= max_comments:
                break
        return comments
    except Exception as e:
        logger.debug(f"無法透過 RSS 抓取留言 ({base_post_url}): {e}")
        return []


def fetch_subreddit_json(subreddit: str, limit: int = 5) -> List[Dict[str, Any]]:
    """透過 Reddit JSON API 抓取熱門文章，若失敗則回傳空陣列以便切換至 RSS 備援。"""
    global _REDDIT_JSON_BLOCKED
    if _REDDIT_JSON_BLOCKED:
        return []
    url = f"https://www.reddit.com/r/{subreddit}/top.json?t=day&limit={limit + 5}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            logger.info(
                f"Reddit JSON API 回傳 {resp.status_code}，自動切換為 Reddit RSS 通道抓取 r/{subreddit}..."
            )
            if resp.status_code in (403, 429):
                _REDDIT_JSON_BLOCKED = True
            return []
        data = resp.json()
        children = data.get("data", {}).get("children", [])
        posts: List[Dict[str, Any]] = []
        for child in children:
            post = child.get("data", {})
            if post.get("stickied") or post.get("over_18"):
                continue
            title = post.get("title", "").strip()
            if not title:
                continue
            selftext = post.get("selftext", "").strip()
            if len(selftext) > 600:
                selftext = selftext[:600] + "..."
            permalink = post.get("permalink", "")
            score = post.get("score", 0)
            num_comments = post.get("num_comments", 0)

            posts.append(
                {
                    "topic_id": f"reddit:{subreddit}:{post.get('id', title[:24])}",
                    "source": f"Reddit r/{subreddit}",
                    "title": title,
                    "summary": selftext,
                    "url": f"https://www.reddit.com{permalink}" if permalink else post.get("url", ""),
                    "permalink": permalink,
                    "score": score,
                    "num_comments": num_comments,
                    "top_comments": [],
                }
            )
            if len(posts) >= limit:
                break
        return posts
    except Exception as e:
        logger.warning(f"抓取 Reddit JSON r/{subreddit} 發生錯誤: {e}")
        return []


def fetch_subreddit_rss(subreddit: str, limit: int = 5) -> List[Dict[str, Any]]:
    """當 Reddit JSON 被阻擋時，透過 Reddit RSS 抓取每日熱門文章。"""
    rss_url = f"https://www.reddit.com/r/{subreddit}/top/.rss?t=day&limit={limit}"
    try:
        resp = requests.get(rss_url, headers=HEADERS, timeout=12)
        if resp.status_code != 200:
            return []
        feed = feedparser.parse(resp.text)
        posts: List[Dict[str, Any]] = []
        for idx, entry in enumerate(feed.entries[:limit]):
            title = entry.get("title", "").strip()
            if not title:
                continue
            summary = clean_html(entry.get("summary", ""))
            if len(summary) > 500:
                summary = summary[:500] + "..."
            link = entry.get("link", "")
            posts.append(
                {
                    "topic_id": f"reddit_rss:{subreddit}:{idx}:{title[:20]}",
                    "source": f"Reddit r/{subreddit}",
                    "title": title,
                    "summary": summary,
                    "url": link,
                    "permalink": link,
                    "score": 1000 - idx * 50,
                    "num_comments": 200 - idx * 10,
                    "top_comments": [],
                }
            )
        return posts
    except Exception as e:
        logger.warning(f"抓取 Reddit RSS r/{subreddit} 發生錯誤: {e}")
        return []


def fetch_rss_feed(name: str, url: str, limit: int = 5) -> List[Dict[str, Any]]:
    """抓取一般新聞或 Hacker News RSS。"""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        if resp.status_code != 200:
            return []
        feed = feedparser.parse(resp.text)
        items: List[Dict[str, Any]] = []
        for idx, entry in enumerate(feed.entries[:limit]):
            title = entry.get("title", "").strip()
            if not title:
                continue
            summary = clean_html(entry.get("summary", "") or entry.get("description", ""))
            if len(summary) > 500:
                summary = summary[:500] + "..."
            items.append(
                {
                    "topic_id": f"rss:{name}:{idx}:{title[:20]}",
                    "source": name,
                    "title": title,
                    "summary": summary,
                    "url": entry.get("link", ""),
                    "permalink": "",
                    "score": 500,
                    "num_comments": 50,
                    "top_comments": [],
                }
            )
        return items
    except Exception as e:
        logger.warning(f"抓取 RSS {name} ({url}) 失敗: {e}")
        return []


class RedditRssCollector(BaseCollector):
    """抓取 Reddit 熱門看板與國際趣味科學/暖心新聞 RSS，具備跨日去重與多來源輪流抽樣機制。"""

    collector_type = "reddit_rss"

    def collect(self) -> List[Dict[str, Any]]:
        subreddits = self.cfg.get("subreddits", [])
        rss_feeds = self.cfg.get("rss_feeds", [])
        max_items = int(self.cfg.get("max_candidates", 8))

        exclude_kws = (
            self.global_config.get("sources", {})
            .get("safety_filter", {})
            .get("exclude_keywords", [])
        )
        lookback = int(self.global_config.get("sources", {}).get("dedup_lookback_episodes", 21))
        history = self.global_config.get("_recent_history") or load_recent_episode_history(
            lookback_episodes=lookback
        )

        # 按個別來源分桶收集，稍後採用 Round-Robin 交錯挑選，避免單一來源佔滿所有候選名額
        source_buckets: List[List[Dict[str, Any]]] = []
        filtered_unsafe = 0
        filtered_repeat = 0

        reddit_posts: List[Dict[str, Any]] = []
        for sub in subreddits:
            sub_name = sub.get("name")
            limit = int(sub.get("limit", 4))
            if not sub_name:
                continue
            logger.info(f"[{self.name}] 正在抓取 Reddit r/{sub_name} 熱門討論...")
            posts = fetch_subreddit_json(sub_name, limit=limit + 4)
            if not posts:
                posts = fetch_subreddit_rss(sub_name, limit=limit + 4)
            reddit_posts.extend(posts)
            time.sleep(0.4)

        reddit_posts.sort(
            key=lambda x: x.get("score", 0) + x.get("num_comments", 0) * 3,
            reverse=True,
        )

        fresh_reddit: List[Dict[str, Any]] = []
        for p in reddit_posts:
            if not is_topic_safe_for_audience(p.get("title", ""), p.get("summary", ""), exclude_kws):
                filtered_unsafe += 1
                continue
            if is_topic_already_covered(p, history):
                filtered_repeat += 1
                continue
            fresh_reddit.append(p)

        comment_fetched = 0
        if not _REDDIT_JSON_BLOCKED:
            for post in fresh_reddit:
                permalink = post.get("permalink")
                if permalink and comment_fetched < 4:
                    post["top_comments"] = fetch_top_comments(permalink, max_comments=3)
                    comment_fetched += 1
                    time.sleep(0.3)
        if fresh_reddit:
            source_buckets.append(fresh_reddit)

        # 針對每個 RSS 來源往後深挖 (最多掃描前 20 則)，自動略過過去已播過的舊文章
        for rss in rss_feeds:
            rss_name = rss.get("name", "News RSS")
            url = rss.get("url", "")
            if not url:
                continue
            logger.info(f"[{self.name}] 正在抓取新聞來源: {rss_name}...")
            items = fetch_rss_feed(rss_name, url, limit=20)
            fresh_items: List[Dict[str, Any]] = []
            for p in items:
                if not is_topic_safe_for_audience(p.get("title", ""), p.get("summary", ""), exclude_kws):
                    filtered_unsafe += 1
                    continue
                if is_topic_already_covered(p, history):
                    filtered_repeat += 1
                    continue
                fresh_items.append(p)
            if fresh_items:
                source_buckets.append(fresh_items)

        # Round-Robin 交錯挑選（確保 Science News Explores / Good News Network / BBC Science / Reddit 都能輪流登場）
        selected: List[Dict[str, Any]] = []
        bucket_ptrs = [0] * len(source_buckets)
        while len(selected) < max_items and source_buckets:
            progressed = False
            for b_idx, bucket in enumerate(source_buckets):
                while bucket_ptrs[b_idx] < len(bucket):
                    cand = bucket[bucket_ptrs[b_idx]]
                    bucket_ptrs[b_idx] += 1
                    # 本次候選清單內也做相似度去重
                    if any(titles_are_too_similar(cand.get("title", ""), s.get("title", "")) for s in selected):
                        continue
                    selected.append(cand)
                    progressed = True
                    break
                if len(selected) >= max_items:
                    break
            if not progressed:
                break

        if filtered_unsafe > 0:
            logger.info(f"[{self.name}] 已自動過濾 {filtered_unsafe} 則不適合 11 歲聽眾的沉重或成人話題。")
        if filtered_repeat > 0:
            logger.info(f"[{self.name}] 已自動跳過 {filtered_repeat} 則近期已經播報過的重複舊聞。")

        for item in selected:
            item["collector_type"] = self.collector_type
            item["collector_name"] = self.name
            item["pick_quota"] = self.pick_quota

        logger.info(f"[{self.name}] 共蒐集到 {len(selected)} 則全新、輕鬆有趣的國際話題候選。")
        return selected
