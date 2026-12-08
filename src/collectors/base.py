from abc import ABC, abstractmethod
import html
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Set
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)

_EN_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "how", "why", "what",
    "when", "where", "who", "will", "can", "about", "into", "over", "after",
    "new", "more", "out", "just", "all", "its", "one", "two", "their", "they",
    "news", "today", "says", "said", "study", "scientists", "found",
}


def clean_html(raw_html: str) -> str:
    """移除 HTML 標籤並還原實體字元。"""
    if not raw_html:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw_html)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_url(url: str) -> str:
    """正規化 URL（移除追蹤參數如 ?at_medium=RSS、尾端斜線），供跨日精準比對是否已播過。"""
    u = (url or "").strip()
    if not u or not u.startswith("http"):
        return ""
    try:
        parts = urlsplit(u)
        path = parts.path.rstrip("/")
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, "", ""))
    except Exception:
        return u.rstrip("/").lower()


def extract_similarity_tokens(text: str) -> Set[str]:
    """
    萃取中英文標題的核心語意特徵 Token（中文取 2-gram、英文取長度 >= 3 的實詞，去除停用詞），
    用來抓出「不同媒體改寫標題但講同一件事」的重複新聞（例如貓咪藍莓鑽紙箱、蠍子毛髮呼吸檢測）。
    """
    if not text:
        return set()
    low = text.lower()
    tokens: Set[str] = set()

    # 英文實詞
    for w in re.findall(r"[a-z]{3,}", low):
        if w not in _EN_STOPWORDS:
            # 簡易詞幹歸一（移除複數 s）
            stem = w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w
            tokens.add(stem)

    # 中文連續字元取 2-gram
    for zh_run in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(zh_run) == 1:
            continue
        for i in range(len(zh_run) - 1):
            tokens.add(zh_run[i : i + 2])

    return tokens


def titles_are_too_similar(title_a: str, title_b: str) -> bool:
    """
    判斷兩則標題是否描述同一個事件或高度重複：
    - 中文/英文共同實詞重疊率 >= 0.38，或至少命中 3 個以上核心特徵 Token（例如 '貓咪','藍莓','紙箱' 或 'scorpion','hair','breathing'）即判定為重複！
    """
    if not title_a or not title_b:
        return False
    t_a = re.sub(r"\W+", "", title_a).lower()
    t_b = re.sub(r"\W+", "", title_b).lower()
    if not t_a or not t_b:
        return False
    if t_a == t_b or (len(t_a) >= 8 and t_a in t_b) or (len(t_b) >= 8 and t_b in t_a):
        return True

    toks_a = extract_similarity_tokens(title_a)
    toks_b = extract_similarity_tokens(title_b)
    if not toks_a or not toks_b:
        return False

    overlap = toks_a & toks_b
    min_len = min(len(toks_a), len(toks_b))
    overlap_ratio = len(overlap) / max(1, min_len)

    # 英文短標題（如 4~7 個實詞）只要命中 2 個以上關鍵實詞且比例 >= 0.45，或任意標題命中 >= 4 個共同 Token 且比例 >= 0.32
    if overlap_ratio >= 0.42 and len(overlap) >= 2:
        return True
    if len(overlap) >= 4 and overlap_ratio >= 0.28:
        return True
    return False


def load_recent_episode_history(
    project_root: Path | None = None,
    lookback_episodes: int = 21,
) -> Dict[str, Any]:
    """
    掃描最近 N 集的 `docs/episodes/*.json` 與 `data/used_topics.json`，
    建立全來源跨日防重複索引（包含 topic_ids、normalized URLs、歷史標題清單與近期單集摘要）。
    """
    root = project_root or Path(__file__).resolve().parent.parent.parent
    episodes_dir = root / "docs" / "episodes"
    used_file = root / "data" / "used_topics.json"

    used_ids: Set[str] = set()
    used_urls: Set[str] = set()
    used_titles: List[str] = []
    recent_summaries: List[str] = []

    if episodes_dir.exists():
        ep_files = sorted(episodes_dir.glob("*.json"), reverse=True)[:lookback_episodes]
        for ef in ep_files:
            try:
                ep = json.loads(ef.read_text(encoding="utf-8"))
            except Exception:
                continue
            ep_date = ep.get("date", ef.stem)
            ep_title = str(ep.get("episode_title") or "").strip()
            ep_summary = str(ep.get("episode_summary") or "").strip()

            # 略過純示範集（避免示範集的章魚冷知識阻擋真實新聞）
            if "示範集" in ep_title:
                continue

            for tid in ep.get("used_topic_ids") or []:
                if tid:
                    tid_clean = str(tid).strip()
                    used_ids.add(tid_clean)
                    # 同時相容歷史紀錄中重複前綴 gnews:gnews:
                    if tid_clean.startswith("gnews:gnews:"):
                        used_ids.add(tid_clean[len("gnews:"):])

            link_titles: List[str] = []
            for link in ep.get("selected_links") or []:
                if not isinstance(link, dict):
                    continue
                lt = str(link.get("title") or "").strip()
                lu = normalize_url(str(link.get("url") or ""))
                if lu:
                    used_urls.add(lu)
                if lt:
                    used_titles.append(lt)
                    link_titles.append(lt)

            if ep_title:
                used_titles.append(ep_title)
            if ep_summary:
                # 也把單集簡介切句納入比對（防止只看連結標題時漏掉中文改寫）
                used_titles.append(ep_summary)

            summary_line = f"- {ep_date}：《{ep_title}》"
            if link_titles:
                summary_line += "（包含：" + " / ".join(link_titles[:3]) + "）"
            recent_summaries.append(summary_line)

    if used_file.exists():
        try:
            u_items = json.loads(used_file.read_text(encoding="utf-8"))
            if isinstance(u_items, list):
                for item in u_items:
                    tid = str(item.get("topic_id") or "").strip()
                    title = str(item.get("title") or "").strip()
                    if tid:
                        used_ids.add(tid)
                    if title:
                        used_titles.append(title)
        except Exception:
            pass

    return {
        "used_ids": used_ids,
        "used_urls": used_urls,
        "used_titles": used_titles,
        "recent_summaries": recent_summaries[:14],
    }


def is_topic_already_covered(topic: Dict[str, Any], history: Dict[str, Any] | None) -> bool:
    """檢查候選題材是否與近期已播過的單集重複（URL、topic_id 或中英文標題語意高度相似）。"""
    if not history:
        return False

    tid = str(topic.get("topic_id") or "").strip()
    if tid and tid in history.get("used_ids", set()):
        return True

    norm_u = normalize_url(str(topic.get("url") or ""))
    if norm_u and norm_u in history.get("used_urls", set()):
        return True

    title = str(topic.get("title") or "").strip()
    if title:
        for past_title in history.get("used_titles", []):
            if titles_are_too_similar(title, past_title):
                return True

    return False


def is_topic_safe_for_audience(
    title: str,
    summary: str,
    exclude_keywords: List[str] | None = None,
) -> bool:
    """
    依 config.yaml 的 sources.safety_filter.exclude_keywords 過濾不適合 11 歲孩童的沉重、暴力、政治或成人話題。
    若包含任一排除關鍵字則回傳 False。
    """
    if not exclude_keywords:
        return True
    combined = f"{title} {summary}".lower()
    for kw in exclude_keywords:
        kw_clean = str(kw).strip().lower()
        if not kw_clean:
            continue
        if re.fullmatch(r"[a-z0-9\s\-]+", kw_clean):
            if re.search(rf"\b{re.escape(kw_clean)}\b", combined):
                return False
        else:
            if kw_clean in combined:
                return False
    return True


class BaseCollector(ABC):
    """
    所有資料蒐集外掛（Collector）的統一基底類別。
    任何新來源只需繼承此類別並實作 collect()，回傳統一結構的 Topic 字典清單，
    即可透過 config.yaml 參數化掛載進 Podcast 每日自動化流程。
    """

    collector_type: str = "base"

    def __init__(self, collector_cfg: Dict[str, Any], global_config: Dict[str, Any] | None = None):
        self.cfg = collector_cfg or {}
        self.global_config = global_config or {}
        self.name = self.cfg.get("name", self.collector_type)
        self.pick_quota = int(self.cfg.get("pick_quota", 1))

    @abstractmethod
    def collect(self) -> List[Dict[str, Any]]:
        raise NotImplementedError
