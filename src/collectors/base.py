from abc import ABC, abstractmethod
import html
import re
from typing import Any, Dict, List


def clean_html(raw_html: str) -> str:
    """移除 HTML 標籤並還原實體字元。"""
    if not raw_html:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw_html)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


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
        # 英文單字採用詞邊界比對，避免誤殺 (例如 "war" 不誤殺 "warm" / "award")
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
        """
        執行資料抓取，回傳統一格式的候選話題清單。
        每個元素建議包含欄位：
          - topic_id: str (唯一識別碼，供防重複追蹤使用)
          - collector_type: str (外掛類型，如 reddit_rss / google_news / prepared_subject)
          - collector_name: str (設定檔中顯示的來源群組名稱)
          - source: str (具體來源，如 "Google News (台灣熱議)" 或 "台灣國小教科書｜自然科學")
          - title: str (標題)
          - summary: str (內容摘要或延伸重點)
          - url: str (參考連結，知識庫類型可為空字串)
          - score: int (熱度或優先權重)
          - num_comments: int (討論數)
          - top_comments: List[str] (熱門網友回覆或討論亮點/延伸提問)
        """
        raise NotImplementedError
