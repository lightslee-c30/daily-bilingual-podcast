from abc import ABC, abstractmethod
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Set
import requests
from src.audio_generator import get_gemini_api_keys
from src.collectors.prepared_subject_collector import (
    get_used_topic_keys,
    load_json_list,
    save_json_list,
)

logger = logging.getLogger(__name__)


def make_topic_id(prefix: str, title: str) -> str:
    """根據前綴與標題產生穩定唯一的 topic_id。"""
    digest = hashlib.md5(title.strip().encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


class BaseSubjectAnalyzer(ABC):
    """
    【第一階段：通用選題分析與預選庫建立器基底類別 (Stage 1)】
    設計目標：
    - 未來若需要針對任何新領域（例如：台灣國小教科書、歷史怪談、理財冷知識、心理學效應等）
      先進行大量選題與構思，只需繼承本類別建立新的 `*_subject_analyzer.py`。
    - 自動負責：與現有預選檔、以及 `data/used_topics.json` 去重合併、支援 AI 擴充構思、也支援手動新增題目！
    """

    analyzer_id: str = "generic"
    default_category: str = "精選專題"
    default_output_file: str = "data/prepared_subjects.json"

    def __init__(
        self,
        output_file: Path | str | None = None,
        used_topics_file: Path | str = "data/used_topics.json",
        project_root: Path | None = None,
    ):
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent
        out_path = Path(output_file or self.default_output_file)
        used_path = Path(used_topics_file)
        self.output_file = out_path if out_path.is_absolute() else (self.project_root / out_path)
        self.used_topics_file = used_path if used_path.is_absolute() else (self.project_root / used_path)

    @abstractmethod
    def get_seed_topics(self) -> List[Dict[str, Any]]:
        """回傳內建精選的初始選題清單（無須呼叫 API 即可快速初始化題庫）。"""
        raise NotImplementedError

    def build_ai_brainstorm_prompt(
        self,
        count: int,
        existing_titles: Set[str],
        focus_hint: str = "",
    ) -> str:
        """建立讓 Gemini 協助擴充新選題的提示詞（子類別可覆寫以客製化領域方向）。"""
        avoid_sample = list(existing_titles)[:60]
        avoid_block = "、".join(avoid_sample) if avoid_sample else "(尚無)"
        hint_line = f"本次特別聚焦方向：{focus_hint}\n" if focus_hint else ""
        return f"""你是頂尖的雙語 Podcast 節目企劃總監。
請為「{self.default_category}」單元構思 {count} 個非常適合做成「2 分鐘深度又有趣、且能引發主持人間頑皮吐槽與驚訝」的預選題目。
{hint_line}
請絕對避免與以下已存在的題目重複：
{avoid_block}

請嚴格輸出 JSON 陣列格式，每個元素包含：
[
  {{
    "subject": "分類科目（例如：自然科學 / 社會歷史 / 國語文 / 數學邏輯 / 生活常識）",
    "grade": "適合年級或難度（例如：國小高年級）",
    "title": "吸引人且具體的單元標題（10～24字）",
    "summary": "60～110字的深度核心知識與有趣反轉點（讓主持人有足夠素材講滿 2 分鐘）",
    "talking_points": [
      "切入角度或生活比喻 1",
      "容易被誤解的盲點或適合小蜜吐槽的槽點 2"
    ],
    "english_keywords": ["keyword1", "keyword2", "keyword3"],
    "priority": 80
  }}
]
"""

    def normalize_topic(self, raw: Dict[str, Any], origin: str = "seed") -> Dict[str, Any]:
        """將原始題目正規化為 Stage 2 PreparedSubjectCollector 可直接讀取的標準格式。"""
        title = str(raw.get("title") or "").strip()
        tid = str(raw.get("topic_id") or make_topic_id(self.analyzer_id, title)).strip()
        return {
            "topic_id": tid,
            "analyzer": self.analyzer_id,
            "category": raw.get("category") or self.default_category,
            "subject": str(raw.get("subject") or "綜合").strip(),
            "grade": str(raw.get("grade") or "").strip(),
            "title": title,
            "summary": str(raw.get("summary") or "").strip(),
            "talking_points": list(raw.get("talking_points") or []),
            "english_keywords": list(raw.get("english_keywords") or []),
            "priority": int(raw.get("priority", 80)),
            "origin": origin,
            "created_at_utc": raw.get("created_at_utc") or datetime.now(timezone.utc).isoformat(),
        }

    def merge_into_prepared_file(
        self,
        new_topics: List[Dict[str, Any]],
        origin: str = "seed",
    ) -> Dict[str, int]:
        """
        將新產生的題目去重後合併寫入預選題目檔案，並確保建立 data/used_topics.json。
        會同時避開「已在預選檔中的題目」與「已在 data/used_topics.json 完成的題目」。
        """
        if not self.used_topics_file.exists():
            save_json_list(self.used_topics_file, [])

        existing_prepared = load_json_list(self.output_file)
        used_ids, used_titles = get_used_topic_keys(self.used_topics_file)

        seen_ids = {str(x.get("topic_id") or "").strip() for x in existing_prepared} | used_ids
        seen_titles = {str(x.get("title") or "").strip() for x in existing_prepared} | used_titles

        added = 0
        skipped = 0
        for raw in new_topics:
            item = self.normalize_topic(raw, origin=origin)
            if not item["title"]:
                skipped += 1
                continue
            if item["topic_id"] in seen_ids or item["title"] in seen_titles:
                skipped += 1
                continue
            existing_prepared.append(item)
            seen_ids.add(item["topic_id"])
            seen_titles.add(item["title"])
            added += 1

        save_json_list(self.output_file, existing_prepared)
        logger.info(
            f"[{self.analyzer_id}] 預選題庫更新完成 -> {self.output_file} "
            f"(新增 {added} 題, 跳過重複 {skipped} 題, 目前待製作共 {len(existing_prepared)} 題)"
        )
        return {
            "added": added,
            "skipped": skipped,
            "total_prepared": len(existing_prepared),
        }

    def initialize_seed_bank(self) -> Dict[str, int]:
        """將內建大量精選題目寫入預選檔案（已存在或已使用過的不會重複加入）。"""
        seeds = self.get_seed_topics()
        return self.merge_into_prepared_file(seeds, origin="seed")

    def add_manual_topic(
        self,
        title: str,
        subject: str = "自訂主題",
        summary: str = "",
        grade: str = "",
        talking_points: List[str] | None = None,
        english_keywords: List[str] | None = None,
        priority: int = 100,
    ) -> Dict[str, int]:
        """手動新增單筆自訂預選題目（預設 priority=100 高優先權）。"""
        item = {
            "subject": subject,
            "grade": grade,
            "title": title,
            "summary": summary or f"關於「{title}」的深度解析與生活趣味延伸。",
            "talking_points": talking_points or [],
            "english_keywords": english_keywords or [],
            "priority": priority,
        }
        return self.merge_into_prepared_file([item], origin="manual")

    def expand_with_ai(
        self,
        count: int = 20,
        focus_hint: str = "",
        model_name: str = "gemini-2.5-flash",
    ) -> Dict[str, int]:
        """使用 Gemini API 自動構思更多不重複的預選題目並寫入預選檔案。"""
        api_keys = get_gemini_api_keys()
        if not api_keys:
            raise ValueError("找不到有效的 GEMINI_API_KEY，無法使用 AI 擴充預選題目。")

        existing_prepared = load_json_list(self.output_file)
        _, used_titles = get_used_topic_keys(self.used_topics_file)
        existing_titles = {str(x.get("title") or "").strip() for x in existing_prepared} | used_titles

        prompt = self.build_ai_brainstorm_prompt(
            count=count,
            existing_titles=existing_titles,
            focus_hint=focus_hint,
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.85,
            },
        }
        resp = None
        for k_idx, api_key in enumerate(api_keys):
            resp = requests.post(
                url,
                headers={"x-goog-api-key": api_key},
                json=payload,
                timeout=90,
            )
            if resp.status_code == 200:
                break
            logger.warning(f"AI 選題擴充 Key#{k_idx + 1} HTTP {resp.status_code}，切換下一把 Key...")

        if not resp or resp.status_code != 200:
            raise RuntimeError(
                f"Gemini AI 選題擴充失敗 (HTTP {resp.status_code if resp else 'N/A'})"
            )

        raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        generated = json.loads(raw_text)
        if not isinstance(generated, list):
            raise RuntimeError("Gemini 回傳的選題格式不是 JSON 陣列。")

        return self.merge_into_prepared_file(generated, origin="ai_brainstorm")
