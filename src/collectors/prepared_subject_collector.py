from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import random
from typing import Any, Dict, List, Set
from src.collectors.base import BaseCollector

logger = logging.getLogger(__name__)


def _resolve_path(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (project_root / p)


def load_json_list(path: Path) -> List[Dict[str, Any]]:
    """安全讀取 JSON 清單檔案，若檔案不存在則回傳空陣列。"""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("topics"), list):
            return data["topics"]
        return []
    except Exception as e:
        logger.warning(f"讀取 JSON 檔案失敗 ({path}): {e}")
        return []


def save_json_list(path: Path, items: List[Dict[str, Any]]) -> None:
    """將清單格式化寫入 JSON 檔案。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_used_topic_keys(used_file: Path) -> tuple[Set[str], Set[str]]:
    """讀取 data/used_topics.json 內所有已完成題目的 topic_id 與 title 集合。"""
    used_items = load_json_list(used_file)
    used_ids: Set[str] = set()
    used_titles: Set[str] = set()
    for item in used_items:
        tid = str(item.get("topic_id") or "").strip()
        title = str(item.get("title") or "").strip()
        if tid:
            used_ids.add(tid)
        if title:
            used_titles.add(title)
    return used_ids, used_titles


class PreparedSubjectCollector(BaseCollector):
    """
    【第二階段：預選題目庫抽取器 (Stage 2)】
    從第一階段（如 textbook_subject_analyzer 或自訂 subject_analyzer / 手動新增）
    預先整理好的 JSON 檔案中抽取尚未製作的題目，並自動過濾掉已存在於 data/used_topics.json 的題目。
    當單集製作完成後，由 move_used_topics() 將實際選用的題目正式移動到 data/used_topics.json。
    """

    collector_type = "prepared_subject"

    def collect(self) -> List[Dict[str, Any]]:
        project_root = Path(__file__).resolve().parent.parent.parent
        prepared_files = self.cfg.get("prepared_files")
        if not prepared_files:
            single = self.cfg.get("prepared_file", "data/prepared_textbook_topics.json")
            prepared_files = [single]

        used_file = _resolve_path(
            self.cfg.get("used_topics_file", "data/used_topics.json"),
            project_root,
        )
        subjects_filter = set(self.cfg.get("subjects", []) or [])
        selection_mode = str(self.cfg.get("selection_mode", "random")).lower()
        max_candidates = int(self.cfg.get("max_candidates", 3))

        used_ids, used_titles = get_used_topic_keys(used_file)

        pool: List[Dict[str, Any]] = []
        for pf in prepared_files:
            pf_path = _resolve_path(pf, project_root)
            if not pf_path.exists():
                logger.warning(
                    f"[{self.name}] 找不到預選題目檔案: {pf_path} "
                    f"(請先執行 python run_subject_analyzer.py 建立第一階段預選題庫)"
                )
                continue
            items = load_json_list(pf_path)
            for item in items:
                tid = str(item.get("topic_id") or "").strip()
                title = str(item.get("title") or "").strip()
                if not title:
                    continue
                if (tid and tid in used_ids) or (title in used_titles):
                    continue
                subject = str(item.get("subject") or "").strip()
                if subjects_filter and subject and subject not in subjects_filter:
                    continue

                entry = dict(item)
                entry["_source_file"] = str(pf_path)
                pool.append(entry)

        if not pool:
            logger.warning(f"[{self.name}] 預選題庫中已無可用的未製作題目！")
            return []

        # 【手動指定 / 高優先權插隊機制】
        # 只要是手動新增 (origin == "manual") 或 priority >= 100 的題目，無論 selection_mode 為何，
        # 一律優先排隊並標記 must_include=True（依 priority 高到低、建立時間先到後 FIFO 順序依序製作）
        pinned_pool = [
            x
            for x in pool
            if str(x.get("origin") or "").lower() == "manual"
            or int(x.get("priority", 50)) >= 100
        ]
        regular_pool = [x for x in pool if x not in pinned_pool]

        pinned_pool.sort(
            key=lambda x: (-int(x.get("priority", 100)), str(x.get("created_at_utc") or ""))
        )

        if selection_mode == "random":
            random.shuffle(regular_pool)
        elif selection_mode == "priority":
            regular_pool.sort(key=lambda x: int(x.get("priority", 50)), reverse=True)
        # "sequential" 則保持原本檔案順序

        # 若有手動置頂題目，直接送出符合 pick_quota 數量的置頂題目（避免混入其他普通題稀釋 Gemini 選擇）
        if pinned_pool:
            pinned_take = max(1, self.pick_quota)
            chosen_pinned = pinned_pool[:pinned_take]
            chosen = chosen_pinned
            if len(chosen) < self.pick_quota:
                chosen = chosen + regular_pool[: max(0, self.pick_quota - len(chosen))]
            logger.info(
                f"[{self.name}] ⭐ 偵測到 {len(pinned_pool)} 題手動指定/高優先權題目，本集鎖定優先製作："
                + " / ".join(x["title"] for x in chosen_pinned)
            )
        else:
            chosen = regular_pool[:max_candidates]

        pinned_ids = {str(x.get("topic_id") or "") for x in pinned_pool}
        results: List[Dict[str, Any]] = []
        for idx, item in enumerate(chosen):
            tid = str(item.get("topic_id") or f"prepared:{idx}:{item['title'][:16]}").strip()
            category = item.get("category", "預選知識庫")
            subject = item.get("subject", "")
            grade = item.get("grade", "")
            source_label = category
            if subject:
                source_label = f"{category}｜{subject}" + (f" ({grade})" if grade else "")

            # 將預選題目中的延伸角度、關鍵字或提問整理進 top_comments，方便李子與小蜜深入聊滿 2 分鐘
            angles = item.get("talking_points", []) or item.get("angles", []) or []
            en_keywords = item.get("english_keywords", []) or []
            comment_hints = list(angles)
            if en_keywords:
                comment_hints.append(f"建議融入的道地英文關鍵詞: {', '.join(en_keywords)}")

            is_pinned = tid in pinned_ids
            results.append(
                {
                    "topic_id": tid,
                    "collector_type": self.collector_type,
                    "collector_name": self.name,
                    "pick_quota": self.pick_quota,
                    "must_include": is_pinned,
                    "source": source_label,
                    "title": item["title"],
                    "summary": item.get("summary", ""),
                    "url": item.get("url", ""),
                    "permalink": "",
                    "score": int(item.get("priority", 900)),
                    "num_comments": len(comment_hints),
                    "top_comments": comment_hints,
                    "prepared_source_file": item.get("_source_file", ""),
                }
            )

        logger.info(
            f"[{self.name}] 從預選題庫（剩餘 {len(pool)} 題）抽取了 {len(results)} 題候選："
            + " / ".join(r["title"] for r in results)
        )
        return results


def move_topics_to_used(
    used_topics: List[Dict[str, Any]],
    used_topics_file: Path,
    episode_date: str,
    episode_title: str = "",
) -> int:
    """
    將本集實際已製作完成的「預選題目」從原本的 prepared_*.json 檔案中移除，
    並正式移動附加至 data/used_topics.json 中記錄完成日期與集數標題。
    """
    if not used_topics:
        return 0

    existing_used = load_json_list(used_topics_file)
    existing_ids = {str(x.get("topic_id") or "").strip() for x in existing_used}
    existing_titles = {str(x.get("title") or "").strip() for x in existing_used}

    # 按來源預選檔案分組，把對應的題目從 prepared 檔案移出
    by_file: Dict[Path, List[Dict[str, Any]]] = {}
    for topic in used_topics:
        src_file_str = topic.get("prepared_source_file", "")
        if not src_file_str:
            continue
        by_file.setdefault(Path(src_file_str), []).append(topic)

    moved_count = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for pf_path, targets in by_file.items():
        target_ids = {str(t.get("topic_id") or "").strip() for t in targets if t.get("topic_id")}
        target_titles = {str(t.get("title") or "").strip() for t in targets if t.get("title")}

        if not pf_path.exists():
            continue

        pending_items = load_json_list(pf_path)
        remaining_items: List[Dict[str, Any]] = []
        removed_originals: List[Dict[str, Any]] = []

        for item in pending_items:
            iid = str(item.get("topic_id") or "").strip()
            ititle = str(item.get("title") or "").strip()
            if (iid and iid in target_ids) or (ititle and ititle in target_titles):
                removed_originals.append(item)
            else:
                remaining_items.append(item)

        if removed_originals:
            save_json_list(pf_path, remaining_items)
            for orig in removed_originals:
                oid = str(orig.get("topic_id") or "").strip()
                otitle = str(orig.get("title") or "").strip()
                if (oid and oid in existing_ids) or (otitle and otitle in existing_titles):
                    continue
                record = dict(orig)
                record["used_date"] = episode_date
                record["episode_title"] = episode_title
                record["moved_at_utc"] = now_iso
                record["source_prepared_file"] = pf_path.name
                existing_used.append(record)
                if oid:
                    existing_ids.add(oid)
                if otitle:
                    existing_titles.add(otitle)
                moved_count += 1
                logger.info(
                    f"📦 已將完成題目「{otitle}」從 {pf_path.name} 移動至 {used_topics_file.name}！"
                )

    if moved_count > 0 or not used_topics_file.exists():
        save_json_list(used_topics_file, existing_used)

    return moved_count
