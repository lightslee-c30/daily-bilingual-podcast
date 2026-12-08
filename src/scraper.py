import importlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Type
from src.collectors import COLLECTOR_REGISTRY, BaseCollector
from src.collectors.base import load_recent_episode_history, titles_are_too_similar
from src.collectors.prepared_subject_collector import move_topics_to_used

logger = logging.getLogger(__name__)


def resolve_collector_class(collector_type: str) -> Type[BaseCollector]:
    """
    依 config.yaml 中的 `type` 載入對應的資料蒐集外掛：
    1. 優先從內建 COLLECTOR_REGISTRY 尋找 (reddit_rss / google_news / prepared_subject)
    2. 若填入 Python 模組路徑 (例如 "src.collectors.my_custom:MyCollector")，支援動態載入自訂外掛！
    """
    if collector_type in COLLECTOR_REGISTRY:
        return COLLECTOR_REGISTRY[collector_type]

    if ":" in collector_type:
        mod_path, cls_name = collector_type.split(":", 1)
        module = importlib.import_module(mod_path.strip())
        cls = getattr(module, cls_name.strip())
        if not issubclass(cls, BaseCollector):
            raise TypeError(f"{collector_type} 必須繼承 BaseCollector")
        return cls

    raise ValueError(
        f"不支援的 collector 類型: '{collector_type}'。"
        f"可用內建類型: {list(COLLECTOR_REGISTRY.keys())}，或使用 'module.path:ClassName' 動態掛載。"
    )


def collect_daily_topics(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    【總調度中心】依 config.yaml 的 `sources.collectors` 依序呼叫所有啟用中的資料蒐集外掛。
    亦完整向下相容舊版僅設定 `sources.subreddits` / `sources.rss_feeds` 的設定檔。
    """
    sources_cfg = config.get("sources", {})
    lookback = int(sources_cfg.get("dedup_lookback_episodes", 21))
    recent_history = load_recent_episode_history(lookback_episodes=lookback)
    config["_recent_history"] = recent_history
    logger.info(
        f"已載入近期 {len(recent_history.get('recent_summaries', []))} 集播報歷史索引"
        f"（已記錄 {len(recent_history.get('used_urls', set()))} 筆連結、{len(recent_history.get('used_titles', []))} 則標題，將自動過濾重複舊聞）。"
    )

    collectors_cfg = sources_cfg.get("collectors")

    # 向下相容舊版設定檔格式
    if not collectors_cfg:
        collectors_cfg = [
            {
                "name": "Reddit 與國際科技新聞",
                "type": "reddit_rss",
                "enabled": True,
                "pick_quota": int(config.get("script", {}).get("stories_per_episode", 3)),
                "max_candidates": 15,
                "subreddits": sources_cfg.get("subreddits", []),
                "rss_feeds": sources_cfg.get("rss_feeds", []),
            }
        ]

    all_topics: List[Dict[str, Any]] = []
    for c_cfg in collectors_cfg:
        if not isinstance(c_cfg, dict) or not c_cfg.get("enabled", True):
            continue
        c_type = str(c_cfg.get("type", "")).strip()
        c_name = c_cfg.get("name", c_type)
        if not c_type:
            continue
        try:
            collector_cls = resolve_collector_class(c_type)
            collector = collector_cls(collector_cfg=c_cfg, global_config=config)
            items = collector.collect()
            # 跨來源再去重（防止 Reddit/RSS 與 Google News 同時抓到同一則爆紅新聞）
            for it in items:
                if not any(
                    titles_are_too_similar(it.get("title", ""), prev.get("title", ""))
                    for prev in all_topics
                ):
                    all_topics.append(it)
        except Exception as e:
            logger.error(f"執行資料蒐集外掛 [{c_name}] ({c_type}) 時發生錯誤: {e}")

    logger.info(f"所有已啟用的資料蒐集外掛執行完畢，合計彙整 {len(all_topics)} 則全新候選題材。")
    return all_topics


def finalize_used_prepared_topics(
    candidate_topics: List[Dict[str, Any]],
    script_data: Dict[str, Any],
    config: Dict[str, Any],
    episode_date: str,
) -> int:
    """
    在單集製作完成後，比對 Gemini 本集實際選用了哪些「預選題庫 (prepared_subject)」題目，
    並只將實際已製作完成的題目從預選檔移動至 `data/used_topics.json`。
    """
    prepared_candidates = [
        t for t in candidate_topics if t.get("collector_type") == "prepared_subject"
    ]
    if not prepared_candidates:
        return 0

    used_ids_from_llm = {
        str(tid).strip() for tid in (script_data.get("used_topic_ids") or []) if tid
    }

    # 組合整集標題、摘要與前幾句中文作為輔助比對文字（避免萬一 LLM 漏填 used_topic_ids）
    episode_title = script_data.get("episode_title", "")
    episode_summary = script_data.get("episode_summary", "")
    all_zh_text = " ".join(seg.get("zh", "") for seg in script_data.get("segments", []))
    combined_content = f"{episode_title} {episode_summary} {all_zh_text}"

    matched_topics: List[Dict[str, Any]] = []
    for cand in prepared_candidates:
        tid = str(cand.get("topic_id") or "").strip()
        title = str(cand.get("title") or "").strip()
        if tid and tid in used_ids_from_llm:
            matched_topics.append(cand)
            continue

        # 備援文字匹配：若標題核心關鍵詞（去掉問號冒號取前 6 字）出現在本集講稿中
        core_prefix = title.split("：")[0].split("？")[0].strip()
        if len(core_prefix) >= 4 and core_prefix[:6] in combined_content:
            matched_topics.append(cand)

    if not matched_topics:
        logger.info("本集未選用預選題庫中的題目，維持原預選題庫不變。")
        return 0

    project_root = Path(__file__).resolve().parent.parent
    used_file_str = "data/used_topics.json"
    for c_cfg in config.get("sources", {}).get("collectors", []) or []:
        if c_cfg.get("type") == "prepared_subject" and c_cfg.get("used_topics_file"):
            used_file_str = c_cfg["used_topics_file"]
            break

    used_file = Path(used_file_str)
    if not used_file.is_absolute():
        used_file = project_root / used_file

    return move_topics_to_used(
        used_topics=matched_topics,
        used_topics_file=used_file,
        episode_date=episode_date,
        episode_title=episode_title,
    )
