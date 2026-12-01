"""
第一階段選題分析工具 (Stage 1 Subject Analyzer CLI)

用途：
1. 初始化內建的 100+ 則台灣國小教科書預選題庫至 data/prepared_textbook_topics.json
   （並自動建立 data/used_topics.json 追蹤已完成的題目）：
   python run_subject_analyzer.py --analyzer textbook --init

2. 使用 Gemini AI 自動發想擴充更多預選題目：
   python run_subject_analyzer.py --analyzer textbook --expand-ai 30 --focus "台灣生態與趣味歷史"

3. 手動加入您自己想聊的自訂題目（最高優先權）：
   python run_subject_analyzer.py --analyzer textbook --add-title "為什麼珍珠奶茶的珍珠是Q的？" --subject "自然科學" --summary "木薯粉澱粉糊化原理..."

4. 查看目前預選題庫與已完成題庫的統計狀態：
   python run_subject_analyzer.py --analyzer textbook --status
"""

import argparse
import logging
from pathlib import Path
import sys
from dotenv import load_dotenv
from src.analyzers import ANALYZER_REGISTRY
from src.collectors.prepared_subject_collector import load_json_list


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    setup_logging()
    logger = logging.getLogger("subject_analyzer")

    parser = argparse.ArgumentParser(
        description="第一階段預選題庫分析器：大量產出、AI 擴充或手動管理 Podcast 預選題目"
    )
    parser.add_argument(
        "--analyzer",
        type=str,
        default="textbook",
        choices=list(ANALYZER_REGISTRY.keys()),
        help="要執行的選題分析器類型 (預設: textbook)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="自訂輸出預選題目 JSON 檔案路徑 (預設依分析器設定，如 data/prepared_textbook_topics.json)",
    )
    parser.add_argument(
        "--init",
        action="store_true",
        help="載入該分析器內建的所有精選種子題目（自動去重，已存在或已完成的不重複寫入）",
    )
    parser.add_argument(
        "--expand-ai",
        type=int,
        default=0,
        help="使用 Gemini AI 額外發想指定數量的全新預選題目 (例如 --expand-ai 25)",
    )
    parser.add_argument(
        "--focus",
        type=str,
        default="",
        help="搭配 --expand-ai 使用，指定本次 AI 發想的聚焦主題方向",
    )
    parser.add_argument(
        "--add-title",
        type=str,
        default="",
        help="手動新增一筆預選題目標題",
    )
    parser.add_argument(
        "--subject",
        type=str,
        default="自訂主題",
        help="搭配 --add-title 使用，指定科目分類",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default="",
        help="搭配 --add-title 使用，填入核心知識與故事摘要",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="顯示目前預選題庫與 data/used_topics.json 的數量與科目分布",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    load_dotenv(project_root / ".env", override=True)

    analyzer_cls = ANALYZER_REGISTRY[args.analyzer]
    analyzer = analyzer_cls(
        output_file=args.output or None,
        project_root=project_root,
    )

    did_action = False

    if args.init:
        stats = analyzer.initialize_seed_bank()
        logger.info(
            f"種子題庫初始化完成：新增 {stats['added']} 題，略過重複 {stats['skipped']} 題，目前待製作 {stats['total_prepared']} 題。"
        )
        did_action = True

    if args.add_title:
        stats = analyzer.add_manual_topic(
            title=args.add_title,
            subject=args.subject,
            summary=args.summary,
        )
        logger.info(
            f"手動新增題目「{args.add_title}」完成 (目前待製作 {stats['total_prepared']} 題)。"
        )
        did_action = True

    if args.expand_ai > 0:
        stats = analyzer.expand_with_ai(
            count=args.expand_ai,
            focus_hint=args.focus,
        )
        logger.info(
            f"AI 擴充題庫完成：新增 {stats['added']} 題，略過重複 {stats['skipped']} 題，目前待製作 {stats['total_prepared']} 題。"
        )
        did_action = True

    if args.status or not did_action:
        prepared = load_json_list(analyzer.output_file)
        used = load_json_list(analyzer.used_topics_file)
        subject_counts: dict[str, int] = {}
        for item in prepared:
            subj = item.get("subject", "未分類")
            subject_counts[subj] = subject_counts.get(subj, 0) + 1

        logger.info("====================================================")
        logger.info(f"📚 預選題庫檔案: {analyzer.output_file} (待製作: {len(prepared)} 題)")
        for subj, cnt in sorted(subject_counts.items(), key=lambda x: -x[1]):
            logger.info(f"   - {subj}: {cnt} 題")
        logger.info(f"✅ 已完成題目庫: {analyzer.used_topics_file} (已完成: {len(used)} 題)")
        logger.info("====================================================")

    return 0


if __name__ == "__main__":
    sys.exit(main())
