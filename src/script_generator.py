from datetime import datetime
import json
import logging
import os
import re
import time
from typing import Any, Dict, List
import requests
from src.audio_generator import get_gemini_api_keys
from src.collectors.base import load_recent_episode_history

logger = logging.getLogger(__name__)


def build_script_response_schema(valid_speaker_ids: List[str]) -> Dict[str, Any]:
    """
    定義 Gemini API 原生 Structured Outputs 的 responseSchema，
    在 Token 解碼階段就強制約束合法 JSON 語法，徹底杜絕 JSONDecodeError (Expecting ':' delimiter 等錯誤)。
    """
    speaker_schema: Dict[str, Any] = {"type": "STRING"}
    if valid_speaker_ids:
        speaker_schema["enum"] = valid_speaker_ids

    return {
        "type": "OBJECT",
        "properties": {
            "episode_title": {"type": "STRING"},
            "episode_summary": {"type": "STRING"},
            "cover_prompt": {"type": "STRING"},
            "used_topic_ids": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
            "selected_links": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "title": {"type": "STRING"},
                        "url": {"type": "STRING"},
                    },
                    "required": ["title", "url"],
                },
            },
            "segments": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "speaker": speaker_schema,
                        "zh": {"type": "STRING"},
                        "en": {"type": "STRING"},
                    },
                    "required": ["speaker", "zh", "en"],
                },
            },
        },
        "required": [
            "episode_title",
            "episode_summary",
            "cover_prompt",
            "used_topic_ids",
            "selected_links",
            "segments",
        ],
    }


def parse_json_safely(raw_text: str) -> Dict[str, Any]:
    """容錯解析 Gemini 回傳的 JSON 文字（自動清理 Markdown 圍欄與尾端多餘逗號）。"""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # 擷取最外層 { ... } 並移除尾端多餘逗號 (trailing commas) 後再嘗試一次
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            candidate = cleaned[start : end + 1]
            candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
            return json.loads(candidate)
        raise


DEFAULT_VARIANT_WORD_REPLACEMENTS = {
    "沈在": "沉在",
    "沈入": "沉入",
    "沈沒": "沉沒",
    "沈船": "沉船",
    "沈重": "沉重",
    "沈睡": "沉睡",
    "沈底": "沉底",
    "下沈": "下沉",
    "浮沈": "浮沉",
    "深沈": "深沉",
    "低沈": "低沉",
    "沈默": "沉默",
    "沈澱": "沉澱",
    "沈思": "沉思",
    "沈迷": "沉迷",
    "沈浸": "沉浸",
    "沈靜": "沉靜",
    "沈著": "沉著",
    "沈積": "沉積",
    "沈降": "沉降",
    "着": "著",
}


def clean_zh_transcript_text(text: str, script_cfg: Dict[str, Any] | None = None) -> str:
    """
    對輸出的中文講稿進行語助詞與異體字清理（確保送交 TTS 語音合成與寫入逐字稿前皆已替換）：
    1. 異體字詞組正規化（例如「沈在海底」➔「沉在海底」，防止 TTS 誤讀姓氏音 ㄕㄣˇ）
    2. 語句末端（含句尾標點符號前）若出現「耶」則改為「噢」
    3. 出現「囉」皆改為「喽」
    亦支援從 config.yaml 的 script.text_cleanup 動態擴充自訂替換規則。
    """
    if not text:
        return text

    cleanup_cfg = (script_cfg or {}).get("text_cleanup", {})

    variant_rep = dict(DEFAULT_VARIANT_WORD_REPLACEMENTS)
    variant_rep.update(cleanup_cfg.get("variant_word_replacements", {}) or {})

    global_rep = {"囉": "喽"}
    global_rep.update(cleanup_cfg.get("global_replacements", {}) or {})

    end_rep = {"耶": "噢"}
    end_rep.update(cleanup_cfg.get("sentence_end_replacements", {}) or {})

    cleaned = text.strip()
    # 先依詞組長度由長到短進行異體字正規化（同步修正字幕與發音）
    for src, dst in sorted(variant_rep.items(), key=lambda kv: len(str(kv[0])), reverse=True):
        if src:
            cleaned = cleaned.replace(str(src), str(dst))

    for src, dst in global_rep.items():
        if src:
            cleaned = cleaned.replace(str(src), str(dst))

    for src, dst in end_rep.items():
        if src:
            pattern = rf"{re.escape(str(src))}(?=[！!？?。.~～…\s]*$)"
            cleaned = re.sub(pattern, str(dst), cleaned)

    return cleaned


def get_active_speakers(script_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    從 config.yaml 的 script.speakers 讀取啟用中的主持人/來賓設定，
    並將各角色的 ratio_percent 正規化為總和 100% 及計算目標句數。
    支援任意數量角色（例如雙主持 A+B，或未來開啟來賓 C 甚至 D）。
    """
    raw_speakers = script_cfg.get("speakers", {})
    target_pairs = int(script_cfg.get("target_sentence_pairs", 30))

    active: List[Dict[str, Any]] = []
    for spk_id, info in raw_speakers.items():
        if not isinstance(info, dict):
            continue
        if info.get("enabled", True):
            weight = max(0, float(info.get("ratio_percent", 50)))
            if weight > 0:
                active.append(
                    {
                        "id": str(spk_id).strip(),
                        "name": info.get("name", f"主持人{spk_id}"),
                        "role": info.get("role", "主持人"),
                        "weight": weight,
                        "voice_preset": info.get("voice_preset", "preset_4"),
                        "persona": info.get("persona", "自然、風趣的雙語 Podcast 主持人。"),
                    }
                )

    # 若未設定或全部停用，提供預設的 A (78% 男生主講 李子 Lee) + B (22% 女生頑皮戲謔 小蜜 Mia) 雙主持人
    if not active:
        active = [
            {
                "id": "A",
                "name": "李子 (Lee)",
                "role": "主講人 (Male Lead Narrator)",
                "weight": 78.0,
                "voice_preset": "preset_2",
                "persona": "博學、沉穩風趣的主講人（英文名 Lee）。負責主導整集節目的故事推進。每當小蜜(Mia)插話吐槽完，李子接話的第一句中文開頭會發出「咳咳…」、「哈哈，」、「呵呵，」等輕咳或乾笑聲，但英文翻譯不翻出這些狀聲詞。",
            },
            {
                "id": "B",
                "name": "小蜜 (Mia)",
                "role": "搭檔主持 / 活潑頑皮戲謔吐槽 (Lively, Playful & Cheeky Co-host)",
                "weight": 22.0,
                "voice_preset": "preset_gemini_female",
                "persona": "活潑、頑皮、戲謔、古靈精怪（英文名 Mia）。說話極度精煉但情緒飽滿，每句開頭或句中常帶有豐富語助詞與連續驚嘆號/刪節號（如「哇!!!!」、「呃....」、「咦？！」、「欸...」），擅長歪樓利己聯想（如「哇!!!!我也希望有章魚員工。」）與戲謔反問（如「呃....就是說...只幹活不要錢最安全？」）。",
            },
        ]

    total_weight = sum(s["weight"] for s in active) or 100.0
    for s in active:
        norm_pct = round(s["weight"] / total_weight * 100)
        s["normalized_percent"] = norm_pct
        s["target_turns"] = max(1, round(target_pairs * (s["weight"] / total_weight)))

    return active


def build_prompt(
    topics: List[Dict[str, Any]],
    date_str: str,
    stories_count: int = 3,
    target_pairs: int = 30,
    script_cfg: Dict[str, Any] | None = None,
    recent_summaries: List[str] | None = None,
) -> str:
    """組合提供給 Gemini 的提示詞，支援多來源配額、每則約 2 分鐘深度解析與參數化雙主持人比例人設。"""
    script_cfg = script_cfg or {}
    active_speakers = get_active_speakers(script_cfg)
    minutes_per_story = int(script_cfg.get("minutes_per_story", 2))
    pairs_per_story = int(script_cfg.get("pairs_per_story", max(6, round((target_pairs - 3) / max(1, stories_count)))))
    total_minutes = max(5, stories_count * minutes_per_story + 1)

    audience_cfg = script_cfg.get("audience", {})
    target_age = audience_cfg.get("target_age", 11)
    audience_desc = audience_cfg.get(
        "description", f"{target_age} 歲台灣國小五年級～六年級學生（親子共聽也覺得超有趣）"
    )
    english_level = audience_cfg.get(
        "english_level", "CEFR A1-A2（國小高年級基礎 800～1,200 常用字，極度口語簡單、好聽懂、好跟讀）"
    )
    max_en_words = int(audience_cfg.get("max_english_words_per_sentence", 15))
    topic_preference = audience_cfg.get(
        "topic_preference",
        "輕鬆、有趣、充滿驚奇與正向能量的主題（如：奇妙動物、太空恐龍、酷炫發明、自然冷知識、趣味生活、國小課本故事）。絕對避開戰爭、暴力、死亡、犯罪、政治選舉、股市金融或大人職場裁員等沉重話題。",
    )

    dialogue_style = script_cfg.get(
        "dialogue_style",
        "結構化深度說書與相聲式互動（男主講人李子深入拆解原理與背景，女搭檔小蜜活潑頑皮插話吐槽與反問）",
    )

    # 統計各個資料蒐集外掛 (collector_name) 的建議挑選配額 (pick_quota) 與製作人手動必選題目
    quota_map: Dict[str, int] = {}
    must_include_items: List[Dict[str, Any]] = []
    candidates_text = []
    for idx, item in enumerate(topics[:20], start=1):
        c_name = item.get("collector_name") or item.get("source") or "綜合來源"
        if c_name not in quota_map and item.get("pick_quota"):
            quota_map[c_name] = int(item.get("pick_quota", 1))

        tid = item.get("topic_id") or f"topic_{idx}"
        is_must = bool(item.get("must_include", False))
        if is_must:
            must_include_items.append({"topic_id": tid, "title": item.get("title", "")})

        must_badge = " ⭐【製作人手動指定必選主題 — 本集必須採用！】" if is_must else ""
        comments_str = ""
        if item.get("top_comments"):
            joined_comments = " | ".join(item["top_comments"])
            comments_str = f"\n   熱門留言 / 延伸切入點: {joined_comments}"
        candidates_text.append(
            f"[{idx}] TopicID: {tid}{must_badge}\n"
            f"   來源群組: {c_name} ({item.get('source')})\n"
            f"   標題: {item.get('title')}\n"
            f"   內容摘要: {item.get('summary') or '(僅標題)'}"
            f"{comments_str}\n"
            f"   連結: {item.get('url') or '(本地知識庫)'}"
        )

    joined_candidates = "\n\n".join(candidates_text)

    must_rules = ""
    if must_include_items:
        m_lines = [
            f"- TopicID `{m['topic_id']}`：**{m['title']}**" for m in must_include_items
        ]
        must_rules = (
            "\n【⭐ 製作人手動指定必選主題（最高優先權，100% 必須選入本集並列入 used_topic_ids！）】：\n"
            + "\n".join(m_lines)
            + "\n"
        )

    quota_rules = ""
    if quota_map:
        q_lines = [f"- 從「{cname}」挑選 **{q} 則**" for cname, q in quota_map.items()]
        quota_rules = (
            "\n【多來源選題配比要求（請盡量均衡涵蓋以下各來源群組）】：\n"
            + "\n".join(q_lines)
            + "\n"
        )

    speaker_lines = []
    valid_speaker_ids = [s["id"] for s in active_speakers]
    for s in active_speakers:
        speaker_lines.append(
            f"- 代號 `\"{s['id']}\"` — **{s['name']}**（{s['role']}）：\n"
            f"  * 目標篇幅比例：**約 {s['normalized_percent']}%**（約 {s['target_turns']} 組句子對）\n"
            f"  * 個性與說話風格：{s['persona']}"
        )
    speakers_block = "\n".join(speaker_lines)
    valid_ids_str = " / ".join(f'"{sid}"' for sid in valid_speaker_ids)

    recent_block = ""
    if recent_summaries:
        joined_recent = "\n".join(recent_summaries[:12])
        recent_block = (
            "\n【⚠️ 近期已播過主題禁區（絕對禁止重複或挑選高度相似題材！）】：\n"
            "以下主題在過去幾天已經講過了，請**絕對不要**再選相同的故事、也不要連續兩天挑同樣的動物或主角（例如昨天剛講過貓咪或蠍子，今天就換太空、恐龍、海洋、發明或其他動物！）：\n"
            f"{joined_recent}\n"
        )

    return f"""你是一位專為 **{audience_desc}** 打造節目的頂尖中英雙語 Podcast 編劇！
請為今日（{date_str}）的節目撰寫一集約 {total_minutes} 分鐘的輕鬆有趣、充滿知識亮點的雙人互動講稿。
請從以下今日各來源蒐集到的候選題材清單中，挑選最能吸引 **{target_age} 歲小孩**、最輕鬆有趣又有知識價值的 {stories_count} 則**全新不重複**主題。
{must_rules}{quota_rules}{recent_block}
【目標聽眾與選題嚴格把關（專為 {target_age} 歲小孩設計！）】
- 選題原則：{topic_preference}
- 如果候選清單中混入任何沉重、暴力、戰爭、政治、股市投資或大人職場焦慮的話題，請**直接跳過不要選**，改選清單裡最輕鬆好玩、充滿好奇心的動物、太空、科學、生活或國小課本題目！
- 中文解說請用 11 歲小孩一聽就懂、覺得超酷的說法（善用學校、零食、寵物、卡通、電動等生活比喻），不要講枯燥的大人術語。

【★ 英文難度核心要求：{english_level} ★】
為了讓 {target_age} 歲小孩「一聽就懂、而且敢開口跟著唸」，每一句 `"en"` 必須嚴格遵守以下「超簡單英文」原則：
1. **短句原則**：每句英文請控制在 **6～{max_en_words} 個英文單字**（盡量拆成簡單的主詞＋動詞＋受詞短句，不要寫又長又繞的多重子句！）。
2. **基礎常用字原則**：優先使用國小到國一常見的日常單字（如 `smart`, `fast`, `cool`, `help`, `move`, `make`, `find`, `push`, `fly`, `amazing`, `fun`, `secret`）。**嚴禁使用艱澀學術字或大人新聞字**（例如：不要用 `algorithmic`, `optimization`, `aerodynamic`, `phenomenon`, `consequently`, `unprecedented`, `infrastructure`）。
3. **白話改寫示範（務必比照這個難度寫英文！）**：
   - ❌ 太難（大人新聞英文）：*"Aerodynamic lift force overcomes gravity, enabling massive aircraft to soar."*
   - ✅ 11歲超好懂版：*"The air pushes the wing up, so the big plane can fly!"*
   - ❌ 太難：*"Scientists discovered a fascinating biological adaptation in marine creatures."*
   - ✅ 11歲超好懂版：*"Scientists found a very cool trick in sea animals."*
   - ❌ 太難：*"Consequently, this phenomenon drastically reduces your energy consumption."*
   - ✅ 11歲超好懂版：*"So this cool trick helps you save a lot of energy!"*

【每則主題深度企劃：單一主題約 {minutes_per_story} 分鐘（約 {pairs_per_story} 組中英句子對），淺顯但不粗淺！】
每一個主題都要讓小朋友聽完覺得「哇！我明天去學校一定要跟同學分享這個！」，請分配約 {pairs_per_story - 1}～{pairs_per_story + 1} 組句子對：
1. **超酷提問／驚奇開場（1～2 組）**：李子直接拋出小朋友一定會好奇的問題或驚人數字。
2. **淺顯原理解析＋生活比喻（2～3 組）**：李子把背後的科學或故事拆解成「兩個小秘密」，用生活例子講得活靈活現。
3. **小蜜活潑頑皮吐槽／歪樓聯想 + 李子「咳咳／哈哈」接招（2 組）**：小蜜站在小朋友角度開可愛的玩笑（如偷懶、寫功課、吃點心），李子輕咳或乾笑後幽默回應。
4. **延伸彩蛋與簡單英文金句收尾（1 組）**：留下一個好記又好玩的延伸冷知識，順暢轉到下一個主題。

【整體對談互動風格】
{dialogue_style}

【登場主持人 / 來賓設定與篇幅比例（請嚴格遵守各角色的個性與句數佔比）】
{speakers_block}

【互動節奏精髓（男主講「李子 Lee」說書 + 女搭檔「小蜜 Mia」活潑頑皮戲謔神補刀）】
1. **男生主導敘事（"A" 李子 / 英文名 Lee，佔約 75%~80%）**：所有故事背景、驚人數據與原理解析都由李子負責主講。單句中文長度也配合簡單英文控制得輕快好吸收（約 18～38 字），這樣對應的英文就能保持簡短好懂（6～{max_en_words} 字）！
2. **女生活潑頑皮戲謔插話（"B" 小蜜 / 英文名 Mia，佔約 20%~25%，極度精簡、滿滿語助詞與情緒張力）**：
   - **黃金法則一：字數精簡（每句中文僅 6～18 字，英文僅 4～11 字），絕對不要解釋笑點**！
   - **黃金法則二：善用活潑語助詞與連續標點符號（`哇!!!!`、`呃....`、`咦？！`、`欸不是...`、`吼，`、`哈哈！`）**，句尾語助詞請用「噢」或「喽」，不要用「耶」或「囉」！
   - **技巧一：誇張驚嘆（`哇!!!!`）＋ 可愛偷懶／吃貨歪樓聯想**：
     * ✅ 小蜜活潑版：「哇!!!!我也希望有章魚幫我寫功課。」(Wow! I want an octopus to do my homework too!)
   - **技巧二：猶豫傻眼語助詞（`呃....` / `咦...`）＋ 頑皮反問**：
     * ✅ 小蜜活潑版：「呃....那老師會發現嗎？」(Uh... will the teacher find out?)
   - **技巧三：戲謔停頓（`...`）＋ 可愛大白話總結**：
     * ✅ 小蜜活潑版：「哇...牠聽起來比我還愛睡覺噢！」(Wow... it sounds even sleepier than me!)
     * ✅ 小蜜活潑版：「咦？所以我吹一口氣就能飛起來喽？」(Huh? So I can fly just by blowing air?)
3. **【關鍵細節】李子在小蜜發言後的「輕咳 / 乾笑」真實反應（僅限中文，英文不翻！）**：
   - 每當小蜜（"B"）吐槽或插話完，下一句輪到李子（"A"）接話時，李子的 `"zh"` 開頭**必須**加上自然的輕咳、清嗓或乾笑狀聲詞（例如：`"咳咳，沒錯，"`、`"哈哈，想得美喔，"`、`"呵呵…其實沒那麼簡單，"`、`"呃…咳咳，這想法太酷了，"`），展現被小蜜逗樂的真實對話感！
   - **但是李子該句的 `"en"` 英文翻譯中，絕對不要翻譯出這些輕咳或乾笑聲**（不要出現 `Ahem`、`Haha`、`Hehe`、`Cough`），直接用超簡單英文翻譯後面的正式意思即可！

【節目核心規則：每個發言段落皆為「一句中文、再一句英文」】
1. 整集講稿由多個「句子對 (segments)」組成，每個 segment 包含：
   - `"speaker"`: 發言者代號（必須是 {valid_ids_str} 之一）。
   - `"zh"`: 該主持人說的一句自然繁體中文（台灣口語、親切生動；李子每句約 18～38 字，小蜜吐槽句精簡至 6～18 字）。
   - `"en"`: 對應同一句意思的 **11歲簡單英文**（長度嚴格控制在 **6～{max_en_words} 個簡單單字**，用最直覺的日常詞彙表達相同意思與語氣）。
2. 請確保每個 segment 的 `"zh"` 與 `"en"` 語意完全對應，因為系統會先用該名主持人的中文聲音唸完 `"zh"`，接著立刻用慢速清晰的英文唸出 `"en"`！
3. 總共請產出約 {target_pairs} 組句子對（範圍 {max(20, target_pairs - 2)}～{target_pairs + 3} 組），確保每個主題都能紮實有趣地聊滿約 {minutes_per_story} 分鐘，且各個 `"speaker"` 的篇幅符合設定比例（{", ".join(f"{s['id']}:{s['normalized_percent']}%" for s in active_speakers)}）。
4. 注意事項：
   - 嚴禁在 `"zh"` 或 `"en"` 句子中出現 Markdown 符號（如 `*`, `#`, `-`）、括號註解、角色名稱前綴或網址，所有數字與縮寫請寫成適合語音合成 (TTS) 直接唸出來的文字。
   - `"zh"` 內請勿夾雜英文單字（專有名詞可音譯或直接用中文表達），讓中文發音純粹自然；英文則放在 `"en"`。
   - **【台灣標準正體字與防破音誤讀】**：`"zh"` 務必使用台灣教育部標準正體字，嚴禁使用易造成語音合成唸錯音的異體字（例如：表示下沉一律寫「**沉**在、**沉**沒、**沉**重、**沉**睡」絕不寫「沈」；「着」一律寫「著」），並盡量採用 11 歲小朋友熟悉、讀音明確的白話詞彙。
   - 請務必在輸出的 JSON 中填入 `"used_topic_ids"` 陣列，精準列出你本集實際選用的候選題目 `TopicID`（這會用來將已講過的預選題目移至已完成清單！）。

請嚴格輸出符合以下格式的 JSON 物件：
{{
  "episode_title": "今日雙語知識秀：...(讓小朋友一看就想聽的活潑中文標題)",
  "episode_summary": "本集收錄：1. ... 2. ... 3. ... (約 120 字內的節目簡介，會顯示在 Podcast App 中)",
  "cover_prompt": "A concise, vivid English visual description (15~25 words) starting with '2D cartoon storybook illustration of ...' focusing EXCLUSIVELY on the FIRST topic ONLY (never combine multiple topics!). Describe ONE large, unmistakable foreground hero character or object (e.g. '2D cartoon storybook illustration of a cute chubby green Komodo dragon closing its eyes happily in warm sunshine'), NO generic landscape-only scene, NO photorealism, NO text",
  "used_topic_ids": ["候選清單中實際採用的 TopicID 1", "TopicID 2", "TopicID 3"],
  "selected_links": [
    {{"title": "原文標題或知識單元名稱", "url": "https://... (若為知識庫可填空白字串)"}}
  ],
  "segments": [
    {{
      "speaker": "A",
      "zh": "大家好，我是李子，歡迎回到我和小蜜的雙語知識秀，今天有三個超酷的秘密要告訴大家！",
      "en": "Hi everyone, I'm Lee! Today Mia and I have three super cool secrets for you!"
    }},
    {{
      "speaker": "B",
      "zh": "哇...聽起來今天又有好多好玩的故事噢！",
      "en": "Wow! It sounds like we have lots of fun stories today!"
    }}
  ]
}}

【今日候選輕鬆科學、可愛動物、台灣趣聞與國小課本清單】：
{joined_candidates}
"""


def generate_bilingual_script(
    topics: List[Dict[str, Any]],
    config: Dict[str, Any],
    date_str: str | None = None,
    use_demo: bool = False,
) -> Dict[str, Any]:
    """呼叫 Gemini REST API 產生結構化雙主持人（或多主持人）雙語講稿；若指定 use_demo 則回傳範例講稿供測試。"""
    if not date_str:
        date_str = datetime.now().strftime("%Y-%m-%d")

    script_cfg = config.get("script", {})
    active_speakers = get_active_speakers(script_cfg)
    speaker_map = {s["id"]: s for s in active_speakers}
    default_speaker_id = active_speakers[0]["id"]

    if use_demo:
        logger.info("使用內建雙主持人互動範例講稿 (--demo 模式)...")
        data = get_demo_script(date_str)
    else:
        api_keys = get_gemini_api_keys()
        if not api_keys:
            raise ValueError(
                "找不到有效的 GEMINI_API_KEY！請先在 .env 檔案或環境變數中設定 GEMINI_API_KEY，"
                "或加上 --demo 參數執行測試模式。"
            )

        model_name = script_cfg.get("model", "gemini-2.5-flash")
        stories_count = int(script_cfg.get("stories_per_episode", 3))
        target_pairs = int(script_cfg.get("target_sentence_pairs", 30))

        recent_history = config.get("_recent_history") or load_recent_episode_history()
        prompt = build_prompt(
            topics=topics,
            date_str=date_str,
            stories_count=stories_count,
            target_pairs=target_pairs,
            script_cfg=script_cfg,
            recent_summaries=recent_history.get("recent_summaries", []),
        )

        speakers_desc = ", ".join(
            f"{s['id']}:{s['name']}({s['normalized_percent']}%)" for s in active_speakers
        )
        valid_speaker_ids = [s["id"] for s in active_speakers]
        response_schema = build_script_response_schema(valid_speaker_ids)

        logger.info(
            f"正在使用 Gemini ({model_name}) 撰寫雙語對談講稿 [陣容: {speakers_desc}, 可用 Keys: {len(api_keys)} 把]..."
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"

        max_gen_attempts = 3
        data = None
        last_err: Exception | None = None

        for gen_attempt in range(1, max_gen_attempts + 1):
            # 若發生重試，逐步降低 temperature 提高輸出穩定性
            temp = max(0.35, 0.72 - (gen_attempt - 1) * 0.15)
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseSchema": response_schema,
                    "temperature": temp,
                    "maxOutputTokens": 8192,
                },
            }

            resp = None
            for k_idx, api_key in enumerate(api_keys):
                try:
                    resp = requests.post(
                        url,
                        headers={"x-goog-api-key": api_key},
                        json=payload,
                        timeout=90,
                    )
                    if resp.status_code == 200:
                        break
                    logger.warning(
                        f"Gemini 講稿生成 Key#{k_idx + 1} 回傳 HTTP {resp.status_code}，嘗試下一把 Key..."
                    )
                except requests.RequestException as req_err:
                    logger.warning(
                        f"Gemini 講稿生成 Key#{k_idx + 1} 連線異常 ({req_err})，嘗試下一把 Key..."
                    )

            if not resp or resp.status_code != 200:
                last_err = RuntimeError(
                    f"Gemini API 呼叫失敗 (HTTP {resp.status_code if resp else 'N/A'}): {resp.text[:400] if resp else ''}"
                )
                if gen_attempt < max_gen_attempts:
                    time.sleep(3)
                    continue
                raise last_err

            resp_json = resp.json()
            try:
                raw_text = resp_json["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError) as e:
                last_err = RuntimeError(f"無法解析 Gemini 回應結構: {resp_json}")
                logger.warning(f"第 {gen_attempt}/{max_gen_attempts} 次取得文字失敗: {e}")
                if gen_attempt < max_gen_attempts:
                    time.sleep(2)
                    continue
                raise last_err from e

            try:
                parsed = parse_json_safely(raw_text)
                if isinstance(parsed, dict) and parsed.get("segments"):
                    data = parsed
                    break
                last_err = RuntimeError("Gemini 回傳的 JSON 中沒有 segments 內容！")
                logger.warning(f"第 {gen_attempt}/{max_gen_attempts} 次講稿缺少 segments，準備重試...")
            except json.JSONDecodeError as je:
                last_err = je
                logger.warning(
                    f"第 {gen_attempt}/{max_gen_attempts} 次解析 Gemini JSON 失敗 ({je})，"
                    f"已自動重新請求更穩定的結構化講稿..."
                )

            if gen_attempt < max_gen_attempts:
                time.sleep(2)

        if not data:
            raise last_err or RuntimeError("多次嘗試後仍無法取得有效的 Gemini 講稿 JSON。")

    segments = data.get("segments", [])
    if not segments:
        raise RuntimeError("產生的講稿中沒有 segments 內容！")

    # 補齊每個 segment 的 speaker 與 speaker_name，執行中文文字稿清理，並統計實際比例
    counts: Dict[str, int] = {s["id"]: 0 for s in active_speakers}
    for seg in segments:
        spk_id = str(seg.get("speaker") or default_speaker_id).strip()
        if spk_id not in speaker_map:
            spk_id = default_speaker_id
        seg["speaker"] = spk_id
        seg["speaker_name"] = speaker_map[spk_id]["name"]
        if seg.get("zh"):
            seg["zh"] = clean_zh_transcript_text(seg["zh"], script_cfg=script_cfg)
        counts[spk_id] = counts.get(spk_id, 0) + 1

    total_segs = len(segments)
    ratio_summary = ", ".join(
        f"{speaker_map[sid]['name']}({sid}): {cnt}句 ({round(cnt / total_segs * 100)}%)"
        for sid, cnt in counts.items()
    )
    logger.info(
        f"成功產生講稿：《{data.get('episode_title')}》，共 {total_segs} 組中英對照句子 [{ratio_summary}]。"
    )
    return data


def get_demo_script(date_str: str) -> Dict[str, Any]:
    """提供李子(Lee)與小蜜(Mia)風格的雙主持人互動示範講稿（A 約 75%、B 約 25%），無須 API Key 即可測試多聲線音檔合成。"""
    return {
        "episode_title": f"【雙主持示範集】有些突然！AI 時代不會被取代的工作與章魚的秘密 ({date_str})",
        "episode_summary": "本集為雙主持人（李子 Lee & 小蜜 Mia）互動示範集：以「說書拆解 + 頑皮戲謔吐槽」風格，一句中文、一句英文聊 AI 裁員潮下最安全的工作與 Reddit 熱門冷知識。",
        "selected_links": [
            {
                "title": "Reddit r/technology & r/todayilearned Highlights",
                "url": "https://www.reddit.com/r/technology/",
            }
        ],
        "segments": [
            {
                "speaker": "A",
                "zh": "大家好，我是李子，歡迎回到我和小蜜的每日五分鐘雙語精華，今天一開頭我們先來看一組有點突然的數據。",
                "en": "Hello everyone, I'm Lee, welcome back to my daily bilingual highlights with Mia; let's start today with some rather sudden numbers.",
            },
            {
                "speaker": "A",
                "zh": "今年才剛過幾個月，全球科技巨頭已經接連宣布了好幾波破萬人的大裁員，而且老闆們都直接承認是因為人工智慧已經接手了營運。",
                "en": "Just a few months into the year, global tech giants have announced massive layoffs, openly admitting that AI is taking over operations.",
            },
            {
                "speaker": "B",
                "zh": "哇...現在連找藉口都省了噢！",
                "en": "Wow... now they don't even bother making excuses!",
            },
            {
                "speaker": "A",
                "zh": "咳咳…沒錯，而且這次裁員潮有兩個非常明顯的特點，第一是集中在科技與資訊公司，第二是裁掉的幾乎都是坐辦公室的白領和中階主管。",
                "en": "Exactly, and this wave has two clear traits: first, it hits tech firms, and second, it mostly targets white-collar middle managers.",
            },
            {
                "speaker": "A",
                "zh": "反而是倉庫裡負責搬箱子跟現場維修的員工幾乎沒怎麼裁，因為人工智慧暫時還不會自己去搬箱子。",
                "en": "Meanwhile, warehouse workers moving boxes were barely touched, because AI cannot physically move boxes on its own yet.",
            },
            {
                "speaker": "B",
                "zh": "咦？坐著不動的人...果然最貴喽？",
                "en": "Huh? People who just sit still... are indeed the most expensive?",
            },
            {
                "speaker": "A",
                "zh": "哈哈，說到點子上了，所以網路上大家都在討論，到底哪些工作即使到了人工智慧全面普及的時代，也永遠不會被取代。",
                "en": "Spot on, and that is why everyone online is debating which jobs will never be replaced even when AI is everywhere.",
            },
            {
                "speaker": "A",
                "zh": "其實最核心的第一類，就是跟權力與最終責任有關的工作，因為人類永遠只會把人工智慧當成工具，而不會讓工具當自己的老闆。",
                "en": "The first core category involves power and ultimate responsibility, because humans will always treat AI as a tool, never as their boss.",
            },
            {
                "speaker": "B",
                "zh": "欸...所以結論就是...老闆當然不會裁掉自己。",
                "en": "Wait... so the conclusion is... bosses obviously won't fire themselves.",
            },
            {
                "speaker": "A",
                "zh": "呵呵…除了當老闆之外，如果你做的事情不是單純追求產量，而是享受創作過程本身，那人工智慧怎麼發展也淘汰不了你。",
                "en": "Besides being the boss, if your work isn't just chasing output volume but enjoying the creative process itself, AI can never eliminate you.",
            },
            {
                "speaker": "B",
                "zh": "呃....就是說...只幹活不要錢最安全？",
                "en": "Uh... meaning... working for free is the safest?",
            },
            {
                "speaker": "A",
                "zh": "呃…咳咳，這總結得太狠了，我們還是趕快來看第二則讓人心情放鬆一點的今日冷知識看板熱門文章。",
                "en": "That summary is way too ruthless; let's quickly move on to a more relaxing trending post from the Today I Learned board.",
            },
            {
                "speaker": "A",
                "zh": "海洋生物學家指出，章魚其實擁有三個心臟，而且牠們的血液因為富含銅離子，看起來是藍色的。",
                "en": "Marine biologists point out that octopuses actually have three hearts, and their blood is blue because it is rich in copper.",
            },
            {
                "speaker": "A",
                "zh": "更神奇的是，章魚有三分之二的神經元都不在腦袋裡，而是分布在八條觸手上，所以每條觸手都能獨立思考跟做決定。",
                "en": "Even crazier, two-thirds of an octopus's neurons are in its eight arms rather than its brain, so each arm can make decisions independently.",
            },
            {
                "speaker": "B",
                "zh": "哇!!!!我也希望有章魚員工。",
                "en": "Wow! I wish I had octopus employees too!",
            },
            {
                "speaker": "A",
                "zh": "哈哈，你這老闆當得太稱職了，以上就是今天我和小蜜的五分鐘雙語精華，感謝大家收聽，我們明天見！",
                "en": "You would make quite a boss; that wraps up today's five-minute bilingual highlights with Mia, thanks for listening, and see you tomorrow!",
            },
        ],
    }
