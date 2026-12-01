from datetime import datetime
import json
import logging
import os
import re
from typing import Any, Dict, List
import requests
from src.audio_generator import get_gemini_api_keys

logger = logging.getLogger(__name__)


def clean_zh_transcript_text(text: str, script_cfg: Dict[str, Any] | None = None) -> str:
    """
    對輸出的中文講稿進行語助詞與用字清理（確保送交 TTS 語音合成與寫入逐字稿前皆已替換）：
    1. 語句末端（含句尾標點符號前）若出現「耶」則改為「噢」（例如：「省了耶！」➔「省了噢！」）
    2. 出現「囉」皆改為「喽」（例如：「最貴囉？」➔「最貴喽？」）
    亦支援從 config.yaml 的 script.text_cleanup 動態擴充自訂替換規則。
    """
    if not text:
        return text

    cleanup_cfg = (script_cfg or {}).get("text_cleanup", {})
    global_rep = {"囉": "喽"}
    global_rep.update(cleanup_cfg.get("global_replacements", {}) or {})

    end_rep = {"耶": "噢"}
    end_rep.update(cleanup_cfg.get("sentence_end_replacements", {}) or {})

    cleaned = text.strip()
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
) -> str:
    """組合提供給 Gemini 的提示詞，支援多來源配額、每則約 2 分鐘深度解析與參數化雙主持人比例人設。"""
    script_cfg = script_cfg or {}
    active_speakers = get_active_speakers(script_cfg)
    minutes_per_story = int(script_cfg.get("minutes_per_story", 2))
    pairs_per_story = int(script_cfg.get("pairs_per_story", max(8, round((target_pairs - 4) / max(1, stories_count)))))
    total_minutes = max(5, stories_count * minutes_per_story + 1)

    dialogue_style = script_cfg.get(
        "dialogue_style",
        "結構化深度說書與相聲式互動（男主講人李子深入拆解原理與背景，女搭檔小蜜活潑頑皮插話吐槽與反問）",
    )

    # 統計各個資料蒐集外掛 (collector_name) 的建議挑選配額 (pick_quota)
    quota_map: Dict[str, int] = {}
    candidates_text = []
    for idx, item in enumerate(topics[:20], start=1):
        c_name = item.get("collector_name") or item.get("source") or "綜合來源"
        if c_name not in quota_map and item.get("pick_quota"):
            quota_map[c_name] = int(item.get("pick_quota", 1))

        tid = item.get("topic_id") or f"topic_{idx}"
        comments_str = ""
        if item.get("top_comments"):
            joined_comments = " | ".join(item["top_comments"])
            comments_str = f"\n   熱門留言 / 延伸切入點: {joined_comments}"
        candidates_text.append(
            f"[{idx}] TopicID: {tid}\n"
            f"   來源群組: {c_name} ({item.get('source')})\n"
            f"   標題: {item.get('title')}\n"
            f"   內容摘要: {item.get('summary') or '(僅標題)'}"
            f"{comments_str}\n"
            f"   連結: {item.get('url') or '(本地知識庫)'}"
        )

    joined_candidates = "\n\n".join(candidates_text)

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

    return f"""你是一位頂尖的中英雙語 Podcast 編劇，請為今日（{date_str}）的節目撰寫一集約 {total_minutes} 分鐘的多人深度對談雙語講稿。
請從以下今日各來源蒐集到的候選題材清單中，挑選最有趣、最有話題性與知識含金量的 {stories_count} 則主題。
{quota_rules}
【每則主題深度企劃：單一主題約 {minutes_per_story} 分鐘（約 {pairs_per_story} 組中英句子對），絕不走馬看花！】
為了避免內容過於粗淺，每一個主題都必須有完整起承轉合，請分配約 {pairs_per_story - 1}～{pairs_per_story + 1} 組句子對深入探討：
1. **懸念與事實開場（2 組）**：李子直接拋出反常識現象、具體數據或懷舊共鳴（例如國小課本背過的謎題）。
2. **核心原理解析與生活比喻（3～4 組）**：李子把背後的科學原理、歷史脈絡或事件原因拆解成「兩個關鍵」或「接地氣比喻」，讓聽眾真的學到東西而非只聽標題。
3. **小蜜頑皮吐槽 / 疑點反問 + 李子接招（2～3 組）**：小蜜在關鍵處插話破盲點或歪樓聯想，李子先發出輕咳或乾笑再順勢延伸解釋。
4. **延伸彩蛋與道地英文亮點收尾（1 組）**：補充一個驚人延伸冷知識（或把該主題核心英文詞彙自然融進英文句裡），漂亮收束轉場到下一個主題。

【整體對談互動風格】
{dialogue_style}

【登場主持人 / 來賓設定與篇幅比例（請嚴格遵守各角色的個性與句數佔比）】
{speakers_block}

【互動節奏精髓（男主講「李子 Lee」說書 + 女搭檔「小蜜 Mia」活潑頑皮戲謔神補刀）】
1. **男生主導敘事（"A" 李子 / 英文名 Lee，佔約 75%~80%）**：所有新聞背景、數據拆解、原理解析與故事推進都由男主持人（"A"）負責主講。開場不要空泛寒暄，直接拋出今天最驚人的亮點。
2. **女生活潑頑皮戲謔插話（"B" 小蜜 / 英文名 Mia，佔約 20%~25%，極度精簡、滿滿語助詞與情緒張力）**：
   - **黃金法則一：字數精簡（每句中文僅 6～20 字，英文僅 4～14 字），絕對不要解釋笑點**！
   - **黃金法則二：善用活潑語助詞與連續標點符號（`哇!!!!`、`呃....`、`咦？！`、`欸不是...`、`吼，`、`哈哈！`）**，讓 Gemini 語音引擎（`Zephyr`）讀出超有活力的抑揚頓挫與表情感！
   - **技巧一：誇張驚嘆（`哇!!!!`）＋ 歪樓的「慣老闆/小財迷」利己聯想**：
     * ✅ 小蜜活潑版：「哇!!!!我也希望有章魚員工。」(Wow! I wish I had octopus employees too!)
   - **技巧二：猶豫傻眼語助詞（`呃....` / `咦...`）＋ 冷不防的一針見血反問**：
     * ✅ 小蜜活潑版：「呃....就是說...只幹活不要錢最安全？」(Uh... meaning... working for free is the safest?)
   - **技巧三：戲謔語助詞（`欸...` / `哼哼，`）＋ 停頓（`...`）＋ 戳破大道理的大白話（句尾語助詞請用「噢」或「喽」，不要用「耶」或「囉」）**：
     * ✅ 小蜜活潑版：「欸...所以結論就是...老闆當然不會裁掉自己。」(Wait... so the conclusion is... bosses obviously won't fire themselves.)
     * ✅ 小蜜活潑版：「哇...現在連找藉口都省了噢！」(Wow... now they don't even bother making excuses!)
     * ✅ 小蜜活潑版：「咦？坐著不動的人...果然最貴喽？」(Huh? People who just sit still... are indeed the most expensive?)
3. **【關鍵細節】李子在小蜜發言後的「輕咳 / 乾笑」真實反應（僅限中文，英文不翻！）**：
   - 每當小蜜（"B"）吐槽或插話完，下一句輪到李子（"A"）接話時，李子的 `"zh"` 開頭**必須**加上自然的輕咳、清嗓或乾笑狀聲詞（例如：`"咳咳，沒錯，"`、`"哈哈，說到點子上了，"`、`"呵呵…除了當老闆之外，"`、`"呃…咳咳，這總結得太狠了，"`），展現被小蜜噎到或逗樂的真實對話感！
   - **但是李子該句的 `"en"` 英文翻譯中，絕對不要翻譯出這些輕咳或乾笑聲**（不要出現 `Ahem`、`Haha`、`Hehe`、`Cough`），直接翻譯後面的正式語意內容即可！

【節目核心規則：每個發言段落皆為「一句中文、再一句英文」】
1. 整集講稿由多個「句子對 (segments)」組成，每個 segment 包含：
   - `"speaker"`: 發言者代號（必須是 {valid_ids_str} 之一）。
   - `"zh"`: 該主持人說的一句自然繁體中文（台灣習慣用語，口語生動、適合直接朗讀；主講人約 25～50 字，小蜜吐槽句精簡至 6～20 字）。
   - `"en"`: 對應同一句語氣與意思的自然道地口語英文（長度約 6～28 個英文單字，保留吐槽或驚嘆的語氣，適合英語學習者邊聽邊學道地口語表達）。
2. 請確保每個 segment 的 `"zh"` 與 `"en"` 語意與情緒完全對應，因為系統會先用該名主持人的中文聲音唸完 `"zh"`，接著立刻用英文唸出 `"en"`！
3. 總共請產出約 {target_pairs} 組句子對（範圍 {max(24, target_pairs - 2)}～{target_pairs + 4} 組），確保每個主題都能紮實聊滿約 {minutes_per_story} 分鐘，且各個 `"speaker"` 的篇幅符合設定比例（{", ".join(f"{s['id']}:{s['normalized_percent']}%" for s in active_speakers)}）。
4. 注意事項：
   - 嚴禁在 `"zh"` 或 `"en"` 句子中出現 Markdown 符號（如 `*`, `#`, `-`）、括號註解、角色名稱前綴或網址，所有數字與縮寫請寫成適合語音合成 (TTS) 直接唸出來的文字。
   - `"zh"` 內請勿夾雜英文單字（專有名詞可音譯或直接用中文表達），讓中文發音純粹自然；英文則放在 `"en"`。
   - 請務必在輸出的 JSON 中填入 `"used_topic_ids"` 陣列，精準列出你本集實際選用的候選題目 `TopicID`（這會用來將已講過的預選題目移至已完成清單！）。

請嚴格輸出符合以下格式的 JSON 物件：
{{
  "episode_title": "今日雙語精華：...(吸引人的中英或中文標題)",
  "episode_summary": "本集收錄：1. ... 2. ... 3. ... (約 120 字內的節目簡介，會顯示在 Podcast App 中)",
  "used_topic_ids": ["候選清單中實際採用的 TopicID 1", "TopicID 2", "TopicID 3"],
  "selected_links": [
    {{"title": "原文標題或知識單元名稱", "url": "https://... (若為知識庫可填空白字串)"}}
  ],
  "segments": [
    {{
      "speaker": "A",
      "zh": "大家好，我是李子，歡迎回到我和小蜜的每日雙語知識精華，今天我們有三個超精彩的主題要深入聊。",
      "en": "Hello everyone, I'm Lee, welcome back to my daily bilingual podcast with Mia; today we have three fascinating topics to dive deep into."
    }},
    {{
      "speaker": "B",
      "zh": "哇...聽起來今天又有好多八卦跟冷知識噢！",
      "en": "Wow... sounds like we have plenty of juicy stories and fun facts today!"
    }}
  ]
}}

【今日候選熱門話題、台灣熱議與預選知識庫清單】：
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

        prompt = build_prompt(
            topics=topics,
            date_str=date_str,
            stories_count=stories_count,
            target_pairs=target_pairs,
            script_cfg=script_cfg,
        )

        speakers_desc = ", ".join(
            f"{s['id']}:{s['name']}({s['normalized_percent']}%)" for s in active_speakers
        )
        logger.info(
            f"正在使用 Gemini ({model_name}) 撰寫雙語對談講稿 [陣容: {speakers_desc}, 可用 Keys: {len(api_keys)} 把]..."
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.75,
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
            logger.warning(
                f"Gemini 講稿生成 Key#{k_idx + 1} 回傳 HTTP {resp.status_code}，嘗試下一把 Key..."
            )
        if not resp or resp.status_code != 200:
            raise RuntimeError(
                f"Gemini API 呼叫失敗 (HTTP {resp.status_code if resp else 'N/A'}): {resp.text[:400] if resp else ''}"
            )

        resp_json = resp.json()
        try:
            raw_text = resp_json["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"無法解析 Gemini 回應結構: {resp_json}") from e

        data = json.loads(raw_text)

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
