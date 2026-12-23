import asyncio
import base64
import io
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Tuple
import urllib.request
import wave
from xml.sax.saxutils import escape
import edge_tts
import numpy as np
import requests

from src.transcript_generator import measure_mp3_duration_ms

logger = logging.getLogger(__name__)

# Edge-TTS & Azure Official REST API & Gemini-converted MP3: MPEG-2 Layer III, 24000 Hz, 48 kbps, Mono (144 bytes / 24ms frame)
SILENT_FRAME_EDGE_24MS = b"\xff\xf3\x64\xc4" + (b"\x00" * 140)
# Google-TTS: MPEG-2 Layer III, 24000 Hz, 64 kbps, Mono (192 bytes / 24ms frame)
SILENT_FRAME_GOOGLE_24MS = b"\xff\xf3\x84\xc4" + (b"\x00" * 188)
FRAME_DURATION_MS = 24

# 使用者指定的微軟聲音方案優先順序：方案4 ➔ 方案1 ➔ 方案5 ➔ 方案2 ➔ 方案6 ➔ 方案3
DEFAULT_PRESET_ORDER = [
    "preset_4",
    "preset_1",
    "preset_5",
    "preset_2",
    "preset_6",
    "preset_3",
]

# 紀錄在本次執行中已確認無回應的 (voice, is_zh)，避免每一句都重複等待逾時
_UNAVAILABLE_VOICE_CACHE: set[Tuple[str, bool]] = set()
# 紀錄在本次執行中已達「某把 Key + 某個 Gemini 模型」當日免費上限的組合 (key_index, model_name)
_EXHAUSTED_KEY_MODELS: set[Tuple[int, str]] = set()

# Gemini 3.8 Flash TTS 內建預訓練聲線名稱集合
GEMINI_PREBUILT_VOICES = {
    "Sadaltager",
    "Zephyr",
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Aoede",
    "Leda",
    "Orus",
    "Callirrhoe",
    "Autonoe",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Despina",
    "Erinome",
    "Algenib",
    "Rasalgethi",
    "Laomedeia",
    "Achernar",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Pulcherrima",
    "Achird",
    "Zubenelgenubi",
    "Vindemiatrix",
    "Sadachbia",
    "Sulafat",
}


def get_gemini_api_keys() -> List[str]:
    """
    【方法 B：多把 Gemini API Key 輪替池】
    自動從環境變數收集所有可用的 Gemini API Keys：
    - 支援在 `GEMINI_API_KEY` 或 `GEMINI_API_KEYS` 中以逗號/分號分隔多把 Key
    - 支援 `GEMINI_API_KEY_1` ~ `GEMINI_API_KEY_10`
    """
    raw_pool: List[str] = []
    for env_name in ("GEMINI_API_KEY", "GEMINI_API_KEYS"):
        val = os.environ.get(env_name, "").strip()
        if val:
            raw_pool.extend(re.split(r"[,;\s]+", val))

    for idx in range(1, 11):
        val = os.environ.get(f"GEMINI_API_KEY_{idx}", "").strip()
        if val:
            raw_pool.extend(re.split(r"[,;\s]+", val))

    valid_keys: List[str] = []
    for k in raw_pool:
        k = k.strip()
        if k and not k.startswith("your_") and k not in valid_keys:
            valid_keys.append(k)
    return valid_keys


def get_system_proxy() -> str | None:
    """自動偵測作業系統或環境變數中的 HTTP/HTTPS Proxy，確保 Edge-TTS 在公司或校園網路也能連線。"""
    proxies = urllib.request.getproxies()
    return (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("HTTP_PROXY")
        or proxies.get("https")
        or proxies.get("http")
    )


def get_ffmpeg_executable() -> str:
    """取得 ffmpeg 執行檔路徑（優先檢查 PATH 與 .venv/Scripts，再備援 imageio_ffmpeg）。"""
    found = shutil.which("ffmpeg")
    if found:
        return found
    venv_ffmpeg = Path(__file__).resolve().parent.parent / ".venv" / "Scripts" / "ffmpeg.exe"
    if venv_ffmpeg.exists():
        return str(venv_ffmpeg)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def extract_pcm16_24k_mono(raw_audio: bytes) -> np.ndarray:
    """將 Gemini TTS 回傳的 24kHz WAV (`RIFF`) 或 Raw PCM (`s16le`) 轉為 1D int16 numpy array。"""
    if raw_audio[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(raw_audio), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                return np.frombuffer(frames, dtype=np.int16)
        except Exception:
            pcm_bytes = raw_audio[44:]
            return np.frombuffer(pcm_bytes, dtype=np.int16)
    return np.frombuffer(raw_audio, dtype=np.int16)


def convert_pcm16_to_mp3_bytes(pcm_samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    """將 16-bit 24kHz Mono PCM numpy array 轉為與 Edge-TTS 格式一致的 24kHz 48kbps Mono MP3。"""
    ffmpeg_exe = get_ffmpeg_executable()
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-b:a",
            "48k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        input=pcm_samples.astype(np.int16).tobytes(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err_msg = proc.stderr.decode("utf-8", errors="ignore")[:250]
        raise RuntimeError(f"ffmpeg 轉換 PCM 至 MP3 失敗: {err_msg}")
    return proc.stdout


def convert_wav_bytes_to_mp3_bytes(audio_bytes: bytes, mime_type: str = "audio/wav") -> bytes:
    """將 Gemini TTS 回傳的 24kHz WAV 或 Raw PCM 二進位音訊轉為 24000 Hz, Mono, 48kbps MP3。"""
    pcm = extract_pcm16_24k_mono(audio_bytes)
    return convert_pcm16_to_mp3_bytes(pcm, sample_rate=24000)


def request_gemini_tts_raw_audio(
    text: str,
    voice_name: str = "Sadaltager",
    model_name: str = "gemini-3.8-flash-tts",
) -> bytes:
    """
    呼叫 Google Gemini TTS REST API 回傳原始 WAV/PCM bytes。
    結合【方法 B：多金鑰輪替池】與【多模型輪替池 (3.8-flash-tts -> 3.8-flash-lite-tts -> 3.1-flash-tts -> 2.5-flash-tts)】：
    - 若當前 Key 的當前模型達每日 10 次上限，自動切到同把 Key 的下一個模型，或下一把 Key！
    - 若觸發每分鐘 3 次 (RPM) 限制，先嘗試切換下一把 Key 立即合成；若只有 1 把 Key 則自動等待 21 秒重試。
    """
    api_keys = get_gemini_api_keys()
    if not api_keys:
        raise RuntimeError("未設定有效的 GEMINI_API_KEY，無法呼叫 Gemini TTS")

    prompt_text = text.strip()
    all_models = [model_name]
    for backup_m in (
        "gemini-3.8-flash-lite-tts",
        "gemini-3.1-flash-tts-preview",
        "gemini-2.5-flash-preview-tts",
    ):
        if backup_m not in all_models:
            all_models.append(backup_m)

    last_error = ""
    for attempt in range(1, 4):
        for current_model in all_models:
            for key_idx, api_key in enumerate(api_keys):
                if (key_idx, current_model) in _EXHAUSTED_KEY_MODELS:
                    continue

                url = f"https://generativelanguage.googleapis.com/v1beta/models/{current_model}:generateContent"
                payload = {
                    "contents": [{"parts": [{"text": prompt_text}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "voiceConfig": {
                                "prebuiltVoiceConfig": {
                                    "voiceName": voice_name,
                                }
                            }
                        },
                    },
                }

                resp = requests.post(
                    url,
                    headers={"x-goog-api-key": api_key},
                    json=payload,
                    timeout=60,
                )
                if resp.status_code == 200:
                    resp_json = resp.json()
                    try:
                        inline_data = resp_json["candidates"][0]["content"]["parts"][0]["inlineData"]
                        return base64.b64decode(inline_data["data"])
                    except (KeyError, IndexError) as e:
                        raise RuntimeError(f"無法解析 Gemini TTS 音訊回應: {resp_json}") from e

                last_error = (
                    f"Gemini TTS (Key#{key_idx + 1}/{len(api_keys)} {current_model}/{voice_name}) "
                    f"HTTP {resp.status_code}: {resp.text[:250]}"
                )
                if resp.status_code == 429:
                    # 只有當它不是 PerMinute (RPM) 限制時，才視為當日 PerDay 配額耗盡
                    is_rpm_limit = (
                        "PerMinute" in resp.text
                        or "per minute" in resp.text.lower()
                    )
                    if not is_rpm_limit:
                        _EXHAUSTED_KEY_MODELS.add((key_idx, current_model))
                        logger.info(
                            f"[Key#{key_idx + 1} / {current_model}] 已達當日免費次數上限 (10次/日)，自動切換下一組可用金鑰或模型..."
                        )
                    else:
                        logger.info(
                            f"[Key#{key_idx + 1} / {current_model}] 觸發每分鐘速率限制 (3 RPM)，先嘗試其他金鑰或模型..."
                        )
        # 若所有未達每日上限的 (Key, Model) 都剛好看見 3 RPM 限制，等待 21 秒後進行下一輪 attempt
        remaining = [
            (k_i, m_n)
            for m_n in all_models
            for k_i in range(len(api_keys))
            if (k_i, m_n) not in _EXHAUSTED_KEY_MODELS
        ]
        if not remaining:
            break
        if attempt < 3:
            logger.info("等待 21 秒讓每分鐘免費速率視窗 (RPM) 重置後繼續合成...")
            time.sleep(21)

    raise RuntimeError(last_error)


def synthesize_gemini_tts_bytes(
    text: str,
    voice_name: str = "Sadaltager",
    model_name: str = "gemini-3.8-flash-tts",
    style_prompt: str = "",
) -> bytes:
    """單句呼叫 Gemini TTS 並轉為 MP3 bytes。"""
    raw_audio = request_gemini_tts_raw_audio(
        text=text, voice_name=voice_name, model_name=model_name
    )
    return convert_wav_bytes_to_mp3_bytes(raw_audio)


def split_pcm_by_silence_into_n_segments(
    pcm: np.ndarray,
    expected_texts: List[str],
    sample_rate: int = 24000,
) -> List[np.ndarray]:
    """
    【方法 A 核心演算法：連續靜音區間 + 動態規劃全域最佳切點對齊 (DP Silence-Run Aligner)】
    解決長句內部換氣停頓導致「提早斷在句尾最後幾個字前」的問題：
    1. 先在整段音訊中找出所有真正的「連續靜音區間 (Silence Runs >= 220ms)」，取每個靜音區間的正中央作為候選切點，並紀錄該靜音區間的持續長度 (duration)。
    2. 句與句之間的段落停頓（因為我們用了雙換行與句號）持續時間最長，而句中逗號或換氣停頓較短。
    3. 使用動態規劃 (Dynamic Programming) 從所有候選靜音區間中選出 (N - 1) 個切點，使得：
       - 切出的每一段音訊時長比例與該句的「有效發音字數（扣除標點符號）」高度吻合（防止累積偏移！）
       - 優先選擇靜音持續時間最長（真正句尾段落停頓）的谷底！
    """
    n_segs = len(expected_texts)
    if n_segs <= 1 or len(pcm) == 0:
        return [pcm]

    win_size = int(0.01 * sample_rate)  # 10ms 高解析度 window (240 samples)
    num_wins = len(pcm) // win_size
    if num_wins < n_segs * 10:
        return np.array_split(pcm, n_segs)

    trimmed_len = num_wins * win_size
    frames = pcm[:trimmed_len].astype(np.float32).reshape(num_wins, win_size)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    # 1. 切除整段音訊最開頭與最結尾的多餘空白，讓總長度比例基準 100% 精準對應第一句開頭到最後一句結尾
    noise_floor = max(25.0, float(np.percentile(rms, 15)))
    active_thresh = max(110.0, noise_floor * 2.5)
    active_indices = np.where(rms > active_thresh)[0]
    if len(active_indices) > 20:
        start_win = max(0, int(active_indices[0]) - 8)
        end_win = min(num_wins, int(active_indices[-1]) + 10)
        pcm = pcm[start_win * win_size : end_win * win_size]
        num_wins = len(pcm) // win_size
        frames = pcm[: num_wins * win_size].astype(np.float32).reshape(num_wins, win_size)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))

    # 2. 計算每句的「實際發音權重」：只計算中文字/英數與句內逗號微停頓，再加上固定的句間停頓常數
    def calc_spoken_weight(text: str) -> float:
        t = text.strip()
        spoken_chars = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", t))
        commas = len(re.findall(r"[，,、；;：:…]", t))
        return max(2.0, float(spoken_chars) + commas * 1.6 + 3.5)

    weights = [calc_spoken_weight(t) for t in expected_texts]
    total_weight = sum(weights)

    # 3. 找出所有「連續靜音區間 (Silence Runs)」作為候選切點
    silence_thresh = max(95.0, float(np.percentile(rms, 28)))
    is_silent = rms <= silence_thresh

    # 紀錄每個連續靜音區間: (center_win, run_len_wins, mean_rms)
    candidates: List[Tuple[int, int, float]] = []
    min_run_wins = 18  # 至少連續 180ms 靜音才可能是句間或大換氣停頓
    i = 0
    while i < num_wins:
        if is_silent[i]:
            j = i
            while j < num_wins and is_silent[j]:
                j += 1
            run_len = j - i
            # 排除離整段開頭或結尾太近 (< 350ms) 的邊界靜音
            if run_len >= min_run_wins and i > 35 and j < num_wins - 35:
                # 若一個超長靜音區間 (> 800ms)，切在偏後 55% 處（讓前句尾音自然收完）
                center_win = i + int(run_len * 0.55)
                mean_e = float(np.mean(rms[i:j]))
                candidates.append((center_win, run_len, mean_e))
            i = j
        else:
            i += 1

    # 若找到的連續靜音候選點足夠 (>= n_segs - 1)，使用動態規劃 (DP) 找出全域誤差最小的 N-1 個切點
    if len(candidates) >= n_segs - 1:
        # 在候選點前後加上起點 (win=0) 與終點 (win=num_wins)
        nodes = [(0, 999, 0.0)] + candidates + [(num_wins, 999, 0.0)]
        m_nodes = len(nodes)
        INF = 1e18
        # dp[k][idx]: 完成前 k 個句子 (k=1..n_segs)，且第 k 句結尾切在 nodes[idx] 時的最小總成本
        dp = np.full((n_segs + 1, m_nodes), INF, dtype=np.float64)
        parent = np.zeros((n_segs + 1, m_nodes), dtype=np.int32)
        dp[0][0] = 0.0

        cum_weights = np.cumsum([0.0] + weights)

        for k in range(1, n_segs + 1):
            expected_seg_wins = (weights[k - 1] / total_weight) * num_wins
            expected_cum_wins = (cum_weights[k] / total_weight) * num_wins
            min_seg_wins = max(25, int(expected_seg_wins * 0.42))
            max_seg_wins = int(expected_seg_wins * 1.85) + 80

            idx_range = [m_nodes - 1] if k == n_segs else range(1, m_nodes - 1)
            for curr_idx in idx_range:
                curr_win, run_len, _ = nodes[curr_idx]
                # 獎勵長靜音區間 (句與句之間的大停頓 run_len 通常 >= 35~70 wins，即 350~700ms)
                pause_bonus = min(65.0, float(run_len)) * 1.35

                for prev_idx in range(0, curr_idx):
                    if dp[k - 1][prev_idx] >= INF:
                        continue
                    prev_win = nodes[prev_idx][0]
                    seg_wins = curr_win - prev_win
                    if seg_wins < min_seg_wins or seg_wins > max_seg_wins:
                        continue

                    # 成本 = 該句實際長度與預期長度的相對誤差平方 + 累積位置與預期累積位置的誤差 - 長靜音獎勵
                    seg_err = ((seg_wins - expected_seg_wins) / max(30.0, expected_seg_wins)) ** 2 * 100.0
                    cum_err = ((curr_win - expected_cum_wins) / max(50.0, num_wins * 0.08)) ** 2 * 35.0
                    cost = dp[k - 1][prev_idx] + seg_err + cum_err - pause_bonus
                    if cost < dp[k][curr_idx]:
                        dp[k][curr_idx] = cost
                        parent[k][curr_idx] = prev_idx

        if dp[n_segs][m_nodes - 1] < INF:
            chosen_node_indices: List[int] = []
            curr = m_nodes - 1
            for k in range(n_segs, 0, -1):
                chosen_node_indices.append(curr)
                curr = int(parent[k][curr])
            chosen_node_indices.reverse()  # length = n_segs (end node of each segment)

            split_samples = [0] + [nodes[idx][0] * win_size for idx in chosen_node_indices[:-1]] + [len(pcm)]
            return [pcm[split_samples[i] : split_samples[i + 1]] for i in range(n_segs)]

    # Fallback: 局部搜尋最長靜音谷底
    kernel_wins = 12  # 120ms 平滑視窗
    smooth_rms = np.convolve(rms, np.ones(kernel_wins) / kernel_wins, mode="same")
    cum_weights = np.cumsum(weights)
    split_samples = [0]
    prev_cut_win = 0
    for k in range(n_segs - 1):
        target_win = int(round((cum_weights[k] / total_weight) * num_wins))
        avg_seg_wins = max(20, num_wins // n_segs)
        search_radius = max(35, int(avg_seg_wins * 0.55))
        low_win = max(prev_cut_win + 20, target_win - search_radius)
        high_win = min(num_wins - (n_segs - 1 - k) * 20, target_win + search_radius)
        if low_win >= high_win:
            best_win = max(prev_cut_win + 1, min(num_wins - 1, target_win))
        else:
            region = smooth_rms[low_win:high_win]
            best_win = low_win + int(np.argmin(region))
        split_samples.append(best_win * win_size)
        prev_cut_win = best_win
    split_samples.append(len(pcm))
    return [pcm[split_samples[i] : split_samples[i + 1]] for i in range(n_segs)]


def synthesize_gemini_speaker_batch_mp3s(
    texts: List[str],
    voice_name: str,
    model_name: str = "gemini-3.8-flash-tts",
    max_batch_chars: int = 2500,
) -> List[bytes]:
    """
    【方法 A：集合式批次送出】
    將同一位主持人（例如男主講人李子 11 句，或女搭檔小蜜 5 句）的所有中文台詞，
    用明顯的句間換行停頓打包成 1 次 Gemini TTS 請求（若超過 max_batch_chars 則自動分批），
    收到音訊後透過靜音谷底對齊切分回每一句獨立的 MP3 bytes！
    """
    if not texts:
        return []
    if len(texts) == 1:
        return [synthesize_gemini_tts_bytes(texts[0], voice_name=voice_name, model_name=model_name)]

    # 按 max_batch_chars 分批（一集 5 分鐘 Podcast 中文總共約 500~700 字，遠小於 2500 字，因此只會是 1 批 = 1 次 API 請求！）
    batches: List[List[str]] = []
    current_batch: List[str] = []
    current_chars = 0
    for t in texts:
        t_clean = t.strip()
        if current_batch and (current_chars + len(t_clean) > max_batch_chars):
            batches.append(current_batch)
            current_batch = [t_clean]
            current_chars = len(t_clean)
        else:
            current_batch.append(t_clean)
            current_chars += len(t_clean)
    if current_batch:
        batches.append(current_batch)

    all_mp3s: List[bytes] = []
    for b_idx, batch_texts in enumerate(batches, start=1):
        # 使用「。\n\n\n」確保 Gemini TTS 在每句結尾產生明顯長於句中換氣的段落大停頓 (~600-900ms)，而不唸出任何額外字詞
        normalized_lines: List[str] = []
        for line in batch_texts:
            if line and line[-1] not in "。！？!?":
                line = line + "。"
            normalized_lines.append(line)
        combined_prompt = "\n\n\n".join(normalized_lines)

        logger.info(
            f"📦 [方法A 集合式送出] 正在一次性打包合成 [{voice_name}] 共 {len(batch_texts)} 句台詞 "
            f"(總字數: {sum(len(x) for x in batch_texts)} 字，僅消耗 1 次 API 請求)..."
        )
        raw_audio = request_gemini_tts_raw_audio(
            text=combined_prompt,
            voice_name=voice_name,
            model_name=model_name,
        )
        full_pcm = extract_pcm16_24k_mono(raw_audio)
        split_pcms = split_pcm_by_silence_into_n_segments(
            pcm=full_pcm,
            expected_texts=batch_texts,
            sample_rate=24000,
        )
        for seg_pcm in split_pcms:
            all_mp3s.append(convert_pcm16_to_mp3_bytes(seg_pcm, sample_rate=24000))

    return all_mp3s


def make_silence_mp3_bytes(duration_ms: int, engine: str = "edge") -> bytes:
    """產生指定毫秒數的無聲 MP3 二進位資料（無須依賴外部 ffmpeg）。"""
    if duration_ms <= 0:
        return b""
    num_frames = max(1, round(duration_ms / FRAME_DURATION_MS))
    frame = (
        SILENT_FRAME_EDGE_24MS
        if engine in ("edge", "azure", "gemini")
        else SILENT_FRAME_GOOGLE_24MS
    )
    return frame * num_frames


def split_text_chunks(text: str, max_chars: int = 180) -> List[str]:
    """將長句切分為適合單次 TTS 請求的片段。"""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    parts = re.split(r"(?<=[。！？.!?,，；;])\s*", text)
    chunks: List[str] = []
    current = ""
    for p in parts:
        if not p:
            continue
        if len(current) + len(p) <= max_chars:
            current += p
        else:
            if current:
                chunks.append(current)
            current = p
    if current:
        chunks.append(current)
    return chunks


def synthesize_azure_official_bytes(
    text: str,
    voice: str,
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> bytes:
    """
    【免費正版 API 通道】呼叫 Microsoft Azure AI Speech 官方 REST API (Free F0 方案每月免費 50 萬字元，具 100% 商用與公開發布授權)。
    輸出格式與 Edge-TTS 完全相同 (audio-24khz-48kbitrate-mono-mp3)。
    """
    azure_key = os.environ.get("AZURE_SPEECH_KEY", "").strip()
    azure_region = os.environ.get("AZURE_SPEECH_REGION", "eastasia").strip() or "eastasia"
    if not azure_key or azure_key == "your_azure_speech_key_here":
        raise RuntimeError("未設定有效的 AZURE_SPEECH_KEY")

    url = f"https://{azure_region}.tts.speech.microsoft.com/cognitiveservices/v1"
    headers = {
        "Ocp-Apim-Subscription-Key": azure_key,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3",
        "User-Agent": "DailyBilingualPodcast/1.0",
    }
    xml_lang = "zh-TW" if voice.startswith("zh-") else "en-US"
    ssml = f"""<speak version='1.0' xml:lang='{xml_lang}'>
  <voice name='{escape(voice)}'>
    <prosody rate='{escape(rate)}' pitch='{escape(pitch)}'>{escape(text)}</prosody>
  </voice>
</speak>"""

    resp = requests.post(
        url,
        headers=headers,
        data=ssml.encode("utf-8"),
        timeout=20,
    )
    if resp.status_code != 200 or not resp.content:
        raise RuntimeError(
            f"Azure 官方 Speech API 呼叫失敗 (HTTP {resp.status_code}): {resp.text[:200]}"
        )
    return resp.content


def synthesize_google_tts_bytes(text: str, lang: str) -> bytes:
    """使用免費 Google Translate TTS 端點合成單句 MP3 (當未設定 Azure Key 且 Edge-TTS 無法連線時的緊急備援)。"""
    chunks = split_text_chunks(text, max_chars=180)
    out = bytearray()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    for chunk in chunks:
        resp = requests.get(
            "https://translate.google.com/translate_tts",
            params={
                "ie": "UTF-8",
                "client": "tw-ob",
                "tl": lang,
                "q": chunk,
            },
            headers=headers,
            timeout=15,
        )
        if resp.status_code != 200 or not resp.content:
            raise RuntimeError(
                f"Google TTS 請求失敗 (HTTP {resp.status_code}): {chunk[:30]}"
            )
        out.extend(resp.content)
    return bytes(out)


async def synthesize_edge_sentence_bytes(
    text: str,
    voice: str,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    retries: int = 1,
) -> bytes:
    """呼叫微軟 Edge-TTS Neural 神經網路語音轉為 MP3 bytes（自動帶入系統 Proxy）。"""
    proxy = get_system_proxy()
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            communicate = edge_tts.Communicate(
                text=text,
                voice=voice,
                rate=rate,
                pitch=pitch,
                proxy=proxy,
                connect_timeout=8,
                receive_timeout=15,
            )
            audio_chunks: List[bytes] = []
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    audio_chunks.append(chunk["data"])
            result = b"".join(audio_chunks)
            if result:
                return result
        except Exception as e:
            last_err = e
            if attempt < retries:
                logger.warning(f"Edge-TTS 合成重試 ({attempt}/{retries}) [{voice}]: {e}")
                await asyncio.sleep(0.6)
    raise RuntimeError(f"無法透過 Edge-TTS 合成語音 [{voice}]: {last_err}")


def build_ordered_voice_candidates(
    tts_config: Dict[str, Any],
    is_zh: bool,
    override_preset: str | None = None,
) -> List[Dict[str, str]]:
    """
    建立候選聲音清單 [dict(name, voice, rate, provider, model, style_prompt), ...]：
    1. 若為英文 (is_zh=False) 且設定了 unify_english_voice: true，則第一優先強制使用 unified_en_voice (方案4的 Ava Multilingual)，不切換主持人聲音！
    2. 若為中文且指定了 Gemini 3.8 Flash TTS 方案 (如 Sadaltager / Zephyr)，第一優先使用 Gemini 3.8 Flash TTS 合成自然台灣口語，並將同性別的微軟 Neural 語音排入緊接的備援。
    """
    candidates: List[Dict[str, str]] = []
    seen_voices = set()
    default_gemini_model = tts_config.get("gemini_tts_model", "gemini-3.8-flash-tts")

    def add_candidate(
        name: str,
        voice: str,
        rate: str,
        provider: str = "edge",
        model: str = "",
        style_prompt: str = "",
    ) -> None:
        if not voice:
            return
        if voice in GEMINI_PREBUILT_VOICES:
            provider = "gemini"
        key = (provider, voice, rate)
        if key not in seen_voices:
            seen_voices.add(key)
            candidates.append(
                {
                    "name": name,
                    "voice": voice,
                    "rate": rate,
                    "provider": provider,
                    "model": model or default_gemini_model,
                    "style_prompt": style_prompt,
                }
            )

    # 規則 1：英文部分統一使用單一聲音（方案4的 Ava Multilingual）
    if not is_zh and tts_config.get("unify_english_voice", True):
        uni_voice = tts_config.get("unified_en_voice", "en-US-AvaMultilingualNeural")
        uni_rate = tts_config.get("unified_en_rate", tts_config.get("en_rate", "-10%"))
        add_candidate("統一英文聲線 (Ava Multilingual)", uni_voice, uni_rate, provider="edge")

    presets = tts_config.get("presets", {})
    active_key = override_preset or tts_config.get("active_preset", "preset_4")

    ordered_keys: List[str] = []
    if active_key in presets:
        ordered_keys.append(active_key)
    # 若首選是男聲方案 (preset_gemini_male / preset_5 / preset_2)，備援優先排男聲方案，維持性別一致
    if active_key in ("preset_gemini_male", "preset_5", "preset_2"):
        for mk in ("preset_2", "preset_5"):
            if mk in presets and mk not in ordered_keys:
                ordered_keys.append(mk)

    for k in DEFAULT_PRESET_ORDER:
        if k in presets and k not in ordered_keys:
            ordered_keys.append(k)

    for key in ordered_keys:
        p = presets[key]
        voice = p.get("zh_voice" if is_zh else "en_voice", "")
        rate = p.get("zh_rate" if is_zh else "en_rate", "-8%")
        name = p.get("name", key)
        provider = p.get("provider", "gemini" if voice in GEMINI_PREBUILT_VOICES else "edge")
        model = p.get("model", default_gemini_model)
        style_prompt = p.get("zh_style_prompt" if is_zh else "en_style_prompt", "")
        add_candidate(
            name=name,
            voice=voice,
            rate=rate,
            provider=provider,
            model=model,
            style_prompt=style_prompt,
        )

        fallback_key = "zh_fallback_voices" if is_zh else "en_fallback_voices"
        for fb_voice in p.get(fallback_key, []) or []:
            fb_provider = "gemini" if fb_voice in GEMINI_PREBUILT_VOICES else "edge"
            add_candidate(
                name=f"{name} [同性別備援: {fb_voice}]",
                voice=fb_voice,
                rate=rate,
                provider=fb_provider,
                model=model,
            )

    if not candidates:
        voice = tts_config.get(
            "zh_voice" if is_zh else "en_voice",
            "en-US-AvaMultilingualNeural",
        )
        rate = tts_config.get("zh_rate" if is_zh else "en_rate", "-8%")
        add_candidate("預設方案", voice, rate)

    return candidates


async def synthesize_with_fallback_chain(
    text: str,
    is_zh: bool,
    tts_config: Dict[str, Any],
    preferred_engine: str,
    override_preset: str | None = None,
) -> Tuple[bytes, str]:
    """單句語音合成與備援鏈（當未啟用集合式批次合成，或針對單句英文 Ava 時呼叫）。"""
    candidates = build_ordered_voice_candidates(
        tts_config, is_zh=is_zh, override_preset=override_preset
    )
    primary = candidates[0]
    pitch = tts_config.get("zh_pitch" if is_zh else "en_pitch", "+0Hz")

    if preferred_engine == "azure" and primary["provider"] != "gemini":
        audio_bytes = synthesize_azure_official_bytes(
            text=text, voice=primary["voice"], rate=primary["rate"], pitch=pitch
        )
        return audio_bytes, "azure"

    azure_key = os.environ.get("AZURE_SPEECH_KEY", "").strip()
    has_valid_azure_key = bool(azure_key and azure_key != "your_azure_speech_key_here")

    for idx, cand in enumerate(candidates):
        voice = cand["voice"]
        provider = cand["provider"]
        rate = cand["rate"]
        if (voice, is_zh) in _UNAVAILABLE_VOICE_CACHE:
            continue

        try:
            if provider == "gemini":
                audio_bytes = await asyncio.to_thread(
                    synthesize_gemini_tts_bytes,
                    text,
                    voice,
                    cand["model"],
                    cand["style_prompt"],
                )
                return audio_bytes, "gemini"
            else:
                audio_bytes = await synthesize_edge_sentence_bytes(
                    text=text, voice=voice, rate=rate, pitch=pitch
                )
                return audio_bytes, "edge"
        except Exception as e:
            if provider != "gemini":
                _UNAVAILABLE_VOICE_CACHE.add((voice, is_zh))
            logger.warning(
                f"語音節點 [{provider}:{voice}] 暫時無法合成，已自動切換下一順位同性別語音 ({e})"
            )
            if idx == 0 and provider == "edge" and has_valid_azure_key:
                try:
                    logger.info(f"改由【微軟 Azure 官方正版 API】合成 ({voice})...")
                    audio_bytes = synthesize_azure_official_bytes(
                        text=text, voice=voice, rate=rate, pitch=pitch
                    )
                    return audio_bytes, "azure"
                except Exception as az_err:
                    logger.warning(f"Azure 官方 API 合成失敗: {az_err}")

    if has_valid_azure_key:
        edge_cands = [c for c in candidates if c["provider"] == "edge"]
        az_cand = edge_cands[0] if edge_cands else primary
        try:
            logger.info(
                f"啟用最後備選【微軟 Azure 官方免費正版 API 通道】({az_cand['voice']})..."
            )
            audio_bytes = synthesize_azure_official_bytes(
                text=text, voice=az_cand["voice"], rate=az_cand["rate"], pitch=pitch
            )
            return audio_bytes, "azure"
        except Exception as e:
            logger.warning(f"Azure 官方正版 API 備援失敗: {e}")

    logger.warning(
        "主要語音通道無法連線且未設定 AZURE_SPEECH_KEY，使用免費 Google TTS 緊急保底..."
    )
    lang = "zh-TW" if is_zh else "en"
    return synthesize_google_tts_bytes(text, lang=lang), "google"


DEFAULT_ZH_TTS_PRONUNCIATION_OVERRIDES: Dict[str, str] = {
    "沉在": "陳在",
    "沉入": "陳入",
    "沉沒": "陳沒",
    "沉船": "陳船",
    "沉底": "陳底",
    "下沉": "下陳",
    "沉澱": "陳澱",
    "沈在": "陳在",
    "沈沒": "陳沒",
    "角色": "決色",
    "酵母": "叫母",
    "發酵": "發叫",
    "液體": "意體",
    "血液": "血意",
    "唾液": "唾意",
    "黏液": "黏意",
    "毒液": "毒意",
    "重返": "蟲返",
    "重複": "蟲複",
    "重新": "蟲新",
    "重溫": "蟲溫",
    "重疊": "蟲疊",
    "蝸牛": "瓜牛",
    "微風": "維風",
    "微波": "維波",
    "微生物": "維生物",
    "數一數": "暑一暑",
    "倒數": "倒暑",
    "投降": "投祥",
    "自傳": "自撰",
    "彈簧": "談簧",
    "彈跳": "談跳",
    "彈性": "談性",
    "反彈": "反談",
    "長大": "掌大",
    "生長": "生掌",
    "成長": "成掌",
    "長高": "掌高",
}


def apply_tts_pronunciation_overrides(
    text: str,
    tts_config: Dict[str, Any] | None = None,
) -> str:
    """
    【第三層防呆：字幕與發音分離】
    僅在將中文送進 Gemini TTS / Edge-TTS 合成語音前套用破音字同音替換表，
    完全不修改顯示於 .vtt 字幕、逐字稿 JSON 與影片畫面上的正確國字。
    """
    if not text:
        return text
    overrides = dict(DEFAULT_ZH_TTS_PRONUNCIATION_OVERRIDES)
    custom = (tts_config or {}).get("pronunciation_overrides") or {}
    if isinstance(custom, dict):
        overrides.update({str(k): str(v) for k, v in custom.items() if k and v})

    spoken = text
    applied: List[str] = []
    for src, dst in sorted(overrides.items(), key=lambda kv: len(kv[0]), reverse=True):
        if src in spoken:
            spoken = spoken.replace(src, dst)
            applied.append(f"{src}->{dst}")
    if applied:
        logger.info(f"🔊 套用破音字發音修正 (僅供 TTS 唸稿，字幕保留原字): {', '.join(applied)}")
    return spoken


async def generate_episode_audio_async(
    segments: List[Dict[str, str]],
    output_mp3_path: Path,
    tts_config: Dict[str, Any],
    speakers_config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    將所有主持人/來賓的「一句中文、再一句英文」段落依各自專屬聲線合成並串接成單一 MP3 音檔。
    支援：
    - 【方法 A：集合式批次送出 (`gemini_batch_mode: true`)】：把男主講人李子全部中文打包 1 次請求、女搭檔小蜜全部中文打包 1 次請求，整集只消耗 2 次 Gemini TTS 額度！
    - 【方法 B：多組 `GEMINI_API_KEY` 輪替池】：自動收集環境變數中的所有免費 Key 輪替使用。
    """
    _UNAVAILABLE_VOICE_CACHE.clear()
    preferred_engine = tts_config.get("engine", "auto").lower()
    speakers_config = speakers_config or {}
    batch_mode = bool(tts_config.get("gemini_batch_mode", True))
    max_batch_chars = int(tts_config.get("gemini_batch_max_chars", 2500))

    speaker_presets: Dict[str, str] = {}
    speaker_names: Dict[str, str] = {}
    for spk_id, info in speakers_config.items():
        if isinstance(info, dict):
            speaker_presets[str(spk_id).strip()] = info.get(
                "voice_preset", tts_config.get("active_preset", "preset_4")
            )
            speaker_names[str(spk_id).strip()] = info.get("name", f"主持人{spk_id}")

    proxy = get_system_proxy()
    unify_en = tts_config.get("unify_english_voice", True)
    uni_en_voice = tts_config.get("unified_en_voice", "en-US-AvaMultilingualNeural")
    uni_en_rate = tts_config.get("unified_en_rate", "-10%")
    key_count = len(get_gemini_api_keys())

    if speaker_presets:
        cast_summary = []
        for spk_id, preset_key in speaker_presets.items():
            if speakers_config.get(spk_id, {}).get("enabled", True):
                zh_c = build_ordered_voice_candidates(tts_config, True, preset_key)[0]
                cast_summary.append(
                    f"{speaker_names.get(spk_id, spk_id)}({spk_id}) 中文 -> [{zh_c['provider']}] {zh_c['voice']}"
                )
        en_summary = (
            f"英文統一聲線 -> [edge] {uni_en_voice} (語速 {uni_en_rate})"
            if unify_en
            else "英文隨主持人切換"
        )
        logger.info(
            f"多主持人聲線配置：{', '.join(cast_summary)} | {en_summary} "
            f"[Gemini Keys: {key_count} 把, 集合式批次模式: {'開啟' if batch_mode else '關閉'}"
            + (f", Proxy: {proxy}]" if proxy else "]")
        )

    # =========================================================================
    # 【方法 A 執行階段】預先對所有設定為 Gemini TTS 的主持人進行「按角色集合式打包送出」
    # =========================================================================
    precomputed_zh_mp3: Dict[int, bytes] = {}
    if batch_mode and preferred_engine != "azure":
        # 依 speaker_id 分組收集該主持人在整集中的所有 (segment_index, zh_text)
        speaker_zh_groups: Dict[str, List[Tuple[int, str]]] = {}
        for idx, seg in enumerate(segments):
            zh_text = (seg.get("zh") or "").strip()
            if not zh_text:
                continue
            spk_id = str(seg.get("speaker") or "A").strip()
            speaker_zh_groups.setdefault(spk_id, []).append((idx, zh_text))

        # 優先處理句數較少、最需要靈動語氣的女搭檔小蜜 (B)，再處理男主講人李子 (A)
        sorted_spk_ids = sorted(
            speaker_zh_groups.keys(),
            key=lambda s: len(speaker_zh_groups[s]),
        )
        for spk_id in sorted_spk_ids:
            items = speaker_zh_groups[spk_id]
            override_preset = speaker_presets.get(spk_id)
            primary_cand = build_ordered_voice_candidates(
                tts_config, is_zh=True, override_preset=override_preset
            )[0]
            if primary_cand["provider"] != "gemini":
                continue

            spk_name = speaker_names.get(spk_id, f"Host {spk_id}")
            zh_texts = [apply_tts_pronunciation_overrides(t, tts_config) for _, t in items]
            try:
                batch_mp3_list = await asyncio.to_thread(
                    synthesize_gemini_speaker_batch_mp3s,
                    zh_texts,
                    primary_cand["voice"],
                    primary_cand["model"],
                    max_batch_chars,
                )
                if len(batch_mp3_list) == len(items):
                    for (seg_idx, _), mp3_data in zip(items, batch_mp3_list):
                        precomputed_zh_mp3[seg_idx] = mp3_data
                    logger.info(
                        f"✅ [{spk_name}] 集合式 Gemini TTS ({primary_cand['voice']}) 打包合成與自動切分完成 (共 {len(items)} 句)！"
                    )
            except Exception as e:
                logger.warning(
                    f"[{spk_name}] 集合式 Gemini TTS 合成未完成，將改由單句備援鏈處理: {e}"
                )

    pause_between_ms = int(tts_config.get("pause_between_zh_and_en_ms", 380))
    pause_after_ms = int(tts_config.get("pause_after_pair_ms", 680))
    pause_speaker_change_ms = int(tts_config.get("pause_on_speaker_change_ms", 480))

    output_mp3_path.parent.mkdir(parents=True, exist_ok=True)
    combined_mp3 = bytearray()
    cues: List[Dict[str, Any]] = []
    cursor_ms: float = 0.0

    # 開頭先留 300ms 緩衝靜音
    intro_silence = make_silence_mp3_bytes(300, engine="edge")
    combined_mp3.extend(intro_silence)
    cursor_ms += measure_mp3_duration_ms(intro_silence)

    used_engine = "edge"
    total = len(segments)
    for idx_zero, seg in enumerate(segments):
        idx = idx_zero + 1
        zh_text = (seg.get("zh") or "").strip()
        en_text = (seg.get("en") or "").strip()
        spk_id = str(seg.get("speaker") or "A").strip()
        spk_name = seg.get("speaker_name") or speaker_names.get(spk_id, f"Host {spk_id}")
        override_preset = speaker_presets.get(spk_id)

        logger.info(f"正在組裝與合成雙語段落 ({idx}/{total}) [{spk_name}]: {zh_text[:28]}...")

        if zh_text:
            if idx_zero in precomputed_zh_mp3:
                zh_bytes = precomputed_zh_mp3[idx_zero]
                used_engine = "gemini"
            else:
                zh_spoken = apply_tts_pronunciation_overrides(zh_text, tts_config)
                zh_bytes, used_engine = await synthesize_with_fallback_chain(
                    text=zh_spoken,
                    is_zh=True,
                    tts_config=tts_config,
                    preferred_engine=preferred_engine,
                    override_preset=override_preset,
                )
            zh_dur_ms = measure_mp3_duration_ms(zh_bytes)
            cues.append(
                {
                    "segment_index": idx_zero,
                    "lang": "zh",
                    "speaker": spk_id,
                    "speaker_name": spk_name,
                    "text": zh_text,
                    "start_ms": round(cursor_ms, 1),
                    "end_ms": round(cursor_ms + zh_dur_ms, 1),
                }
            )
            combined_mp3.extend(zh_bytes)
            cursor_ms += zh_dur_ms

            between_sil = make_silence_mp3_bytes(pause_between_ms, engine=used_engine)
            combined_mp3.extend(between_sil)
            cursor_ms += measure_mp3_duration_ms(between_sil)

        if en_text:
            en_bytes, used_engine = await synthesize_with_fallback_chain(
                text=en_text,
                is_zh=False,
                tts_config=tts_config,
                preferred_engine=preferred_engine,
                override_preset=None if unify_en else override_preset,
            )
            en_dur_ms = measure_mp3_duration_ms(en_bytes)
            cues.append(
                {
                    "segment_index": idx_zero,
                    "lang": "en",
                    "speaker": spk_id,
                    "speaker_name": spk_name,
                    "text": en_text,
                    "start_ms": round(cursor_ms, 1),
                    "end_ms": round(cursor_ms + en_dur_ms, 1),
                }
            )
            combined_mp3.extend(en_bytes)
            cursor_ms += en_dur_ms

            next_spk = (
                str(segments[idx].get("speaker") or "A").strip()
                if idx < total
                else spk_id
            )
            gap_ms = (
                pause_speaker_change_ms if next_spk != spk_id else pause_after_ms
            )
            after_sil = make_silence_mp3_bytes(gap_ms, engine=used_engine)
            combined_mp3.extend(after_sil)
            cursor_ms += measure_mp3_duration_ms(after_sil)

    try:
        output_mp3_path.write_bytes(bytes(combined_mp3))
        actual_path = output_mp3_path
    except PermissionError:
        alt_path = output_mp3_path.with_name(f"{output_mp3_path.stem}_updated.mp3")
        alt_path.write_bytes(bytes(combined_mp3))
        actual_path = alt_path
        logger.warning(
            f"原音檔 {output_mp3_path.name} 正被播放器開啟中，新音檔已另存為: {alt_path.name}"
        )

    file_size = actual_path.stat().st_size
    bytes_per_sec = 6000 if used_engine in ("edge", "azure", "gemini") else 8000
    estimated_duration_sec = (
        max(1, round(cursor_ms / 1000.0))
        if cursor_ms > 0
        else max(1, round(file_size / bytes_per_sec))
    )

    logger.info(
        f"音檔合成完成: {actual_path} "
        f"(大小: {file_size / 1024:.1f} KB, 長度約: {estimated_duration_sec // 60}分{estimated_duration_sec % 60:02d}秒, 精準字幕條數: {len(cues)})"
    )

    return {
        "file_size": file_size,
        "duration_seconds": estimated_duration_sec,
        "cues": cues,
    }


def generate_episode_audio(
    segments: List[Dict[str, str]],
    output_mp3_path: Path,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """同步包裝函式，產生多主持人雙語 Podcast MP3 音檔。"""
    tts_cfg = config.get("tts", {})
    speakers_cfg = config.get("script", {}).get("speakers", {})
    return asyncio.run(
        generate_episode_audio_async(
            segments=segments,
            output_mp3_path=output_mp3_path,
            tts_config=tts_cfg,
            speakers_config=speakers_cfg,
        )
    )
