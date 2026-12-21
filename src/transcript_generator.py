import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# MPEG Audio Layer III 查詢表（純 Python 零依賴，精準計算每個 MP3 Frame 的毫秒長度）
_BITRATES_V1_L3 = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0
]
_BITRATES_V2_L3 = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0
]
_SAMPLE_RATES = {
    3: [44100, 48000, 32000, 0],  # MPEG 1
    2: [22050, 24000, 16000, 0],  # MPEG 2
    0: [11025, 12000, 8000, 0],   # MPEG 2.5
}


def measure_mp3_duration_ms(mp3_bytes: bytes) -> float:
    """
    解析 MP3 位元流中的所有 MPEG Layer III 音訊影格，回傳精確的播放時間長度（毫秒）。
    完全不依賴外部工具，在 Windows 與 GitHub Actions Linux 上結果 100% 一致且無時間漂移。
    """
    n = len(mp3_bytes)
    if n < 4:
        return 0.0

    pos = 0
    # 跳過開頭的 ID3v2 標籤（若有）
    if n >= 10 and mp3_bytes[:3] == b"ID3":
        tag_size = (
            ((mp3_bytes[6] & 0x7F) << 21)
            | ((mp3_bytes[7] & 0x7F) << 14)
            | ((mp3_bytes[8] & 0x7F) << 7)
            | (mp3_bytes[9] & 0x7F)
        )
        pos = 10 + tag_size

    total_ms = 0.0
    while pos + 4 <= n:
        b0 = mp3_bytes[pos]
        b1 = mp3_bytes[pos + 1]
        if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
            pos += 1
            continue

        version_id = (b1 >> 3) & 0x03  # 0=v2.5, 2=v2, 3=v1
        layer_id = (b1 >> 1) & 0x03    # 1=Layer III
        b2 = mp3_bytes[pos + 2]
        bitrate_idx = (b2 >> 4) & 0x0F
        sr_idx = (b2 >> 2) & 0x03
        padding = (b2 >> 1) & 0x01

        if version_id == 1 or layer_id != 1 or bitrate_idx in (0, 15) or sr_idx == 3:
            pos += 1
            continue

        sr = _SAMPLE_RATES[version_id][sr_idx]
        if version_id == 3:
            bitrate_kbps = _BITRATES_V1_L3[bitrate_idx]
            samples_per_frame = 1152
            coeff = 144000
        else:
            bitrate_kbps = _BITRATES_V2_L3[bitrate_idx]
            samples_per_frame = 576
            coeff = 72000

        if sr <= 0 or bitrate_kbps <= 0:
            pos += 1
            continue

        frame_len = (coeff * bitrate_kbps) // sr + padding
        if frame_len < 4 or pos + frame_len > n:
            break

        # 跳過 Xing / Info / VBRI 純標頭影格（不發聲）
        frame_slice = mp3_bytes[pos : pos + min(frame_len, 64)]
        if b"Xing" not in frame_slice and b"Info" not in frame_slice and b"VBRI" not in frame_slice:
            total_ms += (samples_per_frame * 1000.0) / sr

        pos += frame_len

    return total_ms


def format_vtt_timestamp(ms: float) -> str:
    """將毫秒轉為標準 WebVTT 時間碼格式 HH:MM:SS.mmm。"""
    total_ms = max(0, int(round(ms)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{millis:03d}"


def _clean_vtt_speaker(name: str) -> str:
    return (name or "Host").replace("<", "").replace(">", "").replace("&", "").strip()


def _clean_vtt_text(text: str) -> str:
    return " ".join((text or "").replace("\r", " ").replace("\n", " ").split())


def build_webvtt_content(cues: List[Dict[str, Any]]) -> str:
    """
    將精準時間軸的雙語 cues 輸出為符合 Apple Podcasts、Podcasting 2.0、Spotify 與 HTML5 標準的 WebVTT 內容。
    """
    lines: List[str] = ["WEBVTT", ""]
    for cue in cues:
        text = _clean_vtt_text(cue.get("text", ""))
        if not text:
            continue
        start_ms = float(cue.get("start_ms", 0.0))
        end_ms = max(start_ms + 200.0, float(cue.get("end_ms", start_ms + 1000.0)))
        lang = (cue.get("lang") or "zh").lower()
        spk_name = _clean_vtt_speaker(cue.get("speaker_name") or cue.get("speaker") or "")

        if lang == "en":
            voice_label = f"{spk_name} · EN" if spk_name else "EN"
        else:
            voice_label = spk_name or "主持人"

        lines.append(f"{format_vtt_timestamp(start_ms)} --> {format_vtt_timestamp(end_ms)}")
        lines.append(f"<v {voice_label}>{text}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_webvtt(cues: List[Dict[str, Any]], output_vtt_path: Path) -> Path:
    """將雙語滾動字幕寫入 .vtt 檔案（UTF-8 無 BOM）。"""
    output_vtt_path.parent.mkdir(parents=True, exist_ok=True)
    content = build_webvtt_content(cues)
    output_vtt_path.write_text(content, encoding="utf-8")
    logger.info(
        f"📝 已產生時間軸滾動字幕檔: {output_vtt_path} (共 {len(cues)} 條雙語字幕)"
    )
    return output_vtt_path


def extract_cues_from_existing_mp3(
    mp3_path: Path,
    segments: List[Dict[str, Any]],
    silence_frame: bytes,
    min_silence_frames: int = 10,
) -> List[Dict[str, Any]]:
    """
    針對既有歷史單集 MP3，透過精準偵測當初拼接插入的無聲影格 (SILENT_FRAME_EDGE_24MS) 區段，
    100% 還原每一句中文與英文的毫秒級精準起訖時間！
    若遇特殊格式找不到對應數量的無聲分隔區段，則自動退回按字數權重估算時間軸。
    """
    raw = mp3_path.read_bytes()
    expected_items: List[Dict[str, Any]] = []
    for seg_idx, seg in enumerate(segments):
        spk_id = str(seg.get("speaker") or "A").strip()
        spk_name = str(seg.get("speaker_name") or spk_id).strip()
        zh = (seg.get("zh") or "").strip()
        en = (seg.get("en") or "").strip()
        if zh:
            expected_items.append(
                {
                    "segment_index": seg_idx,
                    "lang": "zh",
                    "speaker": spk_id,
                    "speaker_name": spk_name,
                    "text": zh,
                }
            )
        if en:
            expected_items.append(
                {
                    "segment_index": seg_idx,
                    "lang": "en",
                    "speaker": spk_id,
                    "speaker_name": spk_name,
                    "text": en,
                }
            )

    if not expected_items:
        return []

    flen = len(silence_frame)
    runs: List[tuple[int, int, int]] = []
    pos = 0
    while True:
        idx = raw.find(silence_frame, pos)
        if idx == -1:
            break
        cnt = 1
        cur = idx + flen
        while raw[cur : cur + flen] == silence_frame:
            cnt += 1
            cur += flen
        if cnt >= min_silence_frames:
            runs.append((idx, cur, cnt))
        pos = cur

    # 標準合成格式為：開頭靜音 + clip_0 + 靜音 + clip_1 + ... + clip_{K-1} + 結尾靜音 -> 共 K+1 段靜音
    if len(runs) == len(expected_items) + 1:
        cues: List[Dict[str, Any]] = []
        cursor_ms = 0.0
        prev_byte = 0

        for clip_idx, item in enumerate(expected_items):
            # 累計前一段靜音（以及任何前導 bytes）的時間
            sil_start, sil_end, _ = runs[clip_idx]
            if sil_end > prev_byte:
                cursor_ms += measure_mp3_duration_ms(raw[prev_byte:sil_end])

            next_sil_start = runs[clip_idx + 1][0]
            clip_bytes = raw[sil_end:next_sil_start]
            clip_dur_ms = measure_mp3_duration_ms(clip_bytes)

            start_ms = round(cursor_ms, 1)
            end_ms = round(cursor_ms + clip_dur_ms, 1)
            cursor_ms += clip_dur_ms
            prev_byte = next_sil_start

            cues.append(
                {
                    **item,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                }
            )
        return cues

    # 保底策略：若非標準靜音區段數量，以總長度按中英文語速權重平滑分配
    logger.warning(
        f"{mp3_path.name} 偵測到 {len(runs)} 段靜音分隔（預期 {len(expected_items) + 1}），"
        "改以總長度權重推算時間軸。"
    )
    total_ms = measure_mp3_duration_ms(raw)
    weights: List[float] = []
    for item in expected_items:
        if item["lang"] == "zh":
            weights.append(max(1.2, len(item["text"]) * 0.24))
        else:
            words = max(1, len(item["text"].split()))
            weights.append(max(1.2, words * 0.44))

    total_w = sum(weights) or 1.0
    usable_ms = max(1000.0, total_ms - 300.0)
    cursor_ms = 300.0
    cues = []
    for item, w in zip(expected_items, weights):
        dur = usable_ms * (w / total_w)
        cues.append(
            {
                **item,
                "start_ms": round(cursor_ms, 1),
                "end_ms": round(cursor_ms + max(300.0, dur - 250.0), 1),
            }
        )
        cursor_ms += dur
    return cues
