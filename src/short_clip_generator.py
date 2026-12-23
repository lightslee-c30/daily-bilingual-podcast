import argparse
import io
import json
import logging
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple
from urllib.parse import quote
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_generator import get_gemini_api_keys
from src.cover_generator import load_cjk_font
from src.script_generator import parse_json_safely

logger = logging.getLogger(__name__)

VERTICAL_GHIBLI_STYLE = (
    "Studio Ghibli anime film still, lush hand-painted watercolor and gouache brushwork, "
    "luminous warm sunlight rays, vibrant storybook colors, expressive focal subject in center, "
    "cinematic vertical 9:16 framing, no text, no letters, no watermark"
)


def _find_ffmpeg() -> str:
    local_ff = PROJECT_ROOT / ".venv" / "Scripts" / "ffmpeg.exe"
    if local_ff.exists():
        return str(local_ff)
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _wrap_text(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 3,
) -> List[str]:
    clean = " ".join((text or "").split())
    if not clean:
        return []
    raw_tokens = re.findall(r"[A-Za-z0-9'’-]+\s*|.", clean)
    trailing_punct = set("！!？?。，、：；」』）)》】.,;:")
    tokens: List[str] = []
    for tok in raw_tokens:
        if tokens and len(tok.strip()) == 1 and tok.strip() in trailing_punct:
            tokens[-1] += tok
        else:
            tokens.append(tok)

    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    lines: List[str] = []
    cur = ""
    for tok in tokens:
        cand = cur + tok
        bbox = dummy.textbbox((0, 0), cand.strip(), font=font)
        if bbox[2] - bbox[0] <= max_width:
            cur = cand
        else:
            if cur.strip():
                lines.append(cur.strip())
            cur = tok.lstrip()
            if len(lines) >= max_lines:
                break
    if cur.strip() and len(lines) < max_lines:
        lines.append(cur.strip())
    elif len(lines) == max_lines and cur.strip():
        last = lines[-1]
        if len(last) > 2:
            lines[-1] = last[:-1] + "…"
    return lines


def pick_best_segment_range(
    segments: List[Dict[str, Any]],
    cues: List[Dict[str, Any]],
    min_sec: float = 30.0,
    max_sec: float = 48.0,
) -> Tuple[int, int]:
    """
    自動挑選整集最精彩的 30~48 秒互動區段（嚴格 < 55 秒確保歸類為 YouTube Shorts）：
    優先選擇包含男主講 (A) 拋出知識亮點＋女搭檔小蜜 (B) 活潑吐槽的完整連續對話。
    """
    seg_times: Dict[int, Tuple[float, float]] = {}
    for c in cues:
        si = int(c["segment_index"])
        st = float(c["start_ms"]) / 1000.0
        ed = float(c["end_ms"]) / 1000.0
        if si not in seg_times:
            seg_times[si] = (st, ed)
        else:
            seg_times[si] = (min(seg_times[si][0], st), max(seg_times[si][1], ed))

    best = (2, min(len(segments) - 1, 4))
    best_score = -999.0
    # 跳過開場問候 (seg 0, 1) 與結尾道別 (最後 2 句)
    start_lo = 2 if len(segments) > 6 else 0
    end_hi = max(start_lo + 2, len(segments) - 2)

    for s in range(start_lo, end_hi):
        if s not in seg_times:
            continue
        for e in range(s + 1, min(end_hi + 1, s + 5)):
            if e not in seg_times:
                continue
            dur = seg_times[e][1] - seg_times[s][0]
            if not (min_sec <= dur <= max_sec):
                continue
            window = segments[s : e + 1]
            speakers = [str(w.get("speaker") or "A") for w in window]
            b_count = speakers.count("B")
            a_count = speakers.count("A")
            # 理想互動：A 開場介紹 -> B 吐槽 -> A 解謎
            score = 0.0
            if a_count >= 1 and b_count >= 1:
                score += 18.0
            if speakers[0] == "A":
                score += 6.0
            if any("？" in (w.get("zh") or "") or "！" in (w.get("zh") or "") for w in window):
                score += 4.0
            # 偏好 36~44 秒黃金 Shorts 長度
            score -= abs(dur - 40.0) * 0.35
            if score > best_score:
                best_score = score
                best = (s, e)

    return best


def plan_short_metadata_and_scenes(
    episode: Dict[str, Any],
    start_seg: int,
    end_seg: int,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    呼叫免費 Gemini 2.5 Flash 根據挑選出的精華片段，自動規劃：
    1. hook_title: 畫面上方吸睛短標題 (<= 13 字)
    2. youtube_title: YouTube Shorts 標題 (含 #Shorts)
    3. scene_prompts: 3 段對應劇情的 9:16 英文分鏡插畫提示詞
    4. particle_theme: "bubbles" (海洋/水) 或 "sparkles" (通用吉卜力微光)
    若 Gemini 暫時不可用，自動使用高品質規則備援。
    """
    segments = episode.get("segments", [])
    window = segments[start_seg : end_seg + 1]
    dialogue_text = "\n".join(
        f"- [{s.get('speaker_name', s.get('speaker', 'A'))}] {s.get('zh', '')} / {s.get('en', '')}"
        for s in window
    )
    ep_title = episode.get("episode_title", "每日雙語知識秀")
    ep_summary = episode.get("episode_summary", "")

    # 預設保底值
    short_clean_title = ep_title.replace("今日雙語知識秀：", "").strip()
    fallback_hook = short_clean_title.split("、")[0].split("，")[0][:13]
    fallback_prompt = episode.get("cover_prompt") or f"Whimsical storybook scene about {fallback_hook}"
    water_keywords = ("海", "魚", "鯨", "豚", "河", "水", "溪", "鱷", "章魚", "潛", "洋")
    default_theme = "bubbles" if any(k in dialogue_text for k in water_keywords) else "sparkles"

    fallback = {
        "hook_title": fallback_hook,
        "youtube_title": f"{fallback_hook}｜李子與小蜜雙語知識秀 #Shorts",
        "scene_prompts": [
            f"{fallback_prompt}, wide establishing shot",
            f"{fallback_prompt}, expressive close-up character view",
            f"{fallback_prompt}, magical sunlit wonder moment",
        ],
        "particle_theme": default_theme,
    }

    api_keys = get_gemini_api_keys()
    if not api_keys:
        return fallback

    model_name = config.get("script", {}).get("model", "gemini-2.5-flash")
    prompt = f"""你是專業的 YouTube Shorts 雙語科普短影音編導！
請根據以下這段 35~45 秒的 Podcast 精華對話，產出一個嚴格符合 JSON 格式的企劃：

【本集標題】：{ep_title}
【本集簡介】：{ep_summary}
【精華片段對話】：
{dialogue_text}

請輸出 JSON 物件（只輸出純 JSON，不要 Markdown 圍欄）：
{{
  "hook_title": "放在影片頂部的超吸睛繁體中文疑問或驚嘆短標題，嚴格 7~13 個中文字（例如：海豚竟然睜一隻眼睡覺？）",
  "youtube_title": "YouTube Shorts 標題（繁體中文，45字內，結尾加上 #Shorts #雙語Podcast）",
  "particle_theme": "若這段對話主題與海洋、河流、水中生物有關請填 bubbles，否則填 sparkles",
  "scene_prompts": [
    "English vivid visual prompt (15~25 words) for Shot 1 matching the opening sentence, ONE clear hero subject, vertical 9:16 composition, NO text",
    "English vivid visual prompt (15~25 words) for Shot 2 matching Mia's fun reaction/imagination, whimsical close-up, vertical 9:16 composition, NO text",
    "English vivid visual prompt (15~25 words) for Shot 3 matching the cool science/story reveal, magical dramatic angle, vertical 9:16 composition, NO text"
  ]
}}"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.65,
            "responseMimeType": "application/json",
        },
    }

    for key in api_keys[:3]:
        try:
            resp = requests.post(url, params={"key": key}, json=payload, timeout=30)
            if resp.status_code != 200:
                continue
            raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = parse_json_safely(raw_text)
            scenes = parsed.get("scene_prompts") or []
            if len(scenes) >= 3 and parsed.get("hook_title"):
                yt_title = str(parsed.get("youtube_title") or fallback["youtube_title"]).strip()
                if "#Shorts" not in yt_title and "#shorts" not in yt_title:
                    yt_title = f"{yt_title} #Shorts"
                return {
                    "hook_title": str(parsed["hook_title"]).strip()[:15],
                    "youtube_title": yt_title[:95],
                    "scene_prompts": [str(s).strip() for s in scenes[:3]],
                    "particle_theme": (
                        "bubbles"
                        if str(parsed.get("particle_theme", "")).lower() == "bubbles"
                        else default_theme
                    ),
                }
        except Exception as e:
            logger.warning(f"Gemini 短片分鏡企劃呼叫失敗，嘗試下一把 Key 或使用備援: {e}")

    return fallback


def fetch_vertical_scene_images(
    scene_prompts: List[str],
    out_dir: Path,
    base_seed: int,
    max_retries: int = 3,
    cooldown_sec: int = 20,
) -> List[Path]:
    """透過免費 Pollinations.ai 抓取 3 張滿版 9:16 (768x1344 -> 1296x2304) 吉卜力分鏡圖。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    saved: List[Path] = []

    for idx, prompt in enumerate(scene_prompts):
        full_prompt = f"{prompt.strip()}, {VERTICAL_GHIBLI_STYLE}"
        seed = (base_seed + idx * 137) % 999999
        url = (
            f"https://image.pollinations.ai/prompt/{quote(full_prompt)}"
            f"?width=768&height=1344&nologo=true&seed={seed}"
        )
        img_obj = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.get(url, headers=headers, timeout=55)
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if resp.status_code == 200 and "image" in ctype and len(resp.content) > 15000:
                    img_obj = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    break
                logger.warning(
                    f"分鏡 {idx + 1} Pollinations 回應異常 (第 {attempt}/{max_retries} 次, "
                    f"HTTP {resp.status_code}, {len(resp.content)}B)"
                )
                if resp.status_code in (402, 429, 500, 502, 503, 504) and attempt < max_retries:
                    time.sleep(cooldown_sec * attempt)
                    continue
                break
            except Exception as e:
                logger.warning(f"分鏡 {idx + 1} 連線失敗 (第 {attempt}/{max_retries} 次): {e}")
                if attempt < max_retries:
                    time.sleep(cooldown_sec)

        if img_obj is not None:
            w, h = img_obj.size
            cropped = img_obj.crop((0, 0, w, int(h * 0.95)))
            dest = out_dir / f"scene_{idx + 1}.jpg"
            _prepare_vertical_pil(cropped).save(dest, format="JPEG", quality=92)
            saved.append(dest)
            logger.info(f"🎨 已取得滿版 9:16 分鏡 {idx + 1}/{len(scene_prompts)}: {dest.name}")

        if idx < len(scene_prompts) - 1:
            time.sleep(cooldown_sec)

    return saved


def _extract_audio_pcm_and_clip(
    ffmpeg_exe: str,
    src_mp3: Path,
    start_sec: float,
    duration_sec: float,
    clip_audio_path: Path,
    sample_rate: int = 16000,
) -> np.ndarray:
    """裁切精華片段音檔並解碼單聲道 PCM 供即時聲波律動計算。"""
    clip_audio_path.parent.mkdir(parents=True, exist_ok=True)
    fade_out_start = max(0.2, duration_sec - 0.35)
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{duration_sec:.3f}",
            "-i",
            str(src_mp3),
            "-af",
            f"afade=t=in:st=0:d=0.15,afade=t=out:st={fade_out_start:.3f}:d=0.35",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            str(clip_audio_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    res = subprocess.run(
        [
            ffmpeg_exe,
            "-i",
            str(clip_audio_path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _compute_waveform_bars(
    pcm: np.ndarray,
    total_frames: int,
    fps: int,
    sample_rate: int = 16000,
    num_bars: int = 16,
) -> np.ndarray:
    bars = np.zeros((total_frames, num_bars), dtype=np.float32)
    win = max(512, int(sample_rate / fps))
    center_shape = np.array(
        [0.45 + 0.55 * math.sin(math.pi * (i + 0.5) / num_bars) for i in range(num_bars)],
        dtype=np.float32,
    )
    half = num_bars // 2

    frame_rms = np.zeros(total_frames, dtype=np.float32)
    for f in range(total_frames):
        s0 = int((f / fps) * sample_rate)
        chunk = pcm[s0 : s0 + win]
        if len(chunk) >= 64:
            frame_rms[f] = float(np.sqrt(np.mean(chunk * chunk)))
    ref_rms = (
        float(np.percentile(frame_rms[frame_rms > 0.001], 88))
        if np.any(frame_rms > 0.001)
        else 0.08
    )
    ref_rms = max(0.02, ref_rms)

    for f in range(total_frames):
        s0 = int((f / fps) * sample_rate)
        chunk = pcm[s0 : s0 + win]
        if len(chunk) < 64:
            continue
        rms = frame_rms[f]
        spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
        lo = max(1, int(100 * len(chunk) / sample_rate))
        hi = min(len(spec), int(4500 * len(chunk) / sample_rate))
        band = spec[lo:hi]
        if len(band) >= half:
            splits = np.array_split(band, half)
            half_vals = np.array([float(np.mean(sp)) for sp in splits], dtype=np.float32)
            max_v = float(np.max(half_vals)) or 1.0
            norm = (half_vals / max_v) ** 0.65
            amp = min(1.0, (rms / ref_rms) ** 0.75)
            sym = np.concatenate([norm[::-1], norm])
            bars[f] = np.clip(0.16 + amp * (0.28 + 0.72 * sym) * center_shape, 0.16, 1.0)

    for f in range(1, total_frames):
        bars[f] = 0.60 * bars[f] + 0.40 * bars[f - 1]
    return bars


def _draw_stroked_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: Tuple[int, int, int, int],
    stroke_fill: Tuple[int, int, int, int] = (7, 16, 30, 220),
    stroke_width: int = 4,
    anchor: str = "ma",
) -> None:
    x, y = xy
    draw.text((x + 3, y + 5), text, fill=(4, 10, 22, 165), font=font, anchor=anchor)
    draw.text(
        (x, y),
        text,
        fill=fill,
        font=font,
        anchor=anchor,
        stroke_width=stroke_width,
        stroke_fill=stroke_fill,
    )


def _ken_burns_frame(
    img: Image.Image,
    out_w: int,
    out_h: int,
    local_p: float,
    motion_type: int,
) -> Image.Image:
    iw, ih = img.size
    ease = local_p * local_p * (3.0 - 2.0 * local_p)
    if motion_type % 3 == 0:
        zoom = 1.02 + 0.22 * ease
        cx = iw * (0.48 + 0.04 * ease)
        cy = ih * (0.54 - 0.06 * ease)
    elif motion_type % 3 == 1:
        zoom = 1.24 - 0.20 * ease
        cx = iw * (0.53 - 0.05 * ease)
        cy = ih * (0.48 + 0.03 * ease)
    else:
        zoom = 1.03 + 0.21 * ease
        cx = iw * (0.50 + 0.03 * math.sin(ease * math.pi))
        cy = ih * (0.55 - 0.08 * ease)

    crop_w = iw / zoom
    crop_h = ih / zoom
    x1 = max(0.0, min(iw - crop_w, cx - crop_w / 2.0))
    y1 = max(0.0, min(ih - crop_h, cy - crop_h / 2.0))
    return img.crop((x1, y1, x1 + crop_w, y1 + crop_h)).resize(
        (out_w, out_h), Image.Resampling.BILINEAR
    )


def _prepare_vertical_pil(im: Image.Image, target_w: int = 1296, target_h: int = 2304) -> Image.Image:
    im = im.convert("RGB")
    iw, ih = im.size
    target_ratio = target_w / target_h
    if iw / ih > target_ratio:
        new_w = int(ih * target_ratio)
        left = (iw - new_w) // 2
        im = im.crop((left, 0, left + new_w, ih))
    else:
        new_h = int(iw / target_ratio)
        im = im.crop((0, 0, iw, new_h))
    return im.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _prepare_vertical_scene(img_path: Path, target_w: int = 1296, target_h: int = 2304) -> Image.Image:
    return _prepare_vertical_pil(Image.open(img_path), target_w=target_w, target_h=target_h)


def generate_cinematic_short_clip(
    episode_date: str,
    output_mp4_path: Path,
    start_seg: int | None = None,
    end_seg: int | None = None,
    hook_title: str = "",
    scenes_dir: Path | None = None,
    particle_theme: str = "sparkles",
    fps: int = 24,
    save_previews: bool = False,
) -> Dict[str, Any]:
    """
    產出 100% 滿版 9:16 電影感吉卜力雙語短片（1080x1920 H.264 MP4）。
    """
    docs_dir = PROJECT_ROOT / "docs"
    ep_dir = docs_dir / "episodes"
    json_path = ep_dir / f"{episode_date}.json"
    mp3_path = ep_dir / f"{episode_date}.mp3"

    ep = json.loads(json_path.read_text(encoding="utf-8"))
    segments = ep.get("segments", [])
    cues = ep.get("cues", [])

    if start_seg is None or end_seg is None:
        start_seg, end_seg = pick_best_segment_range(segments, cues)

    selected_cues = [c for c in cues if start_seg <= int(c["segment_index"]) <= end_seg]
    if not selected_cues:
        raise ValueError(f"找不到 segment {start_seg}..{end_seg} 的時間軸字幕資料")

    clip_start_sec = max(0.0, float(selected_cues[0]["start_ms"]) / 1000.0 - 0.15)
    clip_end_sec = float(selected_cues[-1]["end_ms"]) / 1000.0 + 0.45
    duration_sec = clip_end_sec - clip_start_sec

    rel_cues = []
    seg_pairs: Dict[int, Dict[str, Any]] = {}
    seg_bounds: Dict[int, List[float]] = {}
    for c in selected_cues:
        si = int(c["segment_index"])
        rs = float(c["start_ms"]) / 1000.0 - clip_start_sec
        re_ = float(c["end_ms"]) / 1000.0 - clip_start_sec
        rel_cues.append({**c, "rel_start": rs, "rel_end": re_})
        if si not in seg_pairs:
            seg = segments[si]
            seg_pairs[si] = {
                "speaker": str(seg.get("speaker") or "A"),
                "speaker_name": str(seg.get("speaker_name") or c.get("speaker_name") or "李子 (Lee)"),
                "zh": (seg.get("zh") or "").strip(),
                "en": (seg.get("en") or "").strip(),
            }
            seg_bounds[si] = [rs, re_]
        else:
            seg_bounds[si][0] = min(seg_bounds[si][0], rs)
            seg_bounds[si][1] = max(seg_bounds[si][1], re_)

    scene_paths: List[Path] = []
    if scenes_dir and scenes_dir.exists():
        scene_paths = sorted(scenes_dir.glob("*.jpg")) + sorted(scenes_dir.glob("*.png"))
    if not scene_paths:
        fallback_cover = ep_dir / f"{episode_date}.jpg"
        if fallback_cover.exists():
            # 裁掉原單集封面底部文字區，保留純淨插畫
            cov = Image.open(fallback_cover).convert("RGB")
            cw, ch = cov.size
            clean_art = cov.crop((0, int(ch * 0.08), cw, int(ch * 0.68)))
            scene_imgs = [_prepare_vertical_pil(clean_art)]
        else:
            scene_imgs = [_prepare_vertical_scene(docs_dir / "cover.jpg")]
    else:
        scene_imgs = [_prepare_vertical_scene(p) for p in scene_paths]

    ordered_segs = sorted(seg_bounds.keys())
    num_scenes = len(scene_imgs)
    scene_schedule: List[Tuple[float, float, int]] = []
    if num_scenes == len(ordered_segs):
        for i, si in enumerate(ordered_segs):
            s_t = 0.0 if i == 0 else seg_bounds[si][0]
            e_t = duration_sec if i == num_scenes - 1 else seg_bounds[ordered_segs[i + 1]][0]
            scene_schedule.append((s_t, e_t, i))
    else:
        step = duration_sec / num_scenes
        for i in range(num_scenes):
            scene_schedule.append((i * step, (i + 1) * step, i))

    logger.info(
        f"正在合成滿版電影感短片 ({episode_date}, seg {start_seg}..{end_seg}, "
        f"{num_scenes} 組滿版 9:16 分鏡, 總長 {duration_sec:.1f} 秒)..."
    )

    ffmpeg_exe = _find_ffmpeg()
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_audio = output_mp4_path.with_suffix(".tmp.m4a")
    pcm = _extract_audio_pcm_and_clip(ffmpeg_exe, mp3_path, clip_start_sec, duration_sec, tmp_audio)

    W, H = 1080, 1920
    total_frames = max(1, int(round(duration_sec * fps)))
    wave_bars = _compute_waveform_bars(pcm, total_frames=total_frames, fps=fps, num_bars=16)

    grad_overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad_overlay)
    for y in range(290):
        a = int(125 * ((1.0 - y / 290.0) ** 1.6))
        gdraw.line([(0, y), (W, y)], fill=(4, 15, 32, a))
    for y in range(1240, H):
        p = (y - 1240) / (H - 1240)
        a = int(195 * (p ** 1.45))
        gdraw.line([(0, y), (W, y)], fill=(3, 12, 26, a))

    font_brand = load_cjk_font(30)
    font_hook = load_cjk_font(54)
    font_spk = load_cjk_font(30)
    font_zh_big = load_cjk_font(54)
    font_zh_dim = load_cjk_font(38)
    font_en_big = load_cjk_font(44)
    font_en_dim = load_cjk_font(34)

    _draw_stroked_text(
        gdraw,
        (W // 2, 92),
        f"李子與小蜜的每日雙語知識秀  ·  EP {episode_date}",
        font=font_brand,
        fill=(224, 242, 254, 240),
        stroke_width=3,
        anchor="ma",
    )
    if hook_title.strip():
        _draw_stroked_text(
            gdraw,
            (W // 2, 146),
            hook_title.strip(),
            font=font_hook,
            fill=(254, 240, 138, 255),
            stroke_fill=(6, 18, 36, 235),
            stroke_width=5,
            anchor="ma",
        )

    rng = random.Random(hash(episode_date) & 0xFFFFFFFF)
    particles = []
    for _ in range(30):
        particles.append(
            {
                "x0": rng.uniform(50, W - 50),
                "y0": rng.uniform(0, H),
                "r": rng.uniform(5, 18) if particle_theme == "bubbles" else rng.uniform(3, 11),
                "vy": rng.uniform(45, 115) if particle_theme == "bubbles" else rng.uniform(22, 65),
                "sway_amp": rng.uniform(10, 32),
                "sway_freq": rng.uniform(0.5, 1.4),
                "phase": rng.uniform(0, math.tau),
                "alpha": rng.randint(55, 135),
                "warm": rng.random() > 0.45,
            }
        )

    sub_layer_cache: Dict[int, Tuple[Image.Image, int, int]] = {}
    for ci, cue in enumerate(rel_cues):
        si = int(cue["segment_index"])
        pair = seg_pairs[si]
        lang = str(cue.get("lang", "zh")).lower()
        spk = pair["speaker"]
        spk_name = pair["speaker_name"]
        spk_color = (244, 114, 182) if spk == "B" else (56, 189, 248)

        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ldraw = ImageDraw.Draw(layer)

        zh_font = font_zh_big if lang == "zh" else font_zh_dim
        en_font = font_en_big if lang == "en" else font_en_dim
        zh_fill = (255, 255, 255, 255) if lang == "zh" else (203, 213, 225, 200)
        en_fill = (254, 240, 138, 255) if lang == "en" else (186, 230, 253, 210)

        zh_lines = _wrap_text(pair["zh"], zh_font, max_width=W - 110, max_lines=3)
        en_lines = _wrap_text(pair["en"], en_font, max_width=W - 110, max_lines=3)

        zh_lh = 70 if lang == "zh" else 50
        en_lh = 58 if lang == "en" else 46
        total_h = len(zh_lines) * zh_lh + 18 + len(en_lines) * en_lh
        start_y = 1715 - total_h

        pill_y = start_y - 68
        sbox = ldraw.textbbox((0, 0), spk_name, font=font_spk)
        sw = (sbox[2] - sbox[0]) + 42
        px0 = W // 2 - sw // 2 - 110
        ldraw.rounded_rectangle(
            [(px0, pill_y), (px0 + sw, pill_y + 48)],
            radius=24,
            fill=(8, 20, 38, 175),
            outline=(*spk_color, 235),
            width=3,
        )
        ldraw.text(
            (px0 + sw // 2, pill_y + 24),
            spk_name,
            fill=(*spk_color, 255),
            anchor="mm",
            font=font_spk,
        )

        cur_y = start_y
        for line in zh_lines:
            _draw_stroked_text(
                ldraw,
                (W // 2, cur_y),
                line,
                font=zh_font,
                fill=zh_fill,
                stroke_width=5 if lang == "zh" else 3,
                anchor="ma",
            )
            cur_y += zh_lh

        cur_y += 14
        for line in en_lines:
            _draw_stroked_text(
                ldraw,
                (W // 2, cur_y),
                line,
                font=en_font,
                fill=en_fill,
                stroke_width=5 if lang == "en" else 3,
                anchor="ma",
            )
            cur_y += en_lh

        sub_layer_cache[ci] = (layer, px0 + sw + 24, pill_y + 24)

    ff_cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(tmp_audio),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_mp4_path),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    preview_frames: Dict[str, Path] = {}
    last_cue_idx = 0
    CROSSFADE_SEC = 0.85

    for f in range(total_frames):
        t = f / fps
        progress = f / max(1, total_frames - 1)

        cur_sc = 0
        for idx_sc, (s_t, e_t, _) in enumerate(scene_schedule):
            if s_t <= t <= e_t or idx_sc == len(scene_schedule) - 1:
                cur_sc = idx_sc
                break
        s_t, e_t, sc_img_idx = scene_schedule[cur_sc]
        local_p = max(0.0, min(1.0, (t - s_t) / max(0.1, e_t - s_t)))
        base_rgb = _ken_burns_frame(scene_imgs[sc_img_idx], W, H, local_p, sc_img_idx)

        if cur_sc + 1 < len(scene_schedule) and (e_t - t) < CROSSFADE_SEC:
            blend_alpha = max(0.0, min(1.0, 1.0 - (e_t - t) / CROSSFADE_SEC))
            _, _, next_img_idx = scene_schedule[cur_sc + 1]
            next_rgb = _ken_burns_frame(scene_imgs[next_img_idx], W, H, 0.0, next_img_idx)
            base_rgb = Image.blend(base_rgb, next_rgb, blend_alpha)

        frame = base_rgb.convert("RGBA")

        p_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(p_layer)
        for pt in particles:
            py = (pt["y0"] - pt["vy"] * t) % (H + 80) - 40
            px = pt["x0"] + pt["sway_amp"] * math.sin(pt["sway_freq"] * t + pt["phase"])
            r = pt["r"]
            a = pt["alpha"]
            if particle_theme == "bubbles":
                pdraw.ellipse(
                    [(px - r, py - r), (px + r, py + r)],
                    fill=(186, 230, 253, int(a * 0.25)),
                    outline=(224, 242, 254, a),
                    width=2,
                )
                hl = max(2.0, r * 0.28)
                pdraw.ellipse(
                    [(px - r * 0.45, py - r * 0.45), (px - r * 0.45 + hl, py - r * 0.45 + hl)],
                    fill=(255, 255, 255, min(230, a + 65)),
                )
            else:
                twinkle = 0.55 + 0.45 * math.sin(2.4 * t + pt["phase"])
                fa = int(a * twinkle)
                glow_col = (254, 240, 138) if pt["warm"] else (186, 230, 253)
                pdraw.ellipse(
                    [(px - r * 1.6, py - r * 1.6), (px + r * 1.6, py + r * 1.6)],
                    fill=(*glow_col, int(fa * 0.30)),
                )
                pdraw.ellipse(
                    [(px - r * 0.65, py - r * 0.65), (px + r * 0.65, py + r * 0.65)],
                    fill=(255, 255, 255, min(235, fa + 55)),
                )
        frame = Image.alpha_composite(frame, p_layer)
        frame = Image.alpha_composite(frame, grad_overlay)

        cur_idx = last_cue_idx
        for ci, cue in enumerate(rel_cues):
            if cue["rel_start"] - 0.05 <= t <= cue["rel_end"] + 0.35:
                cur_idx = ci
                break
        last_cue_idx = cur_idx
        active_cue = rel_cues[cur_idx]
        active_lang = str(active_cue.get("lang", "zh")).lower()
        active_spk = str(active_cue.get("speaker", "A"))

        sub_layer, wx0, wy_mid = sub_layer_cache[cur_idx]
        frame = Image.alpha_composite(frame, sub_layer)

        draw = ImageDraw.Draw(frame)
        if active_lang == "en":
            bar_color = (254, 240, 138, 240)
        elif active_spk == "B":
            bar_color = (244, 114, 182, 240)
        else:
            bar_color = (56, 189, 248, 240)

        num_bars = wave_bars.shape[1]
        for bi in range(num_bars):
            bh = max(8, int(wave_bars[f, bi] * 42))
            bx = wx0 + bi * 12
            draw.rounded_rectangle(
                [(bx, wy_mid - bh // 2), (bx + 7, wy_mid + bh // 2)],
                radius=4,
                fill=bar_color,
            )

        draw.rectangle([(0, H - 10), (W, H)], fill=(15, 23, 42, 130))
        draw.rectangle([(0, H - 10), (int(W * progress), H)], fill=(125, 211, 252, 235))

        rgb_frame = frame.convert("RGB")
        assert proc.stdin is not None
        proc.stdin.write(rgb_frame.tobytes())

        if save_previews:
            for tag, target_t in [("shot1", 4.5), ("shot2", duration_sec * 0.45), ("shot3", duration_sec * 0.82)]:
                if tag not in preview_frames and t >= target_t:
                    p = output_mp4_path.with_name(f"{output_mp4_path.stem}_{tag}.jpg")
                    rgb_frame.save(p, quality=88)
                    preview_frames[tag] = p

    assert proc.stdin is not None
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    tmp_audio.unlink(missing_ok=True)
    if ret != 0:
        raise RuntimeError(f"FFmpeg 轉檔失敗 (code {ret}): {err[-400:]}")

    size_mb = output_mp4_path.stat().st_size / (1024 * 1024)
    logger.info(
        f"🎬 滿版電影感短片製作完成: {output_mp4_path} "
        f"({size_mb:.2f} MB, {duration_sec:.1f} 秒, 1080x1920)"
    )
    return {
        "mp4_path": output_mp4_path,
        "duration_seconds": round(duration_sec, 1),
        "start_seg": start_seg,
        "end_seg": end_seg,
        "preview_frames": preview_frames,
    }


def build_daily_short_video(
    episode_date: str,
    config: Dict[str, Any],
    output_mp4_path: Path,
    start_seg: int | None = None,
    end_seg: int | None = None,
    hook_title: str = "",
    scenes_dir: Path | None = None,
    save_previews: bool = False,
) -> Dict[str, Any]:
    """
    全自動一鍵流程：讀取單集 JSON -> 自動挑最精彩 30~48 秒 -> Gemini 規劃標題與 3 段分鏡 ->
    自動抓 3 張 9:16 吉卜力滿版圖 -> 合成 1080x1920 MP4 -> 組裝 YouTube Shorts 導流說明欄。
    """
    pod_cfg = config.get("podcast", {})
    yt_cfg = pod_cfg.get("youtube_shorts", {})
    ep_path = PROJECT_ROOT / "docs" / "episodes" / f"{episode_date}.json"
    ep = json.loads(ep_path.read_text(encoding="utf-8"))
    segments = ep.get("segments", [])
    cues = ep.get("cues", [])

    min_sec = float(yt_cfg.get("target_min_sec", 30))
    max_sec = float(yt_cfg.get("target_max_sec", 48))
    if start_seg is None or end_seg is None:
        start_seg, end_seg = pick_best_segment_range(segments, cues, min_sec=min_sec, max_sec=max_sec)

    plan = plan_short_metadata_and_scenes(ep, start_seg, end_seg, config)
    final_hook = hook_title.strip() or plan["hook_title"]
    particle_theme = plan["particle_theme"]

    with tempfile.TemporaryDirectory(prefix="yt_scenes_") as tmp_dir:
        active_scenes_dir = scenes_dir
        if active_scenes_dir is None and yt_cfg.get("generate_ai_scenes", True):
            seed = int(episode_date.replace("-", "")) if episode_date.replace("-", "").isdigit() else 202612
            fetched = fetch_vertical_scene_images(
                scene_prompts=plan["scene_prompts"],
                out_dir=Path(tmp_dir),
                base_seed=seed,
            )
            if fetched:
                active_scenes_dir = Path(tmp_dir)

        render_info = generate_cinematic_short_clip(
            episode_date=episode_date,
            output_mp4_path=output_mp4_path,
            start_seg=start_seg,
            end_seg=end_seg,
            hook_title=final_hook,
            scenes_dir=active_scenes_dir,
            particle_theme=particle_theme,
            save_previews=save_previews,
        )

    # 組裝完整 YouTube Shorts 導流說明欄（附網頁即時滾動字幕版 / Spotify / Apple Podcasts 連結）
    base_url = str(pod_cfg.get("base_url") or "https://daily-bilingual-podcast.pages.dev").rstrip("/")
    spotify_url = str(yt_cfg.get("spotify_show_url") or "").strip()
    apple_url = str(yt_cfg.get("apple_show_url") or "").strip()

    desc_lines = [
        f"🎙️ 完整 5 分鐘雙語單集：{ep.get('episode_title', '')}",
        "",
        ep.get("episode_summary", ""),
        "",
        "👇 免費收聽完整單集＋中英雙語滾動字幕：",
        f"🌐 網頁同步雙語字幕版：{base_url}",
    ]
    if spotify_url:
        desc_lines.append(f"🎧 Spotify：{spotify_url}")
    if apple_url:
        desc_lines.append(f"🍎 Apple Podcasts：{apple_url}")
    desc_lines.extend(
        [
            "",
            "✨ 每天 5 分鐘，跟著李子 (Lee) 與小蜜 (Mia) 一句中文、一句簡單英文輕鬆長知識！",
            "#Shorts #每日雙語知識秀 #親子英文 #英文聽力 #科普冷知識 #Podcast",
        ]
    )

    tags = list(yt_cfg.get("default_tags") or ["Shorts", "每日雙語知識秀", "親子英文", "科普冷知識", "Podcast"])
    return {
        **render_info,
        "episode_date": episode_date,
        "hook_title": final_hook,
        "youtube_title": plan["youtube_title"],
        "youtube_description": "\n".join(desc_lines),
        "youtube_tags": tags,
        "particle_theme": particle_theme,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="全自動免費產出滿版 9:16 電影感雙語 Podcast 精華短片")
    parser.add_argument("--date", required=True, help="單集日期 YYYY-MM-DD")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start-seg", type=int, default=None)
    parser.add_argument("--end-seg", type=int, default=None)
    parser.add_argument("--hook", type=str, default="")
    parser.add_argument("--scenes-dir", type=str, default="")
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--save-previews", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    out_path = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT / "output_clips" / f"{args.date}_short.mp4"
    )
    scenes_p = Path(args.scenes_dir) if args.scenes_dir else None
    info = build_daily_short_video(
        episode_date=args.date,
        config=cfg,
        output_mp4_path=out_path,
        start_seg=args.start_seg,
        end_seg=args.end_seg,
        hook_title=args.hook,
        scenes_dir=scenes_p,
        save_previews=args.save_previews,
    )
    logger.info(f"YouTube 建議標題: {info['youtube_title']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
