import hashlib
import io
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import quote
from PIL import Image, ImageDraw, ImageFont
import requests

logger = logging.getLogger(__name__)

# 統一品牌視覺配色（確保所有單集在 Spotify 頁面排開來有一致的系列感）
UNIFIED_ACCENT_COLOR: Tuple[int, int, int] = (186, 230, 253)  # 清新天空冰藍（與吉卜力繪本風高度契合）
DEFAULT_UNIFIED_ART_STYLE = (
    "2D hand-drawn Studio Ghibli anime children's picture book illustration, soft watercolor "
    "and gouache brushwork, clean gentle ink outlines, large expressive hero subject centered "
    "prominently in upper half of frame, warm pastel colors, simple softly painted background, "
    "no photorealism, no 3D render, no text, no letters, no watermark"
)

# 離線備援用的和諧清新漸層配色（與主視覺同一色系，萬一 AI 繪圖服務暫時無回應時使用）
COLOR_PALETTES: List[Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]] = [
    ((14, 116, 144), (56, 189, 248), UNIFIED_ACCENT_COLOR),   # 晴空湖藍
    ((15, 118, 110), (52, 211, 153), UNIFIED_ACCENT_COLOR),   # 森林青綠
    ((29, 78, 216), (96, 165, 250), UNIFIED_ACCENT_COLOR),    # 仲夏蔚藍
    ((3, 105, 161), (45, 212, 191), UNIFIED_ACCENT_COLOR),    # 海岸青藍
]

CJK_FONT_CANDIDATES = [
    # Windows 繁體中文字型 (優先粗體微軟正黑體)
    r"C:\Windows\Fonts\msjhbd.ttc",
    r"C:\Windows\Fonts\msjh.ttc",
    r"C:\Windows\Fonts\kaiu.ttf",
    # Linux / GitHub Actions Ubuntu (fonts-noto-cjk)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
]


def load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """載入支援繁體中文的粗體字型（自動相容 Windows 與 GitHub Actions Linux）。"""
    for font_path in CJK_FONT_CANDIDATES:
        p = Path(font_path)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def fetch_pollinations_illustration(
    prompt: str,
    seed: int,
    art_style: str = DEFAULT_UNIFIED_ART_STYLE,
    timeout: int = 45,
    max_retries: int = 3,
    retry_delay: int = 20,
) -> Image.Image | None:
    """
    呼叫免費的 Pollinations.ai 繪圖端點，以統一的吉卜力繪本水彩風格產生插畫（不需 API Key）。
    支援 402 / 429 / 5xx 頻率限制自動退避重試；若最終仍無效則回傳 None 以觸發本地備援。
    """
    clean_prompt = f"{prompt.strip()}, {art_style.strip()}"
    encoded = quote(clean_prompt)
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width=1024&height=1024&nologo=true&seed={seed}"
    )
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if resp.status_code == 200 and "image" in ctype and len(resp.content) > 10000:
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                return img
            logger.warning(
                f"Pollinations AI 繪圖未回傳有效圖片 (第 {attempt}/{max_retries} 次, "
                f"HTTP {resp.status_code}, {ctype}, {len(resp.content)} bytes)"
            )
            if resp.status_code in (402, 429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(retry_delay * attempt)
                continue
            break
        except Exception as e:
            logger.warning(f"Pollinations AI 繪圖連線失敗 (第 {attempt}/{max_retries} 次): {e}")
            if attempt < max_retries:
                time.sleep(retry_delay)
    return None


def make_gradient_fallback_bg(
    size: int,
    palette: Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]],
) -> Image.Image:
    """當免費 AI 繪圖服務暫時不可用時，產生繽紛活潑的漸層幾何背景（100% 不會失敗）。"""
    c1, c2, accent = palette
    img = Image.new("RGB", (size, size), c1)
    draw = ImageDraw.Draw(img)

    # 垂直雙色平滑漸層
    for y in range(size):
        ratio = y / max(1, size - 1)
        r = int(c1[0] * (1 - ratio) + c2[0] * ratio)
        g = int(c1[1] * (1 - ratio) + c2[1] * ratio)
        b = int(c1[2] * (1 - ratio) + c2[2] * ratio)
        draw.line([(0, y), (size, y)], fill=(r, g, b))

    # 疊加半透明圓形光暈與童趣星星點綴
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.ellipse([(-120, -120), (620, 620)], fill=(255, 255, 255, 32))
    odraw.ellipse([(820, 120), (1540, 840)], fill=(accent[0], accent[1], accent[2], 42))
    odraw.ellipse([(220, 420), (1180, 1380)], fill=(255, 255, 255, 22))
    # 中央趣味麥克風徽章
    cx, cy = size // 2, 470
    odraw.ellipse([(cx - 190, cy - 190), (cx + 190, cy + 190)], fill=(255, 255, 255, 48))
    odraw.rounded_rectangle([(cx - 58, cy - 105), (cx + 58, cy + 35)], radius=55, fill=(255, 255, 255, 235))
    odraw.arc([(cx - 95, cy - 45), (cx + 95, cy + 95)], start=0, end=180, fill=(255, 255, 255, 235), width=16)
    odraw.line([(cx, cy + 95), (cx, cy + 145)], fill=(255, 255, 255, 235), width=16)
    odraw.line([(cx - 60, cy + 145), (cx + 60, cy + 145)], fill=(255, 255, 255, 235), width=16)

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def wrap_cjk_title(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 3,
) -> List[str]:
    """依據實際像素寬度對繁體中文標題進行自然換行，確保絕不超出封面左右邊界。"""
    clean = text.strip()
    # 移除常見冗長前綴，讓封面大字更醒目
    for prefix in ("今日雙語知識秀：", "今日雙語精華：", "【雙主持示範集】", "【示範集】"):
        if clean.startswith(prefix) and len(clean) > len(prefix) + 4:
            clean = clean[len(prefix) :].strip()

    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    # 將連續英文單字/數字視為單一不可拆分的詞塊，且把結尾標點緊黏在前一個字後面（避免單獨換行出現孤立「！」）
    raw_tokens = re.findall(r"[A-Za-z0-9]+|.", clean)
    trailing_punct = set("！!？?。，、：；」』）)》】")
    tokens: List[str] = []
    for tok in raw_tokens:
        if tokens and len(tok) == 1 and tok in trailing_punct:
            tokens[-1] += tok
        else:
            tokens.append(tok)
    lines: List[str] = []
    current = ""

    for tok in tokens:
        candidate = current + tok
        bbox = dummy.textbbox((0, 0), candidate, font=font)
        w = bbox[2] - bbox[0]
        if w <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = tok
            if len(lines) >= max_lines:
                break

    if current and len(lines) < max_lines:
        lines.append(current)
    elif len(lines) == max_lines and current:
        # 若超過最大行數，在最後一行補上刪節號
        last = lines[-1]
        if len(last) > 2:
            lines[-1] = last[:-1] + "…"

    return lines or [clean[:14]]


def generate_episode_cover(
    output_jpg_path: Path,
    episode_title: str,
    date_str: str,
    cover_prompt: str = "",
    config: Dict[str, Any] | None = None,
) -> Path | None:
    """
    為每一集產出專屬的 1400x1400 JPEG 封面圖（完全符合 Spotify / Apple Podcasts 官方規格）：
    1. 優先以當集 cover_prompt 呼叫免費 Pollinations.ai 生成童趣主題插畫
    2. 適度裁切底緣並疊加質感半透明深色漸層底欄、日期徽章與清晰繁體中文單集標題
    3. 若 AI 繪圖服務暫時無回應，自動使用本地繽紛幾何漸層藝術背景作為無縫備援
    """
    cfg = config or {}
    cover_cfg = cfg.get("podcast", {}).get("episode_cover", {})
    if not cover_cfg.get("enabled", True):
        return None

    size = 1400
    seed = int(hashlib.md5(f"{date_str}-{episode_title}".encode("utf-8")).hexdigest()[:8], 16)
    palette = COLOR_PALETTES[seed % len(COLOR_PALETTES)]
    accent_color = UNIFIED_ACCENT_COLOR
    art_style = str(cover_cfg.get("art_style") or DEFAULT_UNIFIED_ART_STYLE)

    ai_img = None
    if cover_cfg.get("use_ai_art", True):
        prompt_to_use = (
            cover_prompt.strip()
            or f"Whimsical scenic discovery illustration inspired by {episode_title}"
        )
        logger.info(f"正在為單集 ({date_str}) 生成統一風格 AI 繪本封面...")
        ai_img = fetch_pollinations_illustration(
            prompt=prompt_to_use,
            seed=seed % 999999,
            art_style=art_style,
        )

    if ai_img is not None:
        # 裁切原圖底部 7% 並以正方形等比放大至 1400x1400（確保無角落浮水印且主體居中偏上）
        w, h = ai_img.size
        crop_side = int(min(w, h) * 0.93)
        left = (w - crop_side) // 2
        top = 0
        cropped = ai_img.crop((left, top, left + crop_side, top + crop_side))
        base = cropped.resize((size, size), Image.Resampling.LANCZOS).convert("RGBA")
    else:
        base = make_gradient_fallback_bg(size=size, palette=palette).convert("RGBA")

    # 疊加底部與頂部微暗漸層遮罩，讓文字與徽章在任何亮暗插畫上都清晰易讀
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # 頂部淡漸層 (y: 0..240)
    for y in range(240):
        alpha = int(120 * (1 - y / 240))
        odraw.line([(0, y), (size, y)], fill=(12, 18, 34, alpha))

    # 底部強漸層 (y: 780..1400)，讓下方標題區有唱片封面的高質感對比
    grad_start = 780
    for y in range(grad_start, size):
        progress = (y - grad_start) / (size - grad_start)
        alpha = int(235 * (progress ** 1.35))
        odraw.line([(0, y), (size, y)], fill=(11, 16, 30, alpha))

    # 頂部左上日期膠囊徽章
    font_badge = load_cjk_font(40)
    font_brand = load_cjk_font(36)
    font_title = load_cjk_font(76)
    font_sub = load_cjk_font(38)

    badge_text = f"EP · {date_str}"
    b_box = odraw.textbbox((0, 0), badge_text, font=font_badge)
    bw = (b_box[2] - b_box[0]) + 64
    bh = 76
    odraw.rounded_rectangle(
        [(64, 58), (64 + bw, 58 + bh)],
        radius=38,
        fill=(15, 23, 42, 200),
        outline=(accent_color[0], accent_color[1], accent_color[2], 230),
        width=4,
    )
    odraw.text((64 + bw // 2, 58 + bh // 2), badge_text, fill=accent_color, anchor="mm", font=font_badge)

    # 頂部右上主持人雙語標籤
    brand_text = "LEE & MIA · 雙語秀"
    br_box = odraw.textbbox((0, 0), brand_text, font=font_brand)
    brw = (br_box[2] - br_box[0]) + 56
    odraw.rounded_rectangle(
        [(size - 64 - brw, 60), (size - 64, 60 + 72)],
        radius=36,
        fill=(15, 23, 42, 185),
    )
    odraw.text(
        (size - 64 - brw // 2, 60 + 36),
        brand_text,
        fill=(248, 250, 252, 245),
        anchor="mm",
        font=font_brand,
    )

    # 底部單集標題（最多 3 行自動換行，置左對齊 + 細微陰影）
    title_lines = wrap_cjk_title(episode_title, font=font_title, max_width=size - 140, max_lines=3)
    line_height = 98
    total_title_h = len(title_lines) * line_height
    start_y = size - 135 - total_title_h

    # 標題上方裝飾亮色短橫線
    odraw.rounded_rectangle(
        [(70, start_y - 34), (190, start_y - 22)],
        radius=6,
        fill=(accent_color[0], accent_color[1], accent_color[2], 245),
    )

    for idx, line in enumerate(title_lines):
        ly = start_y + idx * line_height
        # 文字陰影
        odraw.text((74, ly + 4), line, fill=(0, 0, 0, 180), font=font_title)
        odraw.text((70, ly), line, fill=(255, 255, 255, 255), font=font_title)

    # 最底行頻道名稱副標
    show_title = cfg.get("podcast", {}).get("title", "李子與小蜜的每日雙語知識秀")
    odraw.text((70, size - 88), show_title, fill=(203, 213, 225, 235), font=font_sub)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    target_size = int(cover_cfg.get("size", 1600))
    if composed.size != (target_size, target_size):
        composed = composed.resize((target_size, target_size), Image.Resampling.LANCZOS)
    output_jpg_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(output_jpg_path, format="JPEG", quality=90, optimize=True)
    logger.info(
        f"🎨 單集專屬封面已產生: {output_jpg_path} "
        f"({output_jpg_path.stat().st_size / 1024:.1f} KB, {target_size}x{target_size} JPG)"
    )
    return output_jpg_path
