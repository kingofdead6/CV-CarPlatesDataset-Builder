"""Render a plate, composite it onto a synthetic scene, and return the exact
bounding box + text. Because we place the plate ourselves, the label is free
and perfect -- this is what lets the whole pipeline run with no GPU/OCR.

Drop real car photos into a folder and pass background_dir to make scenes
realistic; the geometry tracking is identical.
"""
from __future__ import annotations
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import numpy as np
import random, os, glob

from .algeria import random_plate

_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}


def _load_font(size: int):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = []
    try:
        import matplotlib.font_manager as fm
        candidates.append(fm.findfont("DejaVu Sans Mono", fallback_to_default=True))
        candidates.append(fm.findfont("DejaVu Sans:bold", fallback_to_default=True))
    except Exception:
        pass
    candidates += [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSansMono-Bold.ttf", "DejaVuSans-Bold.ttf",
    ]
    font = None
    for c in candidates:
        try:
            font = ImageFont.truetype(c, size); break
        except Exception:
            continue
    font = font or ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def render_plate(text: str, rear: bool = False) -> Image.Image:
    """Tight RGBA plate. White (front) or yellow (rear), black digits + border."""
    bg = (240, 215, 60) if rear else (245, 245, 245)
    fg = (15, 15, 15)
    pad_x, pad_y = 18, 10
    font = _load_font(48)
    probe = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
    l, t, r, b = probe.textbbox((0, 0), text, font=font)
    tw, th = r - l, b - t
    W, H = tw + 2 * pad_x, th + 2 * pad_y
    img = Image.new("RGBA", (W, H), bg + (255,))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([1, 1, W - 2, H - 2], radius=8, outline=fg + (255,), width=3)
    d.text((pad_x - l, pad_y - t), text, font=font, fill=fg + (255,))
    return img


def _synthetic_background(W: int, H: int, rng: random.Random) -> Image.Image:
    arr = np.zeros((H, W, 3), dtype=np.float32)
    c1 = np.array([rng.randint(40, 200) for _ in range(3)], dtype=np.float32)
    c2 = np.array([rng.randint(40, 200) for _ in range(3)], dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, H)[:, None, None]   # (H,1,1)
    arr = np.repeat((1 - ramp) * c1 + ramp * c2, W, axis=1)   # -> (H,W,3)
    for _ in range(rng.randint(1, 3)):           # vehicle-body-ish blocks
        bw, bh = rng.randint(W // 4, W // 2), rng.randint(H // 4, H // 2)
        bx, by = rng.randint(0, W - bw), rng.randint(0, H - bh)
        arr[by:by + bh, bx:bx + bw, :] = rng.randint(20, 120)
    arr += np.random.normal(0, 8, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _pick_background(W, H, rng, background_dir):
    if background_dir:
        files = glob.glob(os.path.join(background_dir, "*"))
        files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if files:
            return Image.open(rng.choice(files)).convert("RGB").resize((W, H))
    return _synthetic_background(W, H, rng)


def synth_sample(rng: random.Random, img_w=640, img_h=480, background_dir=None):
    """Return (PIL RGB image, {'text': str, 'bbox': [x,y,w,h]})."""
    text = random_plate(rng)
    plate = render_plate(text, rear=rng.random() < 0.5)

    target_w = int(img_w * rng.uniform(0.18, 0.42))
    scale = target_w / plate.width
    plate = plate.resize((max(1, int(plate.width * scale)),
                          max(1, int(plate.height * scale))), Image.LANCZOS)

    angle = rng.uniform(-12, 12)
    plate = plate.rotate(angle, expand=True, resample=Image.BICUBIC)

    bg = _pick_background(img_w, img_h, rng, background_dir)
    px = rng.randint(0, max(1, img_w - plate.width))
    py = rng.randint(0, max(1, img_h - plate.height))
    bg.paste(plate, (px, py), plate)             # alpha-masked paste

    # tight axis-aligned bbox from the (rotated) plate's alpha channel
    l, t, r, b = plate.split()[-1].getbbox()
    bbox = [px + l, py + t, r - l, b - t]

    img = bg.convert("RGB")
    # photometric augmentation -- does NOT alter geometry, so the label stays exact
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.2)))
    return img, {"text": text, "bbox": bbox}
