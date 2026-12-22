"""Text overlays: player labels (name/ID + speed) and the stats bar.

Text is rendered with a real font through Pillow into small RGBA sprites,
cached by content, then alpha-blended onto frames - fast enough per frame
because only a few hundred distinct labels ever occur.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = {
    "bold": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "regular": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
}


@lru_cache(maxsize=16)
def font(weight: str, size: int) -> ImageFont.ImageFont:
    for p in _FONT_CANDIDATES[weight]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


@lru_cache(maxsize=4096)
def text_sprite(text: str, weight: str, size: int, rgb: tuple,
                outline: int = 2) -> np.ndarray:
    """RGBA sprite (BGRA order) of outlined text."""
    f = font(weight, size)
    l, t, r, b = f.getbbox(text)
    w, h = r - l + 2 * outline + 2, b - t + 2 * outline + 2
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((outline + 1 - l, outline + 1 - t), text, font=f, fill=rgb + (255,),
           stroke_width=outline, stroke_fill=(15, 15, 15, 235))
    arr = np.array(img)
    return arr[:, :, [2, 1, 0, 3]]


def blit(frame: np.ndarray, sprite: np.ndarray, x: int, y: int) -> None:
    """Alpha-blend a BGRA sprite with its top-left at (x, y), clipped."""
    h, w = sprite.shape[:2]
    H, W = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[:, :, 3:4].astype(np.float32) / 255.0
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + s[:, :, :3] * a).astype(np.uint8)


def draw_player_label(frame: np.ndarray, cx: float, top_y: float, name: str,
                      speed_kmh: float | None, lcfg: dict[str, Any],
                      approx: bool = False) -> None:
    """Name (or #ID) centred under the ellipse, speed under the name.
    Approximate speeds (no pitch calibration) are prefixed with "~"."""
    y = int(top_y)
    s1 = text_sprite(name, "bold", lcfg["name_size"], (255, 255, 255))
    blit(frame, s1, int(cx - s1.shape[1] / 2), y)
    if speed_kmh is not None and np.isfinite(speed_kmh):
        s2 = text_sprite(f"{'~' if approx else ''}{speed_kmh:.0f} km/h", "regular",
                         lcfg["speed_size"], (210, 235, 255))
        blit(frame, s2, int(cx - s2.shape[1] / 2), y + s1.shape[0] - 3)


def _rounded_rect(img, x0, y0, x1, y1, r, color):
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


@lru_cache(maxsize=512)
def stats_bar_sprite(key: tuple) -> np.ndarray:
    """key = ((name, bgr, poss, passes, inter, tackles), ...two teams)."""
    pad, w_team, h = 18, 300, 74
    W = 2 * w_team + 3 * pad
    canvas = np.zeros((h, W, 4), np.uint8)
    bg = np.zeros((h, W, 3), np.uint8)
    _rounded_rect(bg, 0, 0, W - 1, h - 1, 16, (28, 24, 22))
    m3 = np.zeros((h, W, 3), np.uint8)
    _rounded_rect(m3, 0, 0, W - 1, h - 1, 16, (255, 255, 255))
    canvas[:, :, :3] = bg
    canvas[:, :, 3] = (m3[:, :, 0] * 0.86).astype(np.uint8)
    for i, (name, bgr, poss, passes, inter, tackles) in enumerate(key):
        x = pad + i * (w_team + pad)
        cv2.rectangle(canvas, (x, 14), (x + 6, h - 14), tuple(bgr) + (255,), -1)
        t1 = text_sprite(name, "bold", 20, (255, 255, 255), outline=0)
        t2 = text_sprite("-" if poss is None else f"{poss:.0f}%", "bold", 30,
                         (255, 255, 255), outline=0)
        t3 = text_sprite(f"Passes {passes}   Interceptions {inter}   Tackles {tackles}",
                         "regular", 15, (190, 190, 190), outline=0)
        for spr, sx, sy in ((t1, x + 16, 10), (t3, x + 16, 44),
                            (t2, x + w_team - t2.shape[1], 12)):
            hh, ww = spr.shape[:2]
            region = canvas[sy:sy + hh, sx:sx + ww]
            a = spr[:, :, 3:4].astype(np.float32) / 255.0
            region[:, :, :3] = (region[:, :, :3] * (1 - a) + spr[:, :, :3] * a).astype(np.uint8)
            region[:, :, 3] = np.maximum(region[:, :, 3], spr[:, :, 3])
    return canvas


def draw_stats_bar(frame: np.ndarray, stats: dict, kits: list[dict], top_px: int) -> None:
    key = tuple((k["name"], tuple(int(c) for c in k["draw_bgr"]),
                 stats["possession_pct"][k["name"]], stats["passes"][k["name"]],
                 stats["interceptions"][k["name"]], stats["tackles"][k["name"]])
                for k in kits)
    spr = stats_bar_sprite(key)
    blit(frame, spr, (frame.shape[1] - spr.shape[1]) // 2, top_px)
