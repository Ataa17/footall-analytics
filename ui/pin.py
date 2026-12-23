"""Images for the 'pin the pitch' step: the clicked frame with its markers,
and a clickable pitch diagram with the 32 landmarks (scoreboard palette)."""

from __future__ import annotations

import functools

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.pitch import landmarks, pitch_lines

BOARD = (11, 42, 30)
BONE = (239, 237, 228)
BULB = (242, 194, 48)
PLATE = (7, 10, 8)

DIAGRAM_W = 430      # natural size; fits the 5/12 column of the wide layout
_PAD = 18
_TOP = 34            # room for the "far touchline" label above the pitch


@functools.lru_cache(maxsize=8)
def read_frame(video: str, frame: int) -> np.ndarray:
    """RGB frame (full resolution)."""
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read frame {frame} of {video}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # older Pillow
        return ImageFont.load_default()


def landmark_names(length: float, width: float) -> list[str]:
    return [n for n, _, _ in landmarks(length, width)]


def frame_with_marks(rgb: np.ndarray, points: list[dict], pending, names: list[str],
                     out_w: int = 1280) -> Image.Image:
    """The frame scaled to out_w, with numbered placed points and the pending click."""
    h, w = rgb.shape[:2]
    k = out_w / w
    im = Image.fromarray(rgb).resize((out_w, int(h * k)), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    f = _font(20)
    for p in points:
        x, y = p["x"] * k, p["y"] * k
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=PLATE, width=5)
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=BULB, width=3)
        label = str(names.index(p["landmark"]) + 1)
        tw = d.textlength(label, font=f)
        d.rectangle([x + 10, y - 26, x + 18 + tw, y - 4], fill=PLATE)
        d.text((x + 14, y - 26), label, fill=BULB, font=f)
    if pending is not None:
        x, y = pending[0] * k, pending[1] * k
        for r, c, wd in ((15, PLATE, 6), (15, BONE, 3)):
            d.line([x - r, y, x - 5, y], fill=c, width=wd); d.line([x + 5, y, x + r, y], fill=c, width=wd)
            d.line([x, y - r, x, y - 5], fill=c, width=wd); d.line([x, y + 5, x, y + r], fill=c, width=wd)
    return im


def diagram_geometry(length: float, width: float):
    ppm = (DIAGRAM_W - 2 * _PAD) / length
    h = int(width * ppm + _PAD + _TOP)
    to_px = lambda x, y: (_PAD + x * ppm, _TOP + y * ppm)  # noqa: E731
    return ppm, h, to_px


def diagram(length: float, width: float, done: set[str], armed: bool) -> Image.Image:
    """Pitch diagram; far touchline at the top, image-left goal on the left.
    Landmarks: bone rings to pick, filled bulb when placed; brighter when a
    frame click is waiting for its match."""
    _, h, to_px = diagram_geometry(length, width)
    im = Image.new("RGB", (DIAGRAM_W, h), BOARD)
    d = ImageDraw.Draw(im)
    for line in pitch_lines(length, width):
        d.line([to_px(x, y) for x, y in line], fill=(BONE[0], BONE[1], BONE[2]), width=2)
    f = _font(13)
    for i, (name, x, y) in enumerate(landmarks(length, width)):
        cx, cy = to_px(x, y)
        if name in done:
            d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=BULB, outline=PLATE, width=2)
            label = str(i + 1)
            tx = cx + 9 if cx < DIAGRAM_W - 30 else cx - 9 - d.textlength(label, font=f)
            d.text((tx, cy - 19), label, fill=BULB, font=f)
        else:
            r = 8 if armed else 6
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=PLATE, outline=BONE if armed else (143, 166, 154), width=2)
    d.text((_PAD, 4), "FAR TOUCHLINE (top of the frame)", fill=(143, 166, 154), font=f)
    return im


def nearest_landmark(length: float, width: float, x: float, y: float, max_px: float = 16.0):
    _, _, to_px = diagram_geometry(length, width)
    best, best_d = None, max_px
    for name, lx, ly in landmarks(length, width):
        px, py = to_px(lx, ly)
        dd = float(np.hypot(px - x, py - y))
        if dd <= best_d:
            best, best_d = name, dd
    return best


def pretty(name: str) -> str:
    return (name.replace("pbox", "penalty box").replace("gbox", "6-yard box")
            .replace("_", " ").capitalize())
