"""Click ground-truth pitch landmarks in the milestone test frames.

The window shows a test frame (left) and a pitch diagram (right).
  1. Click a pitch point in the frame (a box corner, the centre spot...).
  2. Click the matching landmark dot on the diagram.
Repeat for every landmark you can see clearly - aim for 4 or more per frame.
Only click points you are sure of; skip anything hidden or blurred.

Diagram convention: the LEFT goal is the one on the left of the image, and
the TOP touchline is the far one (top of the image).

Keys:  n / space = next frame   p = previous frame   u = undo last pair
       c = cancel the pending click   s = save   q = save and quit

The magnifier (bottom right) shows the area under the cursor at 4x.

Usage:
    python tools/annotate_landmarks.py data/match.mp4
Saves data/<name>_landmarks_gt.json (data/ is git-ignored).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pitch import landmarks, pitch_lines  # noqa: E402
from src.video import probe  # noqa: E402

FRAME_SCALE = 0.6
PANEL_W = 520
ZOOM_SRC, ZOOM_K = 40, 4          # 40x40 source pixels shown at 4x
WIN = "annotate landmarks"


def test_frames(n_frames: int, n: int) -> list[int]:
    """Same evenly spaced frames as tools/sample_frames.py."""
    if n <= 1:
        return [n_frames // 2]
    return [int(round(i * (n_frames - 1) / (n - 1))) for i in range(n)]


class Annotator:
    def __init__(self, video: str, cfg: dict, out_path: str, n: int):
        p = cfg["pitch"]
        self.L, self.W = p["length"], p["width"]
        self.lm = landmarks(self.L, self.W)
        self.out_path = out_path
        info = probe(video)
        self.frames_idx = test_frames(info.n_frames, n)
        self.images = self._load(video)
        self.fw = int(info.width * FRAME_SCALE)
        self.fh = int(info.height * FRAME_SCALE)
        self.ppm = (PANEL_W - 40) / self.L       # diagram pixels per metre
        self.dia_h = int(self.W * self.ppm) + 40
        self.data = self._read()
        self.cur = 0
        self.pending = None                      # (x, y) in original pixels
        self.mouse = (0, 0)

    def _load(self, video):
        want, imgs = set(self.frames_idx), {}
        cap = cv2.VideoCapture(video)
        fi, last = 0, max(want)
        while fi <= last:
            if fi in want:
                ok, f = cap.read()
                if not ok:
                    break
                imgs[fi] = f
            elif not cap.grab():
                break
            fi += 1
        cap.release()
        return imgs

    def _read(self):
        if os.path.exists(self.out_path):
            with open(self.out_path, "r", encoding="utf-8") as f:
                return json.load(f)["frames"]
        return {}

    def save(self):
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        with open(self.out_path, "w", encoding="utf-8") as f:
            json.dump({"pitch": [self.L, self.W], "frames": self.data}, f, indent=1)
        n = sum(len(v) for v in self.data.values())
        print(f"saved {n} points in {len(self.data)} frames -> {self.out_path}")

    # --- geometry ---------------------------------------------------------
    def dia_px(self, x, y):
        return int(self.fw + 20 + x * self.ppm), int(20 + y * self.ppm)

    def pairs(self):
        return self.data.setdefault(str(self.frames_idx[self.cur]), [])

    # --- drawing ----------------------------------------------------------
    def render(self):
        H = max(self.fh, self.dia_h + 20 + ZOOM_SRC * ZOOM_K)
        canvas = np.full((H, self.fw + PANEL_W, 3), 30, np.uint8)
        fi = self.frames_idx[self.cur]
        canvas[:self.fh, :self.fw] = cv2.resize(self.images[fi], (self.fw, self.fh))

        done = {p["landmark"] for p in self.pairs()}
        for p in self.pairs():
            x, y = int(p["x"] * FRAME_SCALE), int(p["y"] * FRAME_SCALE)
            cv2.drawMarker(canvas, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
            k = [n for n, *_ in self.lm].index(p["landmark"])
            cv2.putText(canvas, str(k), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)
        if self.pending:
            x, y = (int(v * FRAME_SCALE) for v in self.pending)
            cv2.drawMarker(canvas, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)

        # Pitch diagram with landmark dots.
        for line in pitch_lines(self.L, self.W):
            pts = np.array([self.dia_px(x, y) for x, y in line], np.int32)
            cv2.polylines(canvas, [pts], False, (200, 200, 200), 1, cv2.LINE_AA)
        for k, (name, x, y) in enumerate(self.lm):
            c = (0, 255, 0) if name in done else (0, 200, 255)
            cv2.circle(canvas, self.dia_px(x, y), 5, c, -1, cv2.LINE_AA)
            cv2.putText(canvas, str(k), (self.dia_px(x, y)[0] + 5, self.dia_px(x, y)[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1, cv2.LINE_AA)
        cv2.putText(canvas, "far touchline (top of image)", (self.fw + 20, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)

        # Magnifier under the cursor.
        mx, my = self.mouse
        if mx < self.fw and my < self.fh:
            ox, oy = int(mx / FRAME_SCALE), int(my / FRAME_SCALE)
            img = self.images[fi]
            h2 = ZOOM_SRC // 2
            x0, y0 = max(0, ox - h2), max(0, oy - h2)
            patch = img[y0:y0 + ZOOM_SRC, x0:x0 + ZOOM_SRC]
            if patch.size:
                z = cv2.resize(patch, (patch.shape[1] * ZOOM_K, patch.shape[0] * ZOOM_K),
                               interpolation=cv2.INTER_NEAREST)
                zx, zy = self.fw + 20, self.dia_h + 10
                canvas[zy:zy + z.shape[0], zx:zx + z.shape[1]] = z
                cx, cy = zx + (ox - x0) * ZOOM_K, zy + (oy - y0) * ZOOM_K
                cv2.drawMarker(canvas, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 20, 1)

        status = (f"frame {self.cur + 1}/{len(self.frames_idx)} (#{fi})  points: "
                  f"{len(self.pairs())}  |  click frame, then landmark  |  "
                  "n next  p prev  u undo  c cancel  s save  q quit")
        cv2.putText(canvas, status, (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        if self.pending:
            cv2.putText(canvas, "now click the matching landmark on the diagram",
                        (self.fw + 20, self.dia_h + 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WIN, canvas)

    # --- input ------------------------------------------------------------
    def on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)
        if event != cv2.EVENT_LBUTTONDOWN:
            if event == cv2.EVENT_MOUSEMOVE:
                self.render()
            return
        if x < self.fw and y < self.fh:
            self.pending = (x / FRAME_SCALE, y / FRAME_SCALE)
        elif self.pending and x >= self.fw:
            d = [np.hypot(x - self.dia_px(lx, ly)[0], y - self.dia_px(lx, ly)[1])
                 for _, lx, ly in self.lm]
            k = int(np.argmin(d))
            if d[k] <= 12:
                name = self.lm[k][0]
                pairs = [p for p in self.pairs() if p["landmark"] != name]
                pairs.append({"landmark": name, "x": round(self.pending[0], 1),
                              "y": round(self.pending[1], 1)})
                self.data[str(self.frames_idx[self.cur])] = pairs
                self.pending = None
        self.render()

    def run(self):
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.render()
        while True:
            k = cv2.waitKey(50) & 0xFF
            if k in (ord("n"), ord(" ")):
                self.cur = min(self.cur + 1, len(self.frames_idx) - 1)
                self.pending = None
                self.save()
            elif k == ord("p"):
                self.cur = max(self.cur - 1, 0)
                self.pending = None
            elif k == ord("u") and self.pairs():
                self.pairs().pop()
            elif k == ord("c"):
                self.pending = None
            elif k == ord("s"):
                self.save()
            elif k == ord("q") or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                self.save()
                break
            else:
                continue
            self.render()
        cv2.destroyAllWindows()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    name = os.path.splitext(os.path.basename(args.video))[0]
    out = os.path.join(cfg["paths"]["data_dir"], f"{name}_landmarks_gt.json")
    Annotator(args.video, cfg, out, args.n).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
