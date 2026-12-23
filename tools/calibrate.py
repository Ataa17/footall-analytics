"""Click 4+ pitch points on one frame so the minimap can be drawn.

The same window as tools/annotate_landmarks.py: click a point in the frame,
then the matching dot on the pitch diagram. Pick points you are sure of and
that are spread out (both ends of a box, the halfway line and the circle).
Keys: u undo, c cancel the pending click, q save and quit.

    python tools/calibrate.py data/match.mp4              # picks a frame with many lines
    python tools/calibrate.py data/match.mp4 --frame 326

Saves outputs/<name>/calib.json; the next `analyze.py` run uses it.
These clicks are the calibration INPUT: do not reuse them as test labels.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import paths_for  # noqa: E402
from src.calib import load_anchor, save_anchor  # noqa: E402
from src.camera import line_mask  # noqa: E402
from src.video import probe  # noqa: E402
from tools.annotate_landmarks import Annotator  # noqa: E402


def best_frame(video: str, cfg: dict) -> int:
    """The sampled frame (one per second) showing the most pitch-line pixels."""
    info = probe(video)
    s = cfg["calibration"]["work_scale"]
    cap = cv2.VideoCapture(video)
    best, best_n = 0, -1
    step = max(1, int(round(info.fps)))
    for fi in range(0, info.n_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        if not ok:
            break
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        n = int(line_mask(small, cfg["calibration"]["lines"], s)[0].sum())
        if n > best_n:
            best, best_n = fi, n
    cap.release()
    return best


class CalibAnnotator(Annotator):
    def __init__(self, video, cfg, out_path, frame):
        self.frame = frame
        super().__init__(video, cfg, out_path, 1)

    def _read(self):
        self.frames_idx = [self.frame]
        a = load_anchor(self.out_path)
        if a is not None and a["frame"] == self.frame:
            return {str(self.frame): a["points"]}
        return {}

    def _load(self, video):
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame)
        ok, img = cap.read()
        cap.release()
        self.frames_idx = [self.frame]
        return {self.frame: img}

    def save(self):
        pts = self.data.get(str(self.frame), [])
        if len(pts) < 4:
            print(f"only {len(pts)} points - need 4 or more; nothing saved")
            return
        save_anchor(self.out_path, self.frame, pts)
        print(f"saved {len(pts)} points on frame {self.frame} -> {self.out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--frame", type=int, default=None)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    frame = args.frame if args.frame is not None else best_frame(args.video, cfg)
    print(f"calibrating on frame {frame}")
    out = paths_for(args.video, cfg)["anchor"]
    CalibAnnotator(args.video, cfg, out, frame).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
