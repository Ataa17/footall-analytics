"""Minimap overlay: a pitch drawn once, plus a dot per player each frame.

Dots appear only in frames with a valid homography and only for players
whose feet are on the pitch; otherwise the minimap says calibration is lost
instead of drawing guesses (the plan's honesty rule).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pandas as pd

from .pitch import homography_of, pitch_lines, project, spots


class Minimap:
    def __init__(self, cfg: dict[str, Any], homs: pd.DataFrame,
                 frame_w: int, frame_h: int):
        p, m = cfg["pitch"], cfg["render"]["minimap"]
        self.L, self.W = p["length"], p["width"]
        self.m = m
        self.scale = m["width_px"] / self.L
        self.pad = m["margin_px"]
        w = int(round(self.L * self.scale)) + 2 * self.pad
        h = int(round(self.W * self.scale)) + 2 * self.pad
        anchor = m.get("anchor", "centre")
        if anchor == "left":
            self.x0 = m["side_px"]
        elif anchor == "right":
            self.x0 = frame_w - w - m["side_px"]
        else:
            self.x0 = (frame_w - w) // 2
        self.y0 = frame_h - h - m["bottom_px"]
        self.size = (w, h)
        self.flip_x, self.flip_y = self._orientation(homs, frame_w, frame_h)
        self.static = self._draw_static()

    def _orientation(self, homs, fw, fh):
        """Far touchline at the top, image-left on the left (whole clip)."""
        v = homs[homs.valid]
        if v.empty:
            return False, False
        probe_pts = np.array([[fw / 2, fh * 0.5], [fw / 2, fh * 0.95],
                              [fw * 0.2, fh * 0.8], [fw * 0.8, fh * 0.8]])
        dy, dx = [], []
        for r in v.iloc[::max(1, len(v) // 50)].itertuples(index=False):
            q = project(homography_of(r), probe_pts)
            dy.append(q[0, 1] - q[1, 1])   # far minus near
            dx.append(q[2, 0] - q[3, 0])   # left minus right
        return bool(np.median(dx) > 0), bool(np.median(dy) > 0)

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2).copy()
        if self.flip_x:
            xy[:, 0] = self.L - xy[:, 0]
        if self.flip_y:
            xy[:, 1] = self.W - xy[:, 1]
        return np.round(xy * self.scale + self.pad).astype(np.int32)

    def _draw_static(self) -> np.ndarray:
        w, h = self.size
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = self.m["background_bgr"]
        col = tuple(int(c) for c in self.m["line_bgr"])
        for line in pitch_lines(self.L, self.W):
            cv2.polylines(img, [self.to_px(line)], False, col, 1, cv2.LINE_AA)
        for s in spots(self.L, self.W):
            cv2.circle(img, tuple(self.to_px(s)[0]), self.m["spot_radius_px"],
                       col, -1, cv2.LINE_AA)
        return img

    def draw(self, frame: np.ndarray, valid: bool, pos: pd.DataFrame | None,
             colors: dict[int, tuple], skip_ids: set[int]) -> None:
        w, h = self.size
        roi = frame[self.y0:self.y0 + h, self.x0:self.x0 + w]
        op = self.m["opacity"]
        cv2.addWeighted(self.static, op, roi, 1 - op, 0, dst=roi)
        if not valid:
            cv2.putText(roi, "calibration lost", (self.pad + 6, h // 2 + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, self.m["text_scale"],
                        (255, 255, 255), 1, cv2.LINE_AA)
            return
        if pos is None or pos.empty:
            return
        r = self.m["dot_radius_px"]
        on = pos[pos.on_pitch]
        for (px, py), tid in zip(self.to_px(on[["x_m", "y_m"]].to_numpy()),
                                 on.track_id.to_numpy()):
            tid = int(tid)
            if tid in skip_ids:
                continue
            c = colors.get(tid, (200, 200, 200))
            cv2.circle(roi, (int(px), int(py)), r, c, -1, cv2.LINE_AA)
            cv2.circle(roi, (int(px), int(py)), r, (255, 255, 255), 1, cv2.LINE_AA)
