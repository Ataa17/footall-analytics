"""Shared video helpers."""

from __future__ import annotations

from dataclasses import dataclass

import cv2


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    n_frames: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


def probe(video_path: str) -> VideoInfo:
    """Read width, height, fps and frame count from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if fps <= 0:
        raise ValueError(f"Could not read a valid fps from {video_path}")
    return VideoInfo(width=width, height=height, fps=fps, n_frames=n_frames)
