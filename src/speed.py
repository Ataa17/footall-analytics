"""Player speed from pitch positions (needs a valid minimap homography).

Speed is distance over a centred time window (`window_seconds`), not frame
to frame: the clip has duplicated frames (25 fps converted to 30), and
homography jitter would dominate single-frame differences. Values above
`max_kmh` are treated as calibration noise and hidden, never shown.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_speeds(positions: pd.DataFrame | None, fps: float,
                   cfg: dict[str, Any]) -> pd.DataFrame | None:
    if positions is None or positions.empty:
        return None
    scfg = cfg["speed"]
    half = scfg["window_seconds"] * fps / 2
    min_span = scfg["window_seconds"] * fps * scfg["min_window_share"]
    smooth = max(1, int(round(scfg["smooth_seconds"] * fps)) | 1)
    out = []
    for tid, g in positions[positions.on_pitch].groupby("track_id"):
        g = g.sort_values("frame")
        f = g.frame.to_numpy()
        x = g.x_m.rolling(smooth, center=True, min_periods=1).mean().to_numpy()
        y = g.y_m.rolling(smooth, center=True, min_periods=1).mean().to_numpy()
        lo = np.searchsorted(f, f - half, side="left")
        hi = np.searchsorted(f, f + half, side="right") - 1
        span = f[hi] - f[lo]
        dist = np.hypot(x[hi] - x[lo], y[hi] - y[lo])
        with np.errstate(divide="ignore", invalid="ignore"):
            kmh = np.where(span >= min_span, dist / (span / fps) * 3.6, np.nan)
        kmh[kmh > scfg["max_kmh"]] = np.nan
        out.append(pd.DataFrame({"frame": f, "track_id": tid, "speed_kmh": kmh}))
    return pd.concat(out, ignore_index=True) if out else None
