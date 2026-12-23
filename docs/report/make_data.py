"""Export the measured numbers plotted in report.tex to small CSV files.

    python docs/report/make_data.py

Reads the pipeline outputs of the development clip (outputs/match/...,
git-ignored) and writes docs/report/data/*.csv. Only numbers are exported,
never footage.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.speed import compute_speeds  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)
work = os.path.join(ROOT, "outputs", "match")
with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

# Per-frame calibration quality (share of visible pitch-line points on white lines).
h = pd.read_parquet(os.path.join(work, "homography.parquet"))
h[["frame", "line_match", "valid"]].assign(valid=h.valid.astype(int)).iloc[::3].to_csv(
    os.path.join(OUT, "line_match.csv"), index=False)

# Speed distribution (km/h), 1 km/h bins.
pos = pd.read_parquet(os.path.join(work, "positions.parquet"))
v = compute_speeds(pos, 30.0, cfg).speed_kmh.dropna()
cnt, edges = np.histogram(v, bins=np.arange(0, 41, 1))
pd.DataFrame({"kmh": edges[:-1], "share": cnt / cnt.sum() * 100}).to_csv(
    os.path.join(OUT, "speed_hist.csv"), index=False)

# PnLCalib candidates (keypoints vs reprojection error).
a = pd.read_parquet(os.path.join(work, "autopin.parquet"))
a.assign(rep=a.rep_px.fillna(-1).clip(upper=20))[["frame", "n_kp", "rep"]].to_csv(
    os.path.join(OUT, "autopin.csv"), index=False)

print("wrote", sorted(os.listdir(OUT)))
print(f"speed: n={len(v)} median={v.median():.1f} p90={v.quantile(.9):.1f} max={v.max():.1f}")
print(f"line match: median={h.line_match.median():.2f} valid={h.valid.mean():.3f}")
print(f"autopin: {len(a)} frames, {int(a.rep_px.notna().sum())} calibrated, "
      f"{int(((a.n_kp >= 8) & (a.rep_px <= 5)).sum())} pass the gates")
