"""Stage 2 (part): pitch homography for every frame from one clicked frame (CPU).

Why: the trained landmark model was 100-600 px off with high confidence, so
it cannot place the pitch on its own (see config.yaml -> pitch). Instead:

1. Anchor: 4+ pitch points clicked on one frame (outputs/<name>/calib.json,
   written by the app or tools/calibrate.py) give a rough homography. It
   is snapped onto that frame's white lines to absorb click error.
2. Tracking: walking out from the anchor in both directions, each frame's
   homography = previous one carried over by the camera motion
   (src/camera.py), then, when its pitch lines stop sitting on the
   detected white lines, a small guarded "snap" onto them.
3. Honesty: a frame is *verified* when enough pitch-line points are visible
   and at least `verify_min` of them lie on white lines. Frames further than
   `max_unverified_seconds` from a verified frame, or that fail the check,
   are marked invalid, and their minimap dots are hidden.

Homographies map full-resolution image pixels to pitch metres (105 x 68).
"""

from __future__ import annotations

import json
import os
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .cache import file_sig, is_fresh, mark
from .camera import unpack
from .pitch import landmarks, pitch_lines


def anchor_mode(path: str) -> str:
    """'user' (4+ clicked points), 'off' (no minimap), or 'auto' (no file:
    pin automatically with PnLCalib when it is installed)."""
    if not os.path.exists(path):
        return "auto"
    with open(path, "r", encoding="utf-8") as f:
        a = json.load(f)
    if a.get("mode") == "off":
        return "off"
    return "user" if len(a.get("points", [])) >= 4 else "auto"


def load_anchor(path: str) -> dict | None:
    """The user's clicked anchor, or None."""
    if anchor_mode(path) != "user":
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_anchor(path: str, frame: int, points: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"frame": int(frame), "points": points, "source": "user"}, f, indent=1)


def set_minimap_off(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"mode": "off"}, f)


def anchor_homography(anchor: dict, pcfg: dict[str, Any]) -> np.ndarray | None:
    """Image -> pitch homography of an anchor: given directly (automatic
    pin) or fitted to the clicked points."""
    if anchor.get("homography") is not None:
        return np.array(anchor["homography"], float).reshape(3, 3)
    lm = {n: (x, y) for n, x, y in landmarks(pcfg["length"], pcfg["width"])}
    pts = [p for p in anchor["points"] if p["landmark"] in lm]
    if len(pts) < 4:
        return None
    src = np.float64([[p["x"], p["y"]] for p in pts])
    dst = np.float64([lm[p["landmark"]] for p in pts])
    H, _ = cv2.findHomography(src, dst, 0)
    return H


def line_samples(pcfg: dict[str, Any], step_m: float) -> np.ndarray:
    out = []
    for line in pitch_lines(pcfg["length"], pcfg["width"]):
        for a, b in zip(line[:-1], line[1:]):
            m = max(2, int(np.hypot(*(b - a)) / step_m))
            out.append(np.linspace(a, b, m, endpoint=False))
    return np.concatenate(out)


def _to_image(M: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hom = np.c_[pts, np.ones(len(pts))] @ M.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return hom[:, :2] / hom[:, 2:], hom[:, 2]


def _bilinear(img: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Bilinear samples of `img` (h, w) or (h, w, c) at points p (n, 2);
    NaN and out-of-range points are clamped to the border."""
    h, w = img.shape[:2]
    x = np.clip(np.where(np.isnan(p[:, 0]), -1.0, p[:, 0]), 0, w - 1.001)
    y = np.clip(np.where(np.isnan(p[:, 1]), -1.0, p[:, 1]), 0, h - 1.001)
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    fx, fy = x - x0, y - y0
    if img.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def _robust_lm(res, jac, f_scale: float, max_nfev: int = 40, n: int = 8,
               ftol: float = 1e-4) -> np.ndarray:
    """Minimise sum(soft_l1(r_i)) from q = 0, as scipy's least_squares(loss=
    "soft_l1") does, with a damped Gauss-Newton (Levenberg-Marquardt) on
    iteratively reweighted residuals. Same objective, a fraction of the
    per-call overhead for these small 8-parameter problems."""
    fs2 = f_scale ** 2

    def cost(r):
        return float(np.sum(2.0 * (np.sqrt(1.0 + r * r / fs2) - 1.0)) * fs2)

    q = np.zeros(n)
    r = res(q)
    c = cost(r)
    lam = 1e-3
    nfev = 1
    while nfev < max_nfev:
        J = jac(q)
        w = 1.0 / np.sqrt(1.0 + r * r / fs2)       # soft_l1 IRLS weight
        A = (J * w[:, None]).T @ J
        g = J.T @ (w * r)
        if np.max(np.abs(g)) < 1e-10:
            break
        while nfev < max_nfev:
            D = A + lam * np.diag(np.maximum(np.diag(A), 1e-12))
            try:
                dq = np.linalg.solve(D, -g)
            except np.linalg.LinAlgError:
                lam *= 10
                if lam > 1e8:
                    return q
                continue
            qn = q + dq
            rn = res(qn)
            nfev += 1
            cn = cost(rn)
            if cn < c:
                done = (c - cn) < ftol * c or np.linalg.norm(dq) < 1e-6
                q, r, c = qn, rn, cn
                lam = max(lam / 3, 1e-9)
                break
            lam *= 4
            if lam > 1e8:
                return q
        else:
            break
        if done:
            break
    return q


class Snapper:
    """Works in the reduced 'work' resolution; homographies passed in and out
    are full-resolution image -> pitch."""

    def __init__(self, samples: np.ndarray, scale: float, ccfg: dict[str, Any]):
        self.samples = samples
        self.s = scale
        self.S = np.diag([scale, scale, 1.0])
        self.Si = np.linalg.inv(self.S)
        t = ccfg["tracking"]
        self.tol = t["match_tol_px"] * scale
        self.taus = [v * scale for v in t["snap_taus_px"]]
        self.min_pts = t["verify_min_points"]
        self.max_solver_pts = t["max_solver_points"]
        self.solver = t.get("solver", "lm")

    def visible(self, H: np.ndarray, grass: np.ndarray):
        """Pitch samples that land on the grass in this frame (work pixels)."""
        h, w = grass.shape
        M = self.S @ np.linalg.inv(H)                    # pitch -> work image
        p, wz = _to_image(M, self.samples)
        ok = ((wz > 0) & np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < w - 1)
              & (p[:, 1] >= 0) & (p[:, 1] < h - 1))
        idx = np.where(ok)[0]
        on = grass[p[idx, 1].astype(int), p[idx, 0].astype(int)]
        return p[idx[on]], idx[on]

    def match(self, H: np.ndarray, dt: np.ndarray, grass: np.ndarray) -> tuple[float, int]:
        """Share of visible pitch-line points within tolerance of a white line."""
        p, _ = self.visible(H, grass)
        if len(p) < self.min_pts:
            return float("nan"), len(p)
        d = dt[p[:, 1].astype(int), p[:, 0].astype(int)]
        return float((d <= self.tol).mean()), len(p)

    def snap(self, H: np.ndarray, dt: np.ndarray, grass: np.ndarray,
             max_shift_px: float) -> tuple[np.ndarray, bool]:
        """Least-squares pull of the visible pitch lines onto the white lines
        (truncated distance transform, coarse to fine). Kept only if the
        match improves and the visible lines move less than max_shift_px
        (median, full-res pixels)."""
        p0, idx = self.visible(H, grass)
        if len(idx) < self.min_pts:
            return H, False
        S = self.samples[idx]
        if len(S) > self.max_solver_pts:            # evenly thinned for the solver
            S = S[np.linspace(0, len(S) - 1, self.max_solver_pts).astype(int)]
        before = float((dt[p0[:, 1].astype(int), p0[:, 0].astype(int)] <= self.tol).mean())
        h, w = dt.shape
        f, cx, cy = float(w), w / 2.0, h / 2.0
        C = np.array([[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1.0]])
        Ci = np.linalg.inv(C)
        M = self.S @ np.linalg.inv(H)               # pitch -> work image
        for tau in self.taus:
            m = cv2.GaussianBlur(np.minimum(dt, tau).astype(np.float32), (0, 0), max(1.0, tau / 5))
            gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3) / 8.0
            mg = np.dstack([m, gx, gy])     # sampled together: one lookup per point
            # Image-side correction A(q), in normalised coordinates, of the
            # current points: u = A(q) n0, with an exact Jacobian.
            n0 = _to_image(C @ M, S)[0]
            nx, ny = n0[:, 0], n0[:, 1]
            memo: dict = {}

            def sample(q):
                """(ux, uy, den, samples of m/gx/gy), cached for the last q:
                the solver asks for the residual and the Jacobian at the same q."""
                k = q.tobytes()
                if memo.get("k") != k:
                    den = q[6] * nx + q[7] * ny + 1.0
                    ux = ((1 + q[0]) * nx + q[1] * ny + q[2]) / den
                    uy = (q[3] * nx + (1 + q[4]) * ny + q[5]) / den
                    memo.update(k=k, v=(ux, uy, den, _bilinear(mg, np.c_[ux * f + cx, uy * f + cy])))
                return memo["v"]

            def res(q):
                return sample(q)[3][:, 0].astype(np.float64)

            def jac(q):
                ux, uy, den, v = sample(q)
                a, b = v[:, 1] * f / den, v[:, 2] * f / den
                return np.stack([a * nx, a * ny, a, b * nx, b * ny, b,
                                 -(a * ux + b * uy) * nx, -(a * ux + b * uy) * ny], axis=1)
            if self.solver == "scipy":
                q = least_squares(res, np.zeros(8), jac=jac, max_nfev=40,
                                  loss="soft_l1", f_scale=2.0 * self.s).x
            else:
                q = _robust_lm(res, jac, 2.0 * self.s, max_nfev=40)
            A = np.array([[1 + q[0], q[1], q[2]], [q[3], 1 + q[4], q[5]], [q[6], q[7], 1.0]])
            M = Ci @ A @ C @ M
        Hn = np.linalg.inv(self.Si @ M)
        Hn = Hn / Hn[2, 2]
        S = self.samples[idx]
        p1 = _to_image(self.S @ np.linalg.inv(Hn), S)[0]
        if not np.isfinite(p1).all():
            return H, False
        shift = float(np.median(np.linalg.norm(p1 - p0, axis=1))) / self.s
        inside = ((p1[:, 0] >= 0) & (p1[:, 0] < dt.shape[1] - 1)
                  & (p1[:, 1] >= 0) & (p1[:, 1] < dt.shape[0] - 1))
        after = float((dt[p1[inside, 1].astype(int), p1[inside, 0].astype(int)] <= self.tol).mean()) \
            if inside.any() else 0.0
        if after > before + 0.01 and shift <= max_shift_px:
            return Hn, True
        return H, False


def track_homographies(anchor: dict, cam: dict, info, cfg: dict[str, Any],
                       reanchors: list[dict] | None = None) -> pd.DataFrame | None:
    """`reanchors`: independent per-frame homographies (PnLCalib candidates
    that passed their gates). Where the tracked pitch fails the line check
    on such a frame, tracking restarts from the candidate if it fits the
    white lines better."""
    pcfg, ccfg = cfg["pitch"], cfg["calibration"]
    tcfg = ccfg["tracking"]
    H0 = anchor_homography(anchor, pcfg)
    if H0 is None:
        return None
    rel, shape, scale = cam["rel"], cam["shape"], float(cam["scale"])
    n = len(rel)
    a = int(np.clip(anchor["frame"], 0, n - 1))
    snapper = Snapper(line_samples(pcfg, tcfg["sample_step_m"]), scale, ccfg)

    def frame_maps(t):
        L = unpack(cam["lines"][t], shape)
        G = unpack(cam["grass"][t], shape)
        dt = cv2.distanceTransform((~L).astype(np.uint8), cv2.DIST_L2, 3)
        return dt, G

    def settle(H, dt, gr):
        """Snap a fresh anchor onto the lines (absorbs click or PnLCalib error)."""
        for _ in range(tcfg["anchor_rounds"]):
            H, moved = snapper.snap(H, dt, gr, tcfg["anchor_max_shift_px"])
            if not moved:
                break
        return H

    dt, gr = frame_maps(a)
    H0 = settle(H0, dt, gr)
    re = {int(c["frame"]): np.asarray(c["homography"], float).reshape(3, 3)
          for c in (reanchors or []) if int(c["frame"]) != a}
    used: list[int] = []

    Hs = [None] * n
    match = np.full(n, np.nan)
    npts = np.zeros(n, int)
    snapped = np.zeros(n, bool)
    Hs[a] = H0
    match[a], npts[a] = snapper.match(H0, dt, gr)
    retry = max(1, int(round(tcfg["snap_retry_seconds"] * info.fps)))
    for step in (1, -1):
        cur = H0
        t = a + step
        wait = 0
        while 0 <= t < n:
            # rel[t]: t -> t-1. Forward: H_t = H_{t-1} rel[t]; backward: H_t = H_{t+1} rel[t+1]^-1
            cur = cur @ rel[t] if step == 1 else cur @ np.linalg.inv(rel[t + 1])
            cur = cur / cur[2, 2]
            dt, gr = frame_maps(t)
            m, k = snapper.match(cur, dt, gr)
            wait -= 1
            # After a rejected snap, wait before retrying unless the frame fails outright.
            if not np.isnan(m) and m < tcfg["snap_below"] and (wait <= 0 or m < tcfg["verify_min"]):
                cur, snapped[t] = snapper.snap(cur, dt, gr, tcfg["max_shift_px"])
                if snapped[t]:
                    m, k = snapper.match(cur, dt, gr)
                else:
                    wait = retry
            if t in re and (np.isnan(m) or m < tcfg["verify_min"]):
                cand = settle(re[t], dt, gr)
                mc, kc = snapper.match(cand, dt, gr)
                if not np.isnan(mc) and (np.isnan(m) or mc > m):
                    cur, m, k = cand, mc, kc
                    used.append(t)
            Hs[t], match[t], npts[t] = cur, m, k
            t += step

    # Repair: from each re-anchor, track outwards both ways and replace frames
    # that failed the line check, while the new fit is better; stop at frames
    # that already pass.
    for r in used:
        for step in (1, -1):
            cur, t = Hs[r], r + step
            while 0 <= t < n:
                if not np.isnan(match[t]) and match[t] >= tcfg["verify_min"]:
                    break
                cur = cur @ rel[t] if step == 1 else cur @ np.linalg.inv(rel[t + 1])
                cur = cur / cur[2, 2]
                dt, gr = frame_maps(t)
                mm, kk = snapper.match(cur, dt, gr)
                if not np.isnan(mm) and mm < tcfg["snap_below"]:
                    cur, ok = snapper.snap(cur, dt, gr, tcfg["max_shift_px"])
                    if ok:
                        mm, kk = snapper.match(cur, dt, gr)
                if np.isnan(mm) or (not np.isnan(match[t]) and mm <= match[t]):
                    break
                Hs[t], match[t], npts[t] = cur, mm, kk
                t += step
    reanchored = len(used)

    # Validity: verified frames, failures, and how far each frame is from a
    # verified one (camera tracking alone is trusted only that long).
    verified = (npts >= tcfg["verify_min_points"]) & (np.nan_to_num(match) >= tcfg["verify_min"])
    failed = (npts >= tcfg["verify_min_points"]) & (np.nan_to_num(match, nan=1.0) < tcfg["verify_min"])
    max_gap = int(round(tcfg["max_unverified_seconds"] * info.fps))
    idx = np.where(verified)[0]
    if len(idx) == 0:
        valid = np.zeros(n, bool)
    else:
        near = np.abs(np.arange(n)[:, None] - idx[None, :]).min(axis=1)
        valid = (near <= max_gap) & ~failed

    # Light smoothing through 4 image anchor points (removes snap jitter).
    w, h = info.width, info.height
    ax = np.array([[0.15, 0.45], [0.85, 0.45], [0.15, 0.95], [0.85, 0.95]]) * np.array([w, h])
    A = np.stack([_to_image(H, ax)[0].ravel() for H in Hs])
    sw = max(1, int(round(tcfg["smooth_seconds"] * info.fps)) | 1)
    A = pd.DataFrame(A).rolling(sw, center=True, min_periods=1).mean().to_numpy()

    rows = []
    for t in range(n):
        Hsm = cv2.getPerspectiveTransform(ax.astype(np.float32), A[t].reshape(4, 2).astype(np.float32))
        rows.append((t, bool(valid[t]), not bool(verified[t]), *Hsm.ravel(),
                     float(match[t]), int(npts[t]), bool(snapped[t])))
    cols = (["frame", "valid", "filled"] + [f"h{i}" for i in range(9)]
            + ["line_match", "line_points", "snapped"])
    df = pd.DataFrame(rows, columns=cols)
    df.attrs["reanchored"] = reanchored
    return df


def run_calibration(video_path: str, cam: dict | None, anchor: dict | None, info,
                    cfg: dict[str, Any], out_path: str, cam_path: str,
                    force: bool = False, reanchors: list[dict] | None = None) -> pd.DataFrame | None:
    """Homographies tracked from the anchor (clicked or automatic), or None."""
    if not cfg["calibration"].get("enabled", True) or cam is None or anchor is None:
        if os.path.exists(out_path):
            os.remove(out_path)
        return None
    re_key = [(int(c["frame"]), [round(float(v), 9) for v in np.asarray(c["homography"]).ravel()])
              for c in (reanchors or [])]
    key = {"calibration": cfg["calibration"]["tracking"], "pitch": [cfg["pitch"]["length"], cfg["pitch"]["width"]],
           "anchor": anchor, "reanchors": re_key, "camera": file_sig(cam_path)}
    if not force and is_fresh(out_path, key):
        print(f"[calib] cache hit -> {out_path}")
        return pd.read_parquet(out_path)
    df = track_homographies(anchor, cam, info, cfg, reanchors)
    if df is None:
        return None
    df.to_parquet(out_path, index=False)
    mark(out_path, key)
    ver = (~df.filled).mean() * 100
    how = (f"{len(anchor['points'])} clicked points" if anchor.get("points")
           else f"automatic, {anchor.get('source', 'homography')}")
    print(f"[calib] anchor frame {anchor['frame']} ({how}): "
          f"valid {df.valid.mean() * 100:.1f}% of frames, verified on the white lines in {ver:.1f}%, "
          f"median line match {df.line_match.median():.2f}, snapped {df.snapped.mean() * 100:.0f}%, "
          f"re-anchored {df.attrs.get('reanchored', 0)}x -> {out_path}")
    return df
