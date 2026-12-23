"""Automatic pitch pin with PnLCalib (GPU candidates, CPU choice).

PnLCalib (Gutiérrez-Pérez & Agudo; code GPL-2.0-or-later, weights CC BY 4.0;
https://github.com/mguti97/PnLCalib) detects pitch keypoints and line ends
with two HRNet networks and solves a full camera per frame. It is not fast
enough (about 0.9 s per frame on the RTX 2050) or reliable enough on its own
for every frame, so it is used only to *start* the tracker in src/calib.py:

1. Stage 1 (GPU): run PnLCalib on one frame every `sample_seconds`; keep
   each frame's homography, keypoint count and reprojection error
   (outputs/<name>/autopin.parquet). Runs alone on the GPU, after YOLO.
2. Stage 2 (CPU): keep candidates with enough keypoints and a low
   reprojection error, then check each against that frame's detected white
   lines (src/camera.py masks, the same check src/calib.py uses). The best
   one becomes the anchor, exactly like four clicked points would.

Precedence (outputs/<name>/calib.json): the user's clicks win; {"mode":
"off"} turns the minimap off; no file means "pin automatically".
Homographies here map full-resolution image pixels to pitch metres in this
project's convention (105 x 68, origin at the far-left corner as seen).
"""

from __future__ import annotations

import copy
import os
import sys
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .cache import file_sig, is_fresh, mark
from .video import probe

# PnLCalib's pitch coordinates are centred on the centre spot.
_T_CENTRED = np.array([[1, 0, -52.5], [0, 1, -34.0], [0, 0, 1]], float)


def available(cfg: dict[str, Any]) -> bool:
    a = cfg.get("autopin") or {}
    return bool(a.get("enabled")) and all(os.path.exists(p) for p in
                                          (a["repo"], a["kp_weights"], a["line_weights"]))


def _load(acfg: dict[str, Any], device: int):
    import torch
    import yaml
    repo = os.path.abspath(acfg["repo"])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from model.cls_hrnet import get_cls_net          # PnLCalib (third_party)
    from model.cls_hrnet_l import get_cls_net as get_cls_net_l
    dev = torch.device(f"cuda:{device}")
    with open(os.path.join(repo, "config", "hrnetv2_w48.yaml")) as f:
        kp = get_cls_net(yaml.safe_load(f))
    with open(os.path.join(repo, "config", "hrnetv2_w48_l.yaml")) as f:
        ln = get_cls_net_l(yaml.safe_load(f))
    kp.load_state_dict(torch.load(acfg["kp_weights"], map_location=dev, weights_only=True))
    ln.load_state_dict(torch.load(acfg["line_weights"], map_location=dev, weights_only=True))
    return kp.to(dev).eval(), ln.to(dev).eval(), dev


def run_autopin_candidates(video_path: str, cfg: dict[str, Any], out_path: str,
                           force: bool = False, progress=None) -> pd.DataFrame | None:
    """PnLCalib on sampled frames. Columns: frame, n_kp, n_lines, rep_px, h0..h8."""
    if not available(cfg):
        return None
    acfg = cfg["autopin"]
    key = {"autopin": {k: acfg[k] for k in ("sample_seconds", "input_wh", "kp_threshold",
                                            "line_threshold", "half")},
           "weights": [file_sig(acfg["kp_weights"]), file_sig(acfg["line_weights"])],
           "video": file_sig(video_path)}
    if not force and is_fresh(out_path, key):
        print(f"[autopin] cache hit -> {out_path}")
        return pd.read_parquet(out_path)

    from .detect import _require_cuda
    _require_cuda(cfg["device"])
    import torch
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF
    kp_net, ln_net, dev = _load(acfg, cfg["device"])
    from utils.utils_calib import FramebyFrameCalib
    from utils.utils_heatmap import (complete_keypoints, coords_to_dict,
                                     get_keypoints_from_heatmap_batch_maxpool,
                                     get_keypoints_from_heatmap_batch_maxpool_l)

    info = probe(video_path)
    w_in, h_in = acfg["input_wh"]
    resize = T.Resize((h_in, w_in))
    step = max(1, int(round(acfg["sample_seconds"] * info.fps)))
    frames = list(range(0, info.n_frames, step))
    solver = FramebyFrameCalib(iwidth=info.width, iheight=info.height, denormalize=True)
    cap = cv2.VideoCapture(video_path)
    rows = []
    try:
        for i, fi in enumerate(frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                break
            x = resize(TF.to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).unsqueeze(0)).to(dev)
            with torch.no_grad(), torch.autocast("cuda", enabled=bool(acfg["half"])):
                hm, hm_l = kp_net(x), ln_net(x)
            kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(hm[:, :-1].float()),
                                threshold=acfg["kp_threshold"])
            ln = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(hm_l[:, :-1].float()),
                                threshold=acfg["line_threshold"])
            kp, ln = complete_keypoints(kp[0], ln[0], w=w_in, h=h_in, normalize=True)
            # update() rescales the dicts in place: hand it copies.
            solver.update(copy.deepcopy(kp), copy.deepcopy(ln))
            res = solver.heuristic_voting(refine_lines=True)
            H = None
            if res is not None:
                cp = res["cam_params"]
                K = np.array([[cp["x_focal_length"], 0, cp["principal_point"][0]],
                              [0, cp["y_focal_length"], cp["principal_point"][1]], [0, 0, 1]])
                It = np.eye(4)[:-1]
                It[:, -1] = -np.array(cp["position_meters"])
                P = K @ (np.array(cp["rotation_matrix"]) @ It)
                try:
                    H = np.linalg.inv(P[:, [0, 1, 3]] @ _T_CENTRED)   # image -> pitch
                    H = H / H[2, 2]
                except np.linalg.LinAlgError:
                    H = None
            rows.append((fi, len(kp), len(ln), float(res["rep_err"]) if H is not None else np.nan,
                         *(H.ravel() if H is not None else [np.nan] * 9)))
            if progress is not None:
                progress((i + 1) / len(frames))
    finally:
        cap.release()
        del kp_net, ln_net
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows, columns=["frame", "n_kp", "n_lines", "rep_px"] + [f"h{i}" for i in range(9)])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    mark(out_path, key)
    print(f"[autopin] PnLCalib on {len(df)} frames: {int(df.rep_px.notna().sum())} calibrated -> {out_path}")
    return df


def gated_candidates(cands: pd.DataFrame | None, cam: dict | None,
                     cfg: dict[str, Any]) -> list[dict]:
    """Candidates that pass the keypoint, reprojection and white-line gates,
    best line match first: [{frame, homography (3x3), line_match, points}]."""
    if cands is None or cam is None or not len(cands):
        return []
    from .calib import Snapper, line_samples
    from .camera import unpack
    acfg, tcfg = cfg["autopin"], cfg["calibration"]["tracking"]
    ok = cands[(cands.n_kp >= acfg["min_keypoints"]) & (cands.rep_px <= acfg["max_rep_px"])]
    snapper = Snapper(line_samples(cfg["pitch"], tcfg["sample_step_m"]), float(cam["scale"]), cfg["calibration"])
    out = []
    for r in ok.itertuples(index=False):
        H = np.array([getattr(r, f"h{i}") for i in range(9)], float).reshape(3, 3)
        L = unpack(cam["lines"][r.frame], cam["shape"])
        G = unpack(cam["grass"][r.frame], cam["shape"])
        dt = cv2.distanceTransform((~L).astype(np.uint8), cv2.DIST_L2, 3)
        m, n = snapper.match(H, dt, G)
        if not np.isnan(m) and m >= acfg["min_line_match"]:
            out.append({"frame": int(r.frame), "homography": H, "line_match": float(m), "points": int(n)})
    out.sort(key=lambda c: (c["line_match"], c["points"]), reverse=True)
    return out


def choose_anchor(good: list[dict], n_cands: int) -> dict | None:
    """The best gated candidate as an anchor dict for src/calib.py."""
    if not good:
        print(f"[autopin] none of {n_cands} PnLCalib candidates passed the gates - "
              "minimap off unless the pitch is pinned by hand")
        return None
    c = good[0]
    print(f"[autopin] anchor: frame {c['frame']} (line match {c['line_match']:.2f} over "
          f"{c['points']} points; {len(good)} of {n_cands} candidates passed)")
    return {"frame": c["frame"], "homography": [float(v) for v in c["homography"].ravel()],
            "source": "pnlcalib", "line_match": round(c["line_match"], 3)}
