"""Footall Analytics - the web app.

    streamlit run app.py

Upload a clip -> watch it being processed -> explore the annotated video,
the board (possession, passes, interceptions, tackles), and the players,
whom you can name; names are drawn under each player's circle with their
speed underneath.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import time

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from analyze import load_config, load_mapping, load_names, paths_for, run_pipeline  # noqa: E402
from src.rejoin import camera_pan  # noqa: E402
from src.roster import make_thumbnails, roster_table  # noqa: E402
from src.speed import compute_speeds, compute_speeds_approx  # noqa: E402
from src.video import probe  # noqa: E402
from ui import parts  # noqa: E402
from ui.theme import CSS  # noqa: E402

st.set_page_config(page_title="Footall Analytics", page_icon=":material/sports_soccer:",
                   layout="wide", initial_sidebar_state="collapsed")
st.html(f"<style>{CSS}</style>")

CFG = load_config("config.yaml")
KITS = CFG["teams"]["kits"]
UPLOAD_DIR = os.path.join(CFG["paths"]["data_dir"], "uploads")
ss = st.session_state
ss.setdefault("view", "upload")
ss.setdefault("video", None)
ss.setdefault("redraw", False)
ss.setdefault("start", 0)
ss.setdefault("error", None)


def kit_hex(team: str) -> str:
    for k in KITS:
        if k["name"] == team:
            b = k["draw_bgr"]
            return f"#{b[2]:02X}{b[1]:02X}{b[0]:02X}"
    return "#8FA69A"


def analysed_clips() -> list[str]:
    """Videos in data/ (and uploads) that already have an annotated output."""
    vids = glob.glob(os.path.join(UPLOAD_DIR, "*.mp4")) + \
        glob.glob(os.path.join(CFG["paths"]["data_dir"], "*.mp4"))
    seen, out = set(), []
    for v in vids:   # one entry per result set (uploads win over data/)
        name = paths_for(v, CFG)["name"]
        if name not in seen and os.path.exists(paths_for(v, CFG)["video_out"]):
            seen.add(name)
            out.append(v)
    return out


def go(view: str, **kw) -> None:
    ss.view = view
    for k, v in kw.items():
        ss[k] = v
    st.rerun()


# --------------------------------------------------------------- upload ----
def view_upload() -> None:
    st.html(parts.topboard(0))
    left, right = st.columns([7, 5], gap="large")
    with left:
        st.html('<h1 class="headline board-type rise">Drop in a<br><em>match clip</em></h1>'
                '<p class="lede rise" style="--d:1">A short, wide-angle broadcast shot works best: '
                'under 30 seconds, 1080p. Every player gets a team-coloured circle, the ball is '
                'followed, and possession, passes and interceptions are counted, all on this '
                "laptop's GPU.</p>")
        if ss.error:
            st.html(f'<div class="note warn rise">{parts.esc(ss.error)}</div>')
        clip = st.file_uploader("Match clip (MP4, MOV or MKV)", type=["mp4", "mov", "mkv"])
        b1, b2, _ = st.columns([3, 3, 4])
        if b1.button("Analyse clip", type="primary", disabled=clip is None, use_container_width=True):
            os.makedirs(UPLOAD_DIR, exist_ok=True)
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(clip.name)[0]).strip("_") or "clip"
            dst = os.path.join(UPLOAD_DIR, f"{stem}.mp4")
            with open(dst, "wb") as f:
                f.write(clip.getbuffer())
            go("processing", video=dst, redraw=False, error=None, start=0)
        sample = os.path.join(CFG["paths"]["data_dir"], "match.mp4")
        if os.path.exists(sample) and b2.button("Use the sample clip", use_container_width=True):
            go("processing", video=sample, redraw=False, error=None, start=0)
    with right:
        st.html('<h3 class="rise" style="--d:2;margin-top:8px !important">What you get</h3>'
                '<div class="measures rise" style="--d:3">'
                + "".join(f"<span>{m}</span>" for m in
                          ["Team circles", "Ball marker"]
                          + (["Minimap"] if CFG["pitch"].get("enabled", True) else [])
                          + ["Possession", "Passes", "Interceptions", "Tackles",
                             "Player speed", "Your player names"])
                + "</div>")
        done = analysed_clips()
        if done:
            st.html('<h3 class="rise" style="--d:4">Already analysed</h3>')
            for v in done:
                info = probe(v)
                label = f"Open {os.path.splitext(os.path.basename(v))[0]} · {info.duration_s:.0f}s"
                if st.button(label, key=f"open_{v}", use_container_width=True):
                    go("results", video=v, start=0, error=None)


# ----------------------------------------------------------- processing ----
def view_processing() -> None:
    st.html(parts.topboard(1, live=True))
    left, right = st.columns([6, 6], gap="large")
    with left:
        st.html(parts.footballer_scene())
    holder = right.empty()
    t0 = time.time()
    last = {"label": None, "pct": -10.0, "t": 0.0}

    def progress(label: str, frac: float) -> None:
        now = time.time()
        pct = parts.overall_fraction(parts.stage_of(label), frac) * 100
        if label == last["label"] and pct - last["pct"] < 2 and now - last["t"] < 1.5:
            return
        last.update(label=label, pct=pct, t=now)
        holder.html(parts.progress_panel(label, frac, now - t0, ss.redraw))

    progress("Spotting players and the ball", 0.0)
    try:
        res = run_pipeline(ss.video, CFG, progress=progress)
        p = res["paths"]
        make_thumbnails(ss.video, res["tracks"], os.path.join(p["work"], "thumbs"))
    except Exception as exc:  # shown to the user with a way back
        go("upload", error=f"The analysis stopped: {exc}. Check the GPU is free "
                           "(close other GPU apps) and try again.")
        return
    go("results", start=0)


# -------------------------------------------------------------- results ----
def load_results(video: str):
    p = paths_for(video, CFG)
    with open(p["stats"], "r", encoding="utf-8") as f:
        stats = json.load(f)
    # One ID per player (rejoined); fall back to raw tracks for old outputs.
    tracks = pd.read_parquet(p["players"] if os.path.exists(p["players"]) else p["tracks"])
    teams = pd.read_parquet(p["roles"] if os.path.exists(p["roles"]) else p["teams"])
    positions = pd.read_parquet(p["positions"]) if os.path.exists(p["positions"]) else None
    return p, stats, tracks, teams, positions


def jump_to_event() -> None:
    pick = ss.get("evpick")
    if pick is not None:
        ss.start = max(0, int(ss.ev_times[pick] - 1.5))


def view_results() -> None:
    try:
        p, stats, tracks, teams, positions = load_results(ss.video)
    except FileNotFoundError:
        go("upload", error="That clip's results are missing. Analyse it again.")
        return
    info = probe(ss.video)
    if positions is not None:
        speeds = compute_speeds(positions, info.fps, CFG)
    else:
        speeds = compute_speeds_approx(tracks, camera_pan(tracks, info.n_frames), info.fps, CFG)
    names = load_names(p["names"], load_mapping(p["rejoin"]))
    st.html(parts.topboard(2))

    head_l, head_r = st.columns([8, 4], vertical_alignment="bottom")
    head_l.html(f'<h1 class="board-type rise" style="font-size:3.2rem;margin:0">{parts.esc(p["name"])}</h1>'
                f'<div class="muted rise" style="--d:1">{stats["duration_s"]:.1f} s · {info.fps:.0f} fps · '
                f'{teams.role.isin(["player", "goalkeeper"]).sum()} player IDs</div>')
    if head_r.button("Analyse another clip", use_container_width=True):
        go("upload", error=None)

    vid, board = st.columns([7, 5], gap="large")
    with vid:
        st.video(p["video_out"], start_time=int(ss.start))
        events = stats.get("events", [])
        if events:
            labels = []
            ss.ev_times = {}
            for e in events:
                m, s = divmod(int(e["time_s"]), 60)
                lab = f'{m}:{s:02d} {e["type"].capitalize()} · {e["team"]}'
                labels.append(lab)
                ss.ev_times[lab] = e["time_s"]
            st.pills("Jump to an event", labels, key="evpick", on_change=jump_to_event)
        else:
            st.html('<div class="note">No passes or interceptions were detected in this clip.</div>')
    with board:
        st.html(parts.board_column(stats, KITS))
        ctrl = stats["controlled_seconds"]
        notes = (f'<div class="note">The ball was under someone\'s control for '
                 f'<b>{sum(ctrl.values()):.1f} s</b>; loose or unseen for '
                 f'<b>{stats["loose_or_unknown_seconds"]:.1f} s</b>, which possession leaves out.</div>')
        if positions is None:
            notes += ('<div class="note warn">The minimap is off: the pitch-landmark model missed its '
                      'accuracy test (6.9 m average error against a 2 m target), so player dots would '
                      'be drawn in the wrong place. Speeds marked <b>~</b> are estimated from each '
                      "player's height on screen instead.</div>")
        if "player-height scale" in stats.get("distance_methods_used", []):
            notes += ('<div class="note">Pass distances were estimated from player heights where '
                      'the pitch was not calibrated.</div>')
        st.html(notes)
        d1, d2 = st.columns(2)
        with open(p["video_out"], "rb") as f:
            d1.download_button("Download video", f.read(), file_name=os.path.basename(p["video_out"]),
                               mime="video/mp4", use_container_width=True)
        d2.download_button("Download stats", json.dumps(stats, indent=2),
                           file_name=os.path.basename(p["stats"]), mime="application/json",
                           use_container_width=True)

    # ---- players ------------------------------------------------------
    st.html('<h2>Players</h2><p class="lede" style="margin-bottom:8px">Type a name to print it '
            "under that player's circle, with their speed beneath. One player can appear as "
            "several IDs when the camera loses them; give those IDs the same name.</p>")
    thumbs = make_thumbnails(ss.video, tracks, os.path.join(p["work"], "thumbs"))
    roster = roster_table(tracks, teams, speeds, info.fps)
    roster = roster[roster.role.isin(["player", "goalkeeper"]) & (roster.team != "")]
    roster = roster.sort_values(["seconds"], ascending=False)

    with st.form("names", border=False):
        tabs = st.tabs([f'{k["name"]} · {int((roster.team == k["name"]).sum())}' for k in KITS])
        for tab, kit in zip(tabs, KITS):
            with tab:
                rows = roster[roster.team == kit["name"]]
                n_cols = 6
                for start in range(0, len(rows), n_cols):
                    cols = st.columns(n_cols)
                    for j, r in enumerate(rows.iloc[start:start + n_cols].itertuples(index=False)):
                        tid = int(r.track_id)
                        with cols[j]:
                            st.html(parts.player_plate(
                                tid, names.get(str(tid), ""), r.team, r.role, kit_hex(r.team),
                                thumbs.get(tid), None if pd.isna(r.avg_kmh) else float(r.avg_kmh),
                                None if pd.isna(r.top_kmh) else float(r.top_kmh), float(r.seconds),
                                d=min(start + j, 12), approx=positions is None))
                            st.text_input(f"Name for #{tid}", value=names.get(str(tid), ""),
                                          key=f"nm_{tid}", placeholder=f"Name #{tid}",
                                          label_visibility="collapsed", max_chars=24)
                    st.html('<div class="rostergap"></div>')
        saved = st.form_submit_button("Save names & redraw video", type="primary")
    if saved:
        new = {str(int(t)): ss.get(f"nm_{int(t)}", "").strip() for t in roster.track_id}
        merged = {**names, **new}
        merged = {k: v for k, v in merged.items() if v}
        with open(p["names"], "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=1, ensure_ascii=False)
        go("processing", redraw=True)


VIEWS = {"upload": view_upload, "processing": view_processing, "results": view_results}
# One root placeholder: switching views replaces the whole previous view at
# once, instead of leaving its tail on screen (dimmed) while a long
# processing run blocks the script.
root = st.empty()
with root.container():
    VIEWS.get(ss.view, view_upload)()
