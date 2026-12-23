"""Make the README pictures from the pipeline's own outputs.

    python docs/img/make_figures.py

Reads outputs/match/... (git-ignored) and writes docs/img/*.png. No broadcast
pixels are used: the "what the video shows" picture redraws the real
overlays (same drawing code as the renderer) on a plain pitch, with the pitch
lines placed where the camera saw them.
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.events import Segment, control_segments, controller_per_frame, summarise  # noqa: E402
from src.minimap import Minimap  # noqa: E402
from src.overlay import draw_player_label, draw_stats_bar  # noqa: E402
from src.pitch import homography_of, pitch_lines, project  # noqa: E402
from src.render import _draw_ellipse, draw_ball_marker, track_colors  # noqa: E402
from src.speed import compute_speeds  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(ROOT, "outputs", "match")
with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

CITY, LIV, GREY = "#3D8FD1", "#D2353B", "#8A8F98"
INK, MUTED, RULE = "#1F2328", "#5B636E", "#D9DDE2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- pipeline --
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(-1, 150)
    ax.set_ylim(-4, 47)
    ax.axis("off")
    bw, bh = 26, 10

    def box(x, y, title, sub, color, w=bw):
        ax.add_patch(FancyBboxPatch((x, y), w, bh, boxstyle="round,pad=0.3,rounding_size=1.6",
                                    fc=color, ec="none"))
        ax.text(x + w / 2, y + bh * 0.64, title, ha="center", va="center", fontsize=10.5,
                weight="bold", color=INK)
        ax.text(x + w / 2, y + bh * 0.28, sub, ha="center", va="center", fontsize=8.5, color=MUTED)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
                                     color=MUTED, lw=1.3, shrinkA=0, shrinkB=0))

    gpu, cpu, out = "#E3EEF9", "#EEF1F4", "#FBEFD9"
    xs = [0, 30, 62, 94, 124]                    # column x positions
    ys = [32, 18, 4]                             # row y positions
    mid = lambda y: y + bh / 2                   # noqa: E731
    box(xs[0], ys[0], "Your clip", "any .mp4", out, w=22)
    box(xs[1], ys[0], "1  Find people + ball", "YOLO, on the GPU", gpu)
    box(xs[2], ys[0], "2a  Camera motion", "+ white-line masks", cpu)
    box(xs[2], ys[1], "2b  Pin the pitch", "PnLCalib, GPU, every 4 s", gpu)
    box(xs[2], ys[2], "2c  Ball path", "best chain of guesses", cpu)
    box(xs[3], ys[0], "3  Follow players", "BoT-SORT tracker", cpu)
    box(xs[3], ys[1], "4  Map to the pitch", "carry the pin, snap to lines", cpu)
    box(xs[3], ys[2], "5  Teams, IDs, events", "shirts, passes, speed", cpu)
    box(xs[4], ys[1], "6  Draw the video", "overlays + NVENC", out, w=24)
    arrow(22.4, mid(ys[0]), xs[1] - 0.4, mid(ys[0]))
    for y in ys:                                  # detections feed all three
        arrow(xs[1] + bw + 0.4, mid(ys[0]) - (ys[0] - y) * 0.15, xs[2] - 0.4, mid(y))
    arrow(xs[2] + bw + 0.4, mid(ys[0]), xs[3] - 0.4, mid(ys[0]))   # camera -> tracker
    arrow(xs[2] + bw + 0.4, mid(ys[0]) - 1.5, xs[3] - 0.4, mid(ys[1]) + 1.5)  # camera -> map
    arrow(xs[2] + bw + 0.4, mid(ys[1]), xs[3] - 0.4, mid(ys[1]))   # pin -> map
    arrow(xs[2] + bw + 0.4, mid(ys[2]), xs[3] - 0.4, mid(ys[2]))   # ball -> events
    arrow(xs[3] + bw / 2, ys[0] - 0.4, xs[3] + bw / 2, ys[1] + bh + 0.4)
    arrow(xs[3] + bw / 2, ys[1] - 0.4, xs[3] + bw / 2, ys[2] + bh + 0.4)
    arrow(xs[3] + bw + 0.4, mid(ys[2]), xs[4] - 0.4, mid(ys[1]) - 2)
    ax.text(xs[2] + bw / 2, 45.0, "run side by side", ha="center", fontsize=9, color=MUTED, style="italic")
    ax.plot([xs[2], xs[2] + bw], [43.8, 43.8], color=MUTED, lw=0.8)
    for c, label, x in ((gpu, "graphics card (GPU)", 1), (cpu, "processor (CPU)", 26),
                        (out, "input / output", 47)):
        ax.add_patch(Rectangle((x, -3.4), 2.4, 2.4, fc=c, ec="none"))
        ax.text(x + 3.4, -2.2, label, va="center", fontsize=9, color=MUTED)
    save(fig, "pipeline.png")


# ----------------------------------------------------- what the video shows --
def fig_overlay(frame: int = 640):
    homs = pd.read_parquet(os.path.join(W, "homography.parquet"))
    tracks = pd.read_parquet(os.path.join(W, "players.parquet"))
    teams = pd.read_parquet(os.path.join(W, "roles.parquet"))
    ball = pd.read_parquet(os.path.join(W, "ball.parquet"))
    pos = pd.read_parquet(os.path.join(W, "positions.parquet"))
    with open(os.path.join(ROOT, "outputs", "match_stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    fw, fh, fps = 1920, 1080, 30.0
    # Plain grass with mowing stripes, then the pitch lines where this
    # frame's homography puts them (pitch -> image).
    img = np.zeros((fh, fw, 3), np.uint8)
    img[:] = (60, 120, 52)
    H = homography_of(homs.set_index("frame").loc[frame])
    Hi = np.linalg.inv(H)
    L, Wd = CFG["pitch"]["length"], CFG["pitch"]["width"]
    for k in range(0, 21, 2):                       # stripes: 5.25 m bands
        x0, x1 = k * L / 20, (k + 1) * L / 20
        quad = project(Hi, np.array([[x0, -5], [x1, -5], [x1, Wd + 5], [x0, Wd + 5]]))
        cv2.fillPoly(img, [quad.astype(np.int32)], (54, 110, 47), cv2.LINE_AA)
    for line in pitch_lines(L, Wd):
        dense = np.concatenate([np.linspace(a, b, 40) for a, b in zip(line[:-1], line[1:])])
        p = project(Hi, dense)
        ok = np.isfinite(p).all(1)
        cv2.polylines(img, [p[ok].astype(np.int32)], False, (225, 230, 225), 3, cv2.LINE_AA)
    # Players as neutral placeholders (no broadcast pixels), then the real overlays.
    g = tracks[tracks.frame == frame]
    for r in g.itertuples(index=False):
        x1, y1, x2, y2 = map(int, (r.x1, r.y1, r.x2, r.y2))
        cv2.rectangle(img, (x1 + 3, y1 + 2), (x2 - 3, y2 - 2), (205, 210, 205), -1, cv2.LINE_AA)
        hx, hy = (x1 + x2) // 2, y1 + max(4, (x2 - x1) // 3)
        cv2.circle(img, (hx, hy), max(4, (x2 - x1) // 4), (170, 178, 170), -1, cv2.LINE_AA)
    colors = track_colors(teams, CFG)
    rcfg = CFG["render"]
    labelled = set(teams.track_id[teams.role.isin(["player", "goalkeeper"])].astype(int))
    speeds = compute_speeds(pos, fps, CFG)
    sp = {int(t): s for t, s in speeds[speeds.frame == frame][["track_id", "speed_kmh"]].itertuples(index=False)}
    for r in g.itertuples(index=False):
        _draw_ellipse(img, (r.x1, r.y1, r.x2, r.y2), rcfg["ellipse"], colors.get(int(r.track_id), (0, 215, 255)))
        if int(r.track_id) in labelled:
            below = r.y2 + (r.x2 - r.x1) / 2 * rcfg["ellipse"]["height_ratio"] + 2
            draw_player_label(img, (r.x1 + r.x2) / 2, below, f"#{int(r.track_id)}",
                              sp.get(int(r.track_id)), rcfg["labels"])
    b = ball.iloc[frame]
    if b.state != "unknown":
        cv2.circle(img, (int(b.x), int(b.y)), 7, (245, 245, 245), -1, cv2.LINE_AA)
        draw_ball_marker(img, b.x, b.y, b.state, rcfg["ball"])
    mm = Minimap(CFG, homs, fw, fh)
    mm.draw(img, bool(homs.set_index("frame").at[frame, "valid"]), pos[pos.frame == frame], colors,
            set(teams.track_id[teams.role == "other"].astype(int)))
    names = [k["name"] for k in CFG["teams"]["kits"]]
    tcol = {int(r.track_id): r.team for r in teams.itertuples(index=False)}
    ctrl = controller_per_frame(tracks, teams, ball, dict(CFG["events"]))
    segs = control_segments(ctrl, tcol, fps, dict(CFG["events"]))
    st = summarise(segs, stats["events"], names, len(ball), fps, upto_frame=frame)
    draw_stats_bar(img, st, CFG["teams"]["kits"], rcfg["stats_bar"]["top_px"])
    out = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, "overlay.png"), out)
    print("wrote overlay.png (frame", frame, ")")


# ------------------------------------------------------------ ball control --
def fig_control():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})

    def player(ax, x, y, h, color, label):
        w = h * 0.38
        ax.add_patch(FancyBboxPatch((x - w / 2, y), w, h * 0.78, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc=color, ec="none", alpha=0.9))
        ax.add_patch(Circle((x, y + h * 0.9), h * 0.11, fc=color, ec="none"))
        ax.text(x, y - 0.55, label, ha="center", va="top", fontsize=10, color=INK)

    ax = axes[0]
    ax.set_title("Who has the ball?", loc="left", fontsize=12.5, weight="bold")
    h = 4.0
    player(ax, 3, 1, h, CITY, "")
    ax.add_patch(Circle((3, 1), 0.6 * h, fc="none", ec=CITY, lw=1.5, ls="--"))
    ax.add_patch(Circle((4.6, 1.3), 0.28, fc="white", ec=INK, lw=1.3))
    ax.text(3, -2.1, "ball inside: control", ha="center", fontsize=10)
    player(ax, 10.5, 1, h, GREY, "")
    ax.add_patch(Circle((10.5, 1), 0.6 * h, fc="none", ec=GREY, lw=1.5, ls="--"))
    ax.add_patch(Circle((13.9, 1.8), 0.28, fc="white", ec=INK, lw=1.3))
    ax.text(10.5, -2.1, "ball outside: loose", ha="center", fontsize=10)
    ax.text(-0.5, 7.0, "Circle radius: 0.6 × the player's height, from the feet.\n"
            "The ball must stay inside for at least 0.2 s.", fontsize=9, color=MUTED, va="top")
    ax.set_xlim(-0.5, 15)
    ax.set_ylim(-2.8, 7.4)
    ax.set_aspect("equal")
    ax.axis("off")

    ax = axes[1]
    ax.set_title("What changed hands?", loc="left", fontsize=12.5, weight="bold")
    player(ax, 1.5, 2.2, 3.2, CITY, "A")
    player(ax, 9.0, 5.0, 3.2, CITY, "B (team-mate)")
    player(ax, 9.0, -1.2, 3.2, LIV, "C (opponent)")
    for (x1, y1), (x2, y2), txt in (((2.6, 3.6), (8.0, 6.0), "pass"), ((2.6, 3.0), (8.0, 0.4), "interception")):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color=INK, lw=1.6))
        ax.text((x1 + x2) / 2 - 0.4, (y1 + y2) / 2 + (0.5 if txt == "pass" else -0.9), txt, fontsize=10.5,
                weight="bold", ha="center")
    ax.text(12.2, 2.6, "Counted only if the ball\ntravelled ≥ 3 m and was not\nlost for more than 1.5 s.\n"
            "A → C → A in under 0.4 s\nis a duel A kept: no event.", fontsize=9, color=MUTED, va="center")
    ax.set_xlim(0, 18)
    ax.set_ylim(-2.6, 9)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "ball_control.png")


# -------------------------------------------------------------- timeline --
def fig_timeline():
    tracks = pd.read_parquet(os.path.join(W, "players.parquet"))
    teams = pd.read_parquet(os.path.join(W, "roles.parquet"))
    ball = pd.read_parquet(os.path.join(W, "ball.parquet"))
    with open(os.path.join(ROOT, "outputs", "match_stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    fps = 30.0
    tcol = {int(r.track_id): r.team for r in teams.itertuples(index=False)}
    ctrl = controller_per_frame(tracks, teams, ball, dict(CFG["events"]))
    segs: list[Segment] = control_segments(ctrl, tcol, fps, dict(CFG["events"]))
    fig, ax = plt.subplots(figsize=(11, 2.9))
    lanes = {"Man City": 1.0, "Liverpool": 0.0}
    col = {"Man City": CITY, "Liverpool": LIV}
    for s in segs:
        if s.team in lanes:
            ax.add_patch(Rectangle((s.start / fps, lanes[s.team] - 0.28), (s.end - s.start + 1) / fps - 0.04, 0.56,
                                   fc=col[s.team], ec="white", lw=1.0))
    for e in stats["events"]:
        t = e["time_s"]
        y = lanes[e["team"]] + 0.46
        mk = "v" if e["type"] == "pass" else "D"
        ax.plot([t], [y], marker=mk, ms=8, color=INK, mec="white", mew=1.2, zorder=5)
    ax.set_yticks([1, 0], ["Man City", "Liverpool"])
    ax.set_xlim(0, len(ball) / fps)
    ax.set_ylim(-0.6, 1.75)
    ax.set_xlabel("seconds into the clip")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    ax.plot([], [], "v", color=INK, ms=8, label="pass")
    ax.plot([], [], "D", color=INK, ms=7, label="interception")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.32), ncol=2, frameon=False, fontsize=9.5)
    p, i = stats["passes"], stats["interceptions"]
    ax.set_title(f"Who had the ball, and when.  Passes {p['Man City']} / {p['Liverpool']}, interceptions "
                 f"{i['Man City']} / {i['Liverpool']} (hand count: 7 / 2 and 1 / 1)", loc="left",
                 fontsize=11, pad=22)
    save(fig, "timeline.png")


# ------------------------------------------------------------ pitch fit --
def fig_fit():
    h = pd.read_parquet(os.path.join(W, "homography.parquet"))
    t = h.frame / 30.0
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.plot(t, h.line_match, color=CITY, lw=2)
    ax.axhline(CFG["calibration"]["tracking"]["verify_min"], color=MUTED, lw=1, ls="--")
    ax.text(0.3, CFG["calibration"]["tracking"]["verify_min"] - 0.08, "below this line the minimap dots are hidden",
            fontsize=9, color=MUTED)
    ax.set_ylim(0.4, 1.02)
    ax.set_xlim(0, t.max())
    ax.set_xlabel("seconds into the clip")
    ax.set_ylabel("share of pitch lines\non white paint")
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_title(f"How well the drawn pitch sits on the real lines (minimap shown in {h.valid.mean() * 100:.1f}% "
                 "of frames)", loc="left", fontsize=11)
    save(fig, "pitch_fit.png")


# ------------------------------------------------------------ speed-up --
def fig_speed():
    before = [("Detect", 70.2), ("Pin", 33.0), ("Track", 31.3), ("Ball", 2.9), ("Camera", 57.1),
              ("Map", 37.8), ("Teams", 5.9), ("Other", 1.4), ("Draw", 26.4)]
    after = [("Detect", 50.6), ("Pin, camera,\nball", 41.0), ("Track", 4.8), ("Map", 23.2),
             ("Teams", 6.6), ("Other", 1.0), ("Draw", 26.5)]
    fig, ax = plt.subplots(figsize=(11, 2.7))
    for row, (label, parts) in enumerate((("before: 265.5 s", before), ("now: 153.7 s", after))):
        x = 0.0
        y = 1 - row
        for name, sec in parts:
            ax.add_patch(Rectangle((x, y - 0.3), sec - 1.0, 0.6, fc=CITY if row else "#9DB7CF", ec="none"))
            if sec >= 14:
                ax.text(x + sec / 2, y, f"{name}\n{sec:.0f} s", ha="center", va="center", fontsize=8.5,
                        color="white" if row else INK)
            x += sec
        ax.text(x + 3, y, label, va="center", fontsize=10.5, weight="bold")
    ax.text(0, -0.62, "Unlabelled slivers, each under 7 s: ball path, teams, joining IDs, events, and tracking now (5 s).",
            fontsize=8.5, color=MUTED)
    ax.set_xlim(0, 310)
    ax.set_ylim(-0.75, 1.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("seconds for the 34.5 s clip, nothing cached (RTX 2050 laptop)")
    ax.set_title("Making it quicker", loc="left", fontsize=11)
    save(fig, "speedup.png")


if __name__ == "__main__":       # optional args: pipeline overlay control timeline fit speed
    figs = {"pipeline": fig_pipeline, "overlay": fig_overlay, "control": fig_control,
            "timeline": fig_timeline, "fit": fig_fit, "speed": fig_speed}
    for name in sys.argv[1:] or figs:
        figs[name]()
