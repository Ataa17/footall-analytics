"""HTML building blocks for the scoreboard UI (no JavaScript: Streamlit
sanitises scripts, and every motion here is CSS)."""

from __future__ import annotations

import base64
import functools
import html
import math
import os

STEPS = ["Upload", "Pin pitch", "Process", "Explore"]

# Pipeline progress labels (analyze.run_pipeline) -> stage plates + weights.
# Weights follow the measured stage times on the 34.5 s development clip
# (153.7 s clean run: detect 50.6, pin + camera + ball side by side 41.0,
# track 4.8, mapping 23.2, teams 6.6, events 0.9, render 26.5).
STAGES = [
    ("Players", ["Spotting players and the ball"], 0.33),
    ("Pitch", ["Finding the pitch lines"], 0.27),        # PnLCalib pin, camera motion, ball path
    ("Tracking", ["Following every player", "Following the ball"], 0.03),
    ("Mapping", ["Mapping the pitch"], 0.15),
    ("Teams", ["Sorting out the teams"], 0.04),
    ("Events", ["Counting passes and possession"], 0.01),
    ("Drawing", ["Drawing the overlays"], 0.17),
]

QUIPS = [
    "Warming up the hamstrings…",
    "Checking it with VAR. Still checking…",
    "Arguing about the offside line…",
    "Counting every pass, even the hopeful ones…",
    "The kit man is ironing the bibs…",
    "Teaching the keeper which way to dive…",
]


def esc(s) -> str:
    return html.escape(str(s))


def topboard(active: int, live: bool = False) -> str:
    bulbs = "".join(f'<i style="--i:{i}"></i>' for i in range(5))
    steps = []
    for i, name in enumerate(STEPS):
        cls = "done" if i < active else ("now" if i == active else "")
        steps.append(f'<div class="step {cls}"><span class="n">{i + 1}</span>{name}</div>')
    return (f'<div class="topboard rise"><div class="wordmark">'
            f'<div class="name board-type">Footall <b>Analytics</b></div>'
            f'<div class="bulbs {"live" if live else ""}" aria-hidden="true">{bulbs}</div></div>'
            f'<nav class="steps" aria-label="Progress">{"".join(steps)}</nav></div>')


_HERE = os.path.dirname(os.path.abspath(__file__))


@functools.lru_cache(maxsize=1)
def _scene_image_uri() -> str:
    """The scene as an SVG *image*: Streamlit's sanitiser strips inline SVG,
    but CSS animations still run inside an SVG image. Its styles and the
    board font are embedded, since an SVG image cannot fetch anything."""
    with open(os.path.join(_HERE, "scene_css.txt"), encoding="utf-8") as f:
        css = f.read()
    with open(os.path.join(_HERE, "..", "static", "fonts", "BigShouldersDisplay.woff2"), "rb") as f:
        font = base64.b64encode(f.read()).decode()
    css = (f'@font-face {{ font-family: "Board"; src: url(data:font/woff2;base64,{font}) format("woff2"); '
           f'font-weight: 100 900; }}\n' + css)
    svg = _scene_svg().replace("<!--STYLE-->", f"<style>{css}</style>")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode()


def footballer_scene() -> str:
    """A small looping set piece: run-up, kick, keeper dives the wrong way,
    the net bulges, GOAL flips on the board, celebration, cheeky moonwalk."""
    return (f'<div class="pitchbox rise" style="--d:2">'
            f'<img src="{_scene_image_uri()}" alt="A cartoon footballer kicks a ball into a goal '
            f'while your clip is processed"/>'
            f'<div class="quips" aria-live="off">'
            f'{"".join(f"<span style=--i:{i}>{esc(q)}</span>" for i, q in enumerate(QUIPS))}'
            f'</div></div>')


def _scene_svg() -> str:
    stripes = "".join(f'<rect x="{x}" y="186" width="80" height="34" fill="#1E5442" opacity=".55"/>'
                      for x in range(0, 640, 160))
    net = []
    for i in range(8):
        x = 556 + i * 8.5
        top = 71 + (x - 548) * (11 / 68)
        net.append(f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="185"/>')
    for j in range(1, 8):
        y = 70 + j * 15
        net.append(f'<line x1="548" y1="{y}" x2="616" y2="{min(y + 12, 183)}"/>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 220" width="640" height="220"><!--STYLE-->
  <rect x="0" y="186" width="640" height="34" fill="#174636"/>{stripes}
  <line x1="0" y1="186" x2="640" y2="186" stroke="#EFEDE4" stroke-opacity=".35" stroke-width="2"/>
  <g class="sc-goal"><rect x="540" y="18" width="80" height="32" fill="#070A08"/>
    <text x="580" y="42" text-anchor="middle" font-family="Board, sans-serif" font-weight="800" font-size="24" fill="#F2C230">GOAL</text></g>
  <g class="sc-net" stroke="#EFEDE4" stroke-opacity=".38" stroke-width="1">{''.join(net)}</g>
  <g stroke="#EFEDE4" stroke-width="4" stroke-linecap="square" fill="none">
    <line x1="548" y1="70" x2="548" y2="186"/><line x1="548" y1="70" x2="616" y2="82"/><line x1="616" y1="82" x2="616" y2="183"/></g>
  <g class="sc-keeper">
    <g stroke="#0B2A1E" stroke-width="5" stroke-linecap="round"><line x1="578" y1="186" x2="580" y2="160"/><line x1="586" y1="186" x2="584" y2="160"/></g>
    <rect x="573" y="130" width="18" height="32" fill="#8EDB6A"/>
    <g stroke="#8EDB6A" stroke-width="5" stroke-linecap="round"><line x1="573" y1="136" x2="562" y2="150"/><line x1="591" y1="136" x2="602" y2="150"/></g>
    <circle cx="582" cy="120" r="9" fill="#E7D3B8"/>
  </g>
  <g class="sc-player"><g transform="translate(96,186)">
    <g stroke="#E7D3B8" stroke-width="6" stroke-linecap="round">
      <line class="sc-legL" x1="-5" y1="-46" x2="-8" y2="0"/>
      <line class="sc-kick" x1="5" y1="-46" x2="9" y2="0"/></g>
    <rect x="-11" y="-54" width="22" height="13" fill="#EFEDE4"/>
    <rect x="-12" y="-86" width="24" height="34" fill="#6CABDD"/>
    <text x="0" y="-62" text-anchor="middle" font-family="Board, sans-serif" font-weight="800" font-size="15" fill="#070A08">10</text>
    <g class="sc-arms" stroke="#6CABDD" stroke-width="6" stroke-linecap="round"><line x1="-12" y1="-82" x2="-21" y2="-58"/><line x1="12" y1="-82" x2="21" y2="-58"/></g>
    <circle cx="0" cy="-98" r="12" fill="#E7D3B8"/>
    <path d="M-12 -101 a12 12 0 0 1 24 0 z" fill="#070A08"/>
  </g></g>
  <g class="sc-ballx"><g class="sc-bally"><g transform="translate(186,177)"><g class="sc-spin">
    <circle cx="0" cy="0" r="9" fill="#EFEDE4"/>
    <polygon points="0,-4 3.8,-1.2 2.4,3.2 -2.4,3.2 -3.8,-1.2" fill="#070A08"/>
  </g></g></g></g>
</svg>"""


def stage_of(label: str) -> int:
    for i, (_, labels, _) in enumerate(STAGES):
        if label in labels:
            return i
    return len(STAGES) if label == "Done" else 0


def overall_fraction(stage: int, frac: float) -> float:
    done = sum(w for _, _, w in STAGES[:stage])
    cur = STAGES[stage][2] * frac if stage < len(STAGES) else 0.0
    return min(1.0, (done + cur) / sum(w for _, _, w in STAGES))


def progress_panel(label: str, frac: float, elapsed_s: float, redraw: bool = False) -> str:
    stage = stage_of(label)
    pct = int(math.floor(overall_fraction(stage, frac) * 100))
    plates = []
    for i, (name, _, _) in enumerate(STAGES):
        if i < stage:
            plates.append(f'<div class="stage done"><span class="t">{name}</span><span class="p">Done</span></div>')
        elif i == stage:
            plates.append(f'<div class="stage now"><span class="t">{name}</span>'
                          f'<span class="p">{int(frac * 100)}%</span><span class="bar" style="--w:{frac * 100:.0f}%"></span></div>')
        else:
            plates.append(f'<div class="stage"><span class="t">{name}</span><span class="p">Waiting</span></div>')
    now = label if stage < len(STAGES) else "Final whistle"
    mins, secs = divmod(int(elapsed_s), 60)
    what = "Redrawing with your names" if redraw else "Analysing your clip"
    return (f'<div class="progress-head"><div><div class="muted small">{what}</div>'
            f'<div class="stage-now">{esc(now)}</div></div>'
            f'<div class="bigpct" role="status" aria-label="{pct} percent"><span class="flip">{pct}</span><small>%</small></div></div>'
            f'<div class="stage-rail">{"".join(plates)}</div>'
            f'<div class="elapsed">{mins}:{secs:02d} elapsed · cached stages are skipped</div>')


def board_column(stats: dict, kits: list[dict]) -> str:
    a, b = kits[0], kits[1]
    def hexcol(k):
        bgr = k["draw_bgr"]
        return f"#{bgr[2]:02X}{bgr[1]:02X}{bgr[0]:02X}"
    pa, pb = stats["possession_pct"][a["name"]], stats["possession_pct"][b["name"]]
    def poss(p):
        return "—" if p is None else f'{p:.0f}<small>%</small>'
    split = ""
    if pa is not None and pb is not None:
        split = (f'<div class="split"><i style="width:{pa}%;background:{hexcol(a)}"></i>'
                 f'<i style="width:{pb}%;background:{hexcol(b)}"></i></div>')
    rows = ""
    d = 2
    for key, lbl in (("passes", "Passes"), ("interceptions", "Interceptions")):
        rows += f'<div class="lbl">{lbl}</div>'
        for k in (a, b):
            rows += f'<div class="num"><span class="flip" style="--d:{d}">{stats[key][k["name"]]}</span></div>'
            d += 1
    return (f'<h3 style="margin-top:0 !important">Possession</h3>'
            f'<div class="teamrow">'
            f'<div class="teamplate" style="--team:{hexcol(a)}"><div class="tn">{esc(a["name"])}</div>'
            f'<div class="poss"><span class="flip" style="--d:0">{poss(pa)}</span></div></div>'
            f'<div class="teamplate" style="--team:{hexcol(b)}"><div class="tn">{esc(b["name"])}</div>'
            f'<div class="poss"><span class="flip" style="--d:1">{poss(pb)}</span></div></div></div>'
            f'{split}'
            f'<div class="counters"><div></div><div class="h">{esc(a["name"])}</div><div class="h">{esc(b["name"])}</div>{rows}</div>')


def player_plate(tid: int, name: str, team: str, role: str, color: str,
                 thumb_path: str | None, avg_kmh, top_kmh, seconds: float, d: int,
                 approx: bool = False) -> str:
    img = ""
    if thumb_path:
        with open(thumb_path, "rb") as f:
            img = f'<img alt="Player #{tid}" src="data:image/jpeg;base64,{base64.b64encode(f.read()).decode()}"/>'
    who = name or (f"{team}" if team else role.capitalize())
    if role == "goalkeeper":
        who = f"{who} · GK" if name else f"{team} keeper"
    if avg_kmh is None or (isinstance(avg_kmh, float) and math.isnan(avg_kmh)):
        spd = '<span title="Speed needs the pitch model">Speed —</span>'
    else:
        spd = f"<b>{avg_kmh:.0f}</b> avg · <b>{top_kmh:.0f}</b> top km/h"
        if approx:
            spd = "~ " + spd
    return (f'<div class="pp rise" style="--team:{color};--d:{d}">'
            f'<div class="photo">{img}<div class="id">#{tid}</div></div>'
            f'<div class="meta"><div class="who">{esc(who)}</div>'
            f'<div class="spd">{spd}</div>'
            f'<div class="spd">{seconds:.1f} s on screen</div></div></div>')
