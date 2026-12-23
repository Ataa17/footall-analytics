"""The scoreboard's visual system as one stylesheet.

Board green ground, black number plates with bone numerals, team plates in
sky blue and red, bulb yellow only for live state. Big Shoulders Display for
board lettering and numerals, Barlow for working text. Flat plates, square
corners. The signature move is `.flip`: a number slotting in like a plate.
"""

CSS = r"""
@font-face { font-family: "Board"; src: url("/app/static/fonts/BigShouldersDisplay.woff2") format("woff2");
  font-weight: 100 900; font-display: swap; }
@font-face { font-family: "Work"; src: url("/app/static/fonts/Barlow-400.woff2") format("woff2"); font-weight: 400; font-display: swap; }
@font-face { font-family: "Work"; src: url("/app/static/fonts/Barlow-500.woff2") format("woff2"); font-weight: 500; font-display: swap; }
@font-face { font-family: "Work"; src: url("/app/static/fonts/Barlow-600.woff2") format("woff2"); font-weight: 600; font-display: swap; }

:root {
  --board: #0B2A1E;  --board-2: #0F3326;  --board-3: #174636;  --board-4: #1E5442;
  --plate: #070A08;  --bone: #EFEDE4;  --bone-2: #B8C9BE;  --bone-3: #8FA69A;
  --bulb: #F2C230;   --city: #6CABDD;  --pool: #E0414E;
  --line: rgba(239, 237, 228, .14);
  --cell: 8px;
  --ease: cubic-bezier(.16, 1, .3, 1);
}

/* ---- page ---------------------------------------------------------- */
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--board) !important; color: var(--bone);
  font-family: "Work", "Segoe UI", sans-serif; font-variant-numeric: tabular-nums;
}
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu,
[data-testid="stStatusWidget"] { display: none !important; }
.block-container { max-width: 1440px; padding: calc(var(--cell) * 3) calc(var(--cell) * 5) calc(var(--cell) * 10) !important; }
::selection { background: var(--bulb); color: var(--plate); }
* { caret-color: var(--bulb); scrollbar-color: var(--board-4) var(--board); }
::-webkit-scrollbar { width: 12px; height: 12px; }
::-webkit-scrollbar-track { background: var(--board); }
::-webkit-scrollbar-thumb { background: var(--board-4); border: 3px solid var(--board); }
:focus-visible { outline: 2px solid var(--bulb) !important; outline-offset: 2px; }
p, li, label, .stMarkdown { font-family: "Work", sans-serif; }
a { color: var(--bulb); text-underline-offset: 3px; }

/* ---- board lettering ---------------------------------------------- */
.board-type { font-family: "Board", "Work", sans-serif; font-weight: 800; letter-spacing: .01em; text-transform: uppercase; line-height: .92; }
h1, h2, h3 { font-family: "Board", sans-serif !important; font-weight: 800 !important; text-transform: uppercase; letter-spacing: .01em; color: var(--bone) !important; }
h2 { font-size: 2.1rem !important; margin: calc(var(--cell) * 5) 0 calc(var(--cell) * 2) !important; }
h3 { font-size: 1.45rem !important; margin: calc(var(--cell) * 3) 0 var(--cell) !important; }
.muted { color: var(--bone-2); }
.small { font-size: .9rem; }

/* ---- the signature move: a number slotting in like a plate --------- */
.flip { display: inline-block; transform-origin: 50% 0; }
@media (prefers-reduced-motion: no-preference) {
  .flip { animation: slot .75s var(--ease) both; animation-delay: calc(var(--d, 0) * 70ms); }
  .rise { animation: rise .8s var(--ease) both; animation-delay: calc(var(--d, 0) * 60ms); }
}
@keyframes slot {
  0%   { transform: perspective(500px) rotateX(-95deg); opacity: .25; filter: brightness(1.8); }
  70%  { transform: perspective(500px) rotateX(8deg); opacity: 1; }
  100% { transform: none; opacity: 1; filter: none; }
}
@keyframes rise { from { transform: translateY(14px); opacity: .35; } to { transform: none; opacity: 1; } }

/* ---- top board: wordmark + step rail ------------------------------- */
.topboard { display: flex; align-items: stretch; justify-content: space-between; gap: calc(var(--cell) * 3);
  background: var(--plate); padding: calc(var(--cell) * 2) calc(var(--cell) * 3); margin-bottom: calc(var(--cell) * 5); }
.wordmark { display: flex; align-items: center; gap: calc(var(--cell) * 2); }
.wordmark .name { font-size: 2.15rem; color: var(--bone); }
.wordmark .name b { color: var(--bulb); font-weight: 800; }
.bulbs { display: flex; gap: 6px; }
.bulbs i { width: 9px; height: 9px; border-radius: 50%; background: #2B3A31; display: block; }
.bulbs.live i { background: var(--bulb); }
@media (prefers-reduced-motion: no-preference) {
  .bulbs.live i { animation: chase 1.2s steps(1) infinite; animation-delay: calc(var(--i) * 200ms); }
}
@keyframes chase { 0%, 100% { background: var(--bulb); } 50% { background: #3A3A22; } }
.steps { display: flex; gap: var(--cell); }
.step { display: flex; align-items: center; gap: var(--cell); padding: 0 calc(var(--cell) * 2); height: 48px;
  font-family: "Board", sans-serif; font-weight: 700; font-size: 1.15rem; text-transform: uppercase; letter-spacing: .03em;
  color: var(--bone-3); box-shadow: inset 0 0 0 1px var(--line); }
.step .n { font-weight: 800; font-size: 1.4rem; }
.step.done { background: var(--bone); color: var(--plate); box-shadow: none; }
.step.now { color: var(--bone); box-shadow: inset 0 0 0 2px var(--bulb); }
.step.now::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--bulb); }

/* ---- upload slot --------------------------------------------------- */
.lede { font-size: 1.15rem; color: var(--bone-2); max-width: 62ch; margin: 0 0 calc(var(--cell) * 3); }
.headline { font-size: clamp(3rem, 6vw, 5.4rem); color: var(--bone); margin: 0 0 calc(var(--cell) * 2); }
.headline em { font-style: normal; color: var(--bulb); }
[data-testid="stFileUploaderDropzone"] {
  background: var(--board-2) !important; border: 2px dashed rgba(239,237,228,.35) !important; border-radius: 0 !important;
  min-height: 176px; transition: background .3s var(--ease), border-color .3s var(--ease);
}
[data-testid="stFileUploaderDropzone"]:hover { background: var(--board-3) !important; border-color: var(--bulb) !important; }
[data-testid="stFileUploaderDropzone"] button { border-radius: 0 !important; background: var(--plate) !important; color: var(--bone) !important;
  border: 0 !important; min-height: 44px; padding: 0 18px !important; font-family: "Work", sans-serif; font-weight: 600; }
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--bulb) !important; color: var(--plate) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] span, [data-testid="stFileUploaderDropzoneInstructions"] small {
  font-family: "Work", sans-serif !important; color: var(--bone-2) !important; font-size: .95rem !important; text-transform: none; }
[data-testid="stFileChipName"] { color: var(--bone); font-weight: 600; }
[data-testid="stFileUploader"] label p { color: var(--bone-2); }
.measures { display: flex; flex-wrap: wrap; gap: var(--cell); margin-top: calc(var(--cell) * 3); }
.measures span { padding: 6px 12px; background: var(--board-2); color: var(--bone-2); font-size: .95rem; }

/* ---- buttons ------------------------------------------------------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 0 !important; font-family: "Board", sans-serif !important; font-weight: 800 !important;
  text-transform: uppercase; letter-spacing: .04em; font-size: 1.15rem !important; min-height: 48px; padding: 0 calc(var(--cell) * 3) !important;
  transition: transform .2s var(--ease), background .2s var(--ease), color .2s var(--ease);
}
.stApp .stButton button p, .stApp .stDownloadButton button p, .stApp [data-testid="stFormSubmitButton"] button p,
.stApp button [data-testid="stMarkdownContainer"] p {
  font-family: "Board", sans-serif !important; font-weight: 800 !important; font-size: 1.15rem !important;
  letter-spacing: .04em; text-transform: uppercase; line-height: 1; }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--bulb) !important; color: var(--plate) !important; border: 0 !important;
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover { background: #FFD756 !important; transform: translateY(-1px); }
[data-testid="stBaseButton-primary"]:active, [data-testid="stBaseButton-primaryFormSubmit"]:active { transform: translateY(1px); }
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {
  background: transparent !important; color: var(--bone) !important; border: 0 !important; box-shadow: inset 0 0 0 1px rgba(239,237,228,.35);
}
[data-testid="stBaseButton-secondary"]:hover { box-shadow: inset 0 0 0 2px var(--bone); }
button:disabled { opacity: .4 !important; transform: none !important; }

/* ---- inputs -------------------------------------------------------- */
[data-testid="stTextInput"] input {
  background: var(--plate) !important; color: var(--bone) !important; border-radius: 0 !important;
  font-family: "Work", sans-serif; font-weight: 500; font-size: 1rem; height: 40px;
}
[data-testid="stTextInput"] input::placeholder { color: var(--bone-3); opacity: 1; }
[data-testid="stTextInput"] > div > div { border-radius: 0 !important; border: 1px solid var(--line) !important; background: var(--plate) !important; }
[data-testid="stTextInput"] > div > div:focus-within { border-color: var(--bulb) !important; }

/* pills / segmented control */
[data-testid="stPills"] button, [data-testid="stButtonGroup"] button {
  border-radius: 0 !important; background: var(--board-2) !important; color: var(--bone) !important; border: 0 !important;
  box-shadow: inset 0 0 0 1px var(--line); font-family: "Work", sans-serif; font-weight: 600;
  transition: background .2s var(--ease), box-shadow .2s var(--ease);
}
[data-testid="stPills"] button:hover, [data-testid="stButtonGroup"] button:hover { background: var(--board-3) !important; }
[data-testid="stPills"] button[aria-checked="true"], [data-testid="stPills"] button[kind*="Active"],
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind*="Active"] {
  background: var(--bone) !important; color: var(--plate) !important; box-shadow: none;
}

/* forms and containers: flat, no chrome */
[data-testid="stForm"] { border: 0 !important; padding: 0 !important; background: transparent !important; }
[data-testid="stVideo"] { background: var(--plate); }
video { display: block; background: var(--plate); }

/* ---- processing ---------------------------------------------------- */
/* While the pipeline blocks the script, Streamlit leaves the previous
   view's elements on screen (stale) until the run ends. Hide them only
   while the processing board is up (its bulbs are lit). */
.stApp:has(.bulbs.live) [data-stale="true"] { display: none !important; }
.pitchbox { background: var(--board-2); padding: calc(var(--cell) * 3) calc(var(--cell) * 3) calc(var(--cell) * 2); }
.pitchbox img { width: 100%; height: auto; display: block; }
.quips { position: relative; height: 1.6em; margin-top: calc(var(--cell) * 2); font-size: 1.15rem; color: var(--bone-2); }
.quips span { position: absolute; left: 0; top: 0; opacity: 0; }
.quips span:first-child { opacity: 1; }
@media (prefers-reduced-motion: no-preference) {
  .quips span { animation: quip 18s linear infinite; animation-delay: calc(var(--i) * 3s); }
  .quips span:first-child { opacity: 0; }
}
@keyframes quip { 0% { opacity: 0; transform: translateY(6px); } 2% { opacity: 1; transform: none; }
  15% { opacity: 1; } 17% { opacity: 0; transform: translateY(-6px); } 100% { opacity: 0; } }
.progress-head { display: flex; align-items: flex-end; justify-content: space-between; gap: calc(var(--cell) * 2); }
.bigpct { font-family: "Board", sans-serif; font-weight: 800; font-size: 6rem; line-height: .85; color: var(--bone); }
.bigpct small { font-size: 2.6rem; color: var(--bone-2); margin-left: 4px; }
.stage-now { font-family: "Board", sans-serif; font-weight: 700; font-size: 1.6rem; text-transform: uppercase; color: var(--bulb); }
.stage-rail { display: grid; grid-template-columns: repeat(6, 1fr); gap: var(--cell); margin-top: calc(var(--cell) * 3); }
.stage { height: 64px; padding: 10px 12px; display: flex; flex-direction: column; justify-content: space-between;
  box-shadow: inset 0 0 0 1px var(--line); color: var(--bone-3); }
.stage .t { font-family: "Board", sans-serif; font-weight: 700; font-size: 1.02rem; text-transform: uppercase; letter-spacing: .02em;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stage .p { font-size: .85rem; }
.stage.done { background: var(--bone); color: var(--plate); box-shadow: none; }
.stage.now { box-shadow: inset 0 0 0 2px var(--bulb); color: var(--bone); position: relative; overflow: hidden; }
.stage.now .bar { position: absolute; left: 0; bottom: 0; height: 4px; background: var(--bulb); width: var(--w); transition: width .4s var(--ease); }
.elapsed { margin-top: calc(var(--cell) * 2); color: var(--bone-3); font-size: .95rem; }


/* ---- results: board column ---------------------------------------- */
.teamrow { display: grid; grid-template-columns: 1fr 1fr; gap: var(--cell); }
.teamplate { background: var(--plate); padding: 14px 16px 16px; position: relative; }
.teamplate::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 6px; background: var(--team); }
.teamplate .tn { font-family: "Board", sans-serif; font-weight: 700; font-size: 1.25rem; text-transform: uppercase; color: var(--bone-2); margin-top: 4px; }
.teamplate .poss { font-family: "Board", sans-serif; font-weight: 800; font-size: 4.6rem; line-height: .9; color: var(--bone); }
.teamplate .poss small { font-size: 2rem; color: var(--bone-2); }
.split { display: flex; height: 8px; margin: var(--cell) 0 calc(var(--cell) * 2); }
.split i { display: block; height: 100%; }
@media (prefers-reduced-motion: no-preference) { .split i { animation: grow 1.1s var(--ease) both; transform-origin: left; } }
@keyframes grow { from { transform: scaleX(0); } to { transform: none; } }
.counters { display: grid; grid-template-columns: 1.4fr 1fr 1fr; gap: 2px var(--cell); align-items: center; }
.counters .h { font-size: .85rem; color: var(--bone-3); text-transform: uppercase; letter-spacing: .08em; padding-bottom: 4px; }
.counters .lbl { font-family: "Board", sans-serif; font-weight: 700; font-size: 1.3rem; text-transform: uppercase; color: var(--bone-2); }
.counters .num { background: var(--plate); text-align: center; font-family: "Board", sans-serif; font-weight: 800; font-size: 2.3rem; line-height: 1; padding: 8px 0 6px; color: var(--bone); }
.note { margin-top: calc(var(--cell) * 2); font-size: .92rem; color: var(--bone-2); max-width: 60ch; }
.note b { color: var(--bone); font-weight: 600; }
.warn { box-shadow: inset 0 0 0 1px rgba(242,194,48,.55); padding: 10px 14px; color: var(--bone); background: rgba(242,194,48,.06); }

/* ---- roster plates ------------------------------------------------- */
.pp { background: var(--plate); position: relative; overflow: hidden; }
.pp::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 5px; background: var(--team); z-index: 1; }
.pp img { display: block; width: 100%; aspect-ratio: 4 / 5; object-fit: cover; filter: saturate(.95); transition: transform .6s var(--ease); }
.pp:hover img { transform: scale(1.06); }
.pp .photo { position: relative; overflow: hidden; }
.pp .id { position: absolute; left: 0; bottom: 0; background: var(--plate); color: var(--bone); padding: 5px 10px 3px;
  font-family: "Board", sans-serif; font-weight: 800; font-size: 1.6rem; line-height: 1; }
.pp .meta { padding: 8px 10px 10px; display: flex; flex-direction: column; gap: 2px; }
.pp .meta .who { font-family: "Board", sans-serif; font-weight: 700; font-size: 1.05rem; text-transform: uppercase; color: var(--bone); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pp .meta .spd { font-size: .85rem; color: var(--bone-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pp .meta .spd b { color: var(--bone); font-weight: 600; }

/* tabs as board lettering (Streamlit 1.69: [data-testid=stTab] in [role=tablist]) */
[data-testid="stTabs"] [role="tablist"] { gap: calc(var(--cell) * 4) !important; border-bottom: 1px solid var(--line); }
.stApp [data-testid="stTab"] { padding: 0 0 12px !important; background: transparent !important; transition: box-shadow .3s var(--ease); }
.stApp [data-testid="stTab"] p { font-family: "Board", sans-serif !important; font-weight: 800 !important; font-size: 1.55rem !important;
  text-transform: uppercase; letter-spacing: .02em; color: var(--bone-3) !important; transition: color .25s var(--ease); }
.stApp [data-testid="stTab"][aria-selected="true"] { box-shadow: inset 0 -3px 0 var(--bulb); }
.stApp [data-testid="stTab"][aria-selected="true"] p, .stApp [data-testid="stTab"]:hover p { color: var(--bone) !important; }

/* event chips (Streamlit 1.69: button[role=radio] in a scrolling radiogroup): wrap them */
[data-testid="stButtonGroup"] [role="radiogroup"] { flex-wrap: wrap !important; overflow: visible !important; gap: var(--cell) !important; }
.stApp [data-testid="stButtonGroup"] button p {
  font-family: "Work", sans-serif !important; font-weight: 600 !important; font-size: .95rem !important;
  text-transform: none !important; letter-spacing: 0 !important; }
[data-testid="stButtonGroup"] button[role="radio"] { border-radius: 0 !important; background: var(--board-2) !important; border: 0 !important;
  box-shadow: inset 0 0 0 1px var(--line); color: var(--bone) !important; transition: background .2s var(--ease); }
[data-testid="stButtonGroup"] button[role="radio"]:hover { background: var(--board-3) !important; }
[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] { background: var(--bulb) !important; box-shadow: none; }
.stApp [data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] p { color: var(--plate) !important; }
[data-testid="stWidgetLabel"] p { color: var(--bone-2) !important; font-family: "Work", sans-serif !important; }
.rostergap { height: calc(var(--cell) * 2); }
/* Pin the pitch */
.pinstep { background: var(--plate); padding: calc(var(--cell) * 2) calc(var(--cell) * 3); margin-bottom: calc(var(--cell) * 2);
  display: grid; grid-template-columns: 1fr auto; align-items: end; column-gap: calc(var(--cell) * 2); }
.pinstep .muted { grid-column: 1; }
.pinstep .stage-now { grid-column: 1; font-size: 1.35rem; line-height: 1.1; }
.pincount { grid-column: 2; grid-row: 1 / span 2; font-family: "Board", sans-serif; font-weight: 800; font-size: 3.4rem; line-height: .85; color: var(--bone); }
.pincount small { font-size: 1.1rem; color: var(--bone-3); font-weight: 700; }
.pinlist { margin: calc(var(--cell) * 2) 0; }
.pinlist span b { color: var(--bulb); font-family: "Board", sans-serif; margin-right: 4px; }
iframe[title="streamlit_image_coordinates.streamlit_image_coordinates"] { display: block; }

@media (max-width: 760px) {
  .block-container { padding: calc(var(--cell) * 2) calc(var(--cell) * 2) calc(var(--cell) * 8) !important; }
  .topboard { flex-direction: column; gap: calc(var(--cell) * 2); }
  .steps { overflow-x: auto; }
  .stage-rail { grid-template-columns: repeat(3, 1fr); }
  .bigpct { font-size: 4.2rem; }
  .teamplate .poss { font-size: 3.4rem; }
}
"""
