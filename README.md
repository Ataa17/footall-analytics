# footall-analytics

Give it a short football clip filmed by a normal TV camera. It gives you back the
same clip with every player circled in their team colour, their ID and speed,
the ball marked, a live score bar for possession, passes and interceptions, and
a small map of the pitch showing where everyone is. It runs on your own laptop
(built and measured on an NVIDIA RTX 2050 with 4 GB of memory).

![What the output video shows](docs/screenshot.png)

*A frame of the output video, 8 s into the test clip: team-coloured rings with ID
and speed, the ball marker, the live score bar and the pitch map.*

A web app lets you upload a clip, pin the pitch (automatically or with 4
clicks), watch the progress, then name players and redraw the video.

A full technical report is in [`docs/report/report.pdf`](docs/report/report.pdf).

---

## Run it

### With Docker (any machine with an NVIDIA GPU)

```bash
docker compose build          # once; downloads Python, PyTorch and the other libraries
docker compose up             # web app on http://localhost:8501
docker compose run --rm app python analyze.py data/match.mp4   # command line, no web app
```

You need the NVIDIA driver and Docker with GPU support: Docker Desktop with
WSL 2 on Windows, or the NVIDIA Container Toolkit on Linux. Your clips
(`data/`), the model weights (`models/`), PnLCalib (`third_party/`) and the
results (`outputs/`) stay on your disk. They are mounted into the container,
not copied into the image.

Tested on the RTX 2050 laptop (Docker Desktop, WSL 2): the container sees the
GPU, the NVENC encoder works, the web app answers, and a full run gives the
same passes, interceptions and possession as the Windows install. It's slower
there: detection 87 s, the side-by-side step 108 s and drawing 46–50 s, against
51 s, 41 s and 26 s natively. The image is 10.5 GB, mostly PyTorch and CUDA.

### On Windows, without Docker

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1     # Python env, PyTorch with CUDA, FFmpeg check
.\.venv\Scripts\python.exe tools\get_pnlcalib.py         # optional: automatic pitch pin (~530 MB, asks first)
powershell -ExecutionPolicy Bypass -File .\run_app.ps1   # web app on http://localhost:8501
.\.venv\Scripts\python.exe analyze.py data\match.mp4      # or the command line
```

Results land in `outputs\match_annotated.mp4` and `outputs\match_stats.json`.

**Before the first run:**

- **Detector weights.** `models/player_detector.pt` is not in the repo. Train it
  with `notebooks/train_player_detector.ipynb`, or point `detect` in
  `config.yaml` at a stock YOLO model (settings in the comments there;
  downloaded automatically).
- **A GPU is required.** There is no silent fall-back to the processor: without
  CUDA the tool stops and says why.

---

## How it works

![The pipeline](docs/img/pipeline.png)

The clip goes through six steps. Each step saves its result, so changing one
setting re-runs only the steps after it.

1. **Find people and the ball.** A YOLO neural network looks at every frame and
   draws boxes around players, referees and the ball.
2. **Three jobs at the same time:**
   - **Camera motion (2a).** The TV camera pans and zooms. By following small
     details from frame to frame, the tool measures how the picture moves, and it
     marks the white pitch lines in every frame.
   - **Pin the pitch (2b).** To draw a map, the tool must know where the pitch
     is. PnLCalib, a published neural network, recognises pitch lines and corners
     on a few frames (one every 4 s). You can also click 4 points yourself.
   - **Ball path (2c).** The ball detector also fires on socks, line crossings
     and boots. The tool picks the one path through all those guesses that a real
     ball could follow. Where it can't tell, it says "unknown" instead of
     guessing.
3. **Follow players.** Boxes are linked from frame to frame (BoT-SORT), using the
   camera motion from 2a so a pan doesn't confuse it.
4. **Map to the pitch.** Starting from the pin, the pitch is carried along with
   the camera motion and nudged back onto the white lines whenever it drifts.
   Every frame is checked. If the drawn pitch doesn't sit on the real lines, the
   map hides its dots for that frame instead of showing wrong positions.
5. **Teams, IDs and events.** Shirt colours split players into two teams;
   referees (dark kits) and goalkeepers (odd colours) are handled by rules.
   Broken tracks of one player are joined into one ID. Then come possession,
   passes, interceptions and speed.
6. **Draw the video.** Overlays are drawn on the original frames and encoded on
   the GPU (NVENC).

### The two ideas that matter most

**A pitch map you can trust.** A trained "find the corners" model was tried
first. It was confidently wrong, off by 7 m on average, so it was dropped. The
working approach pins the pitch once, follows the camera, and keeps checking
the result against the white paint. The chart below shows that check for every
frame of the test clip.

![How well the pitch fits the lines](docs/img/pitch_fit.png)

**Passes from who has the ball.** A player "has" the ball when it stays close to
their feet for a moment. When the ball moves from one player to another, it's a
pass if they're team-mates and an interception if they're opponents. Very short
touches, duels and moments when the ball is lost for a long time are not
counted.

![How passes are counted](docs/img/ball_control.png)

---

## Results on the test clip

Clip: Manchester City vs Liverpool, 34.5 s, 1080p, 30 frames per second. The
clip isn't in the repo. Some reference answers were marked by eye by Claude
Code, the AI assistant that wrote most of the code, and not by a person. Those
results are labelled "Claude's labels" and should be treated as estimates.

![Who had the ball, and when](docs/img/timeline.png)

| What | Goal | Result | Verdict |
|---|---|---|---|
| Players found | 95% of visible players | Not counted yet for the current version | Not measured |
| Team colours right | 95% of players | About **86–89%** of tracks (by eye) | **Fails** |
| Pitch map accuracy | within 2 m on average | **0.47 m** (pin by clicks), **0.45 m** (automatic pin); map shown in 99.9% of frames (Claude's labels) | Pass |
| Ball found | 80% of frames | **74%** (Claude's labels) | Short |
| Passes and interceptions | match a hand count | **7 / 2 passes, 1 / 1 interceptions**, same as the maintainer's hand count | Counts match |
| Speed | 30 s clip in 60 s | **153.7 s** for the 34.5 s clip | Real figure stated |

Other numbers from the same run: possession 86.7% / 13.3%; 36 player IDs for
about 25 real players.

### Speed

![Before and after the speed work](docs/img/speedup.png)

A full run with nothing saved from before went from **265.5 s to 153.7 s**.
Redrawing the video after naming players takes 26 s. What changed, each
measured on its own:

| Change | Time | Effect on results |
|---|---|---|
| Camera step uses all processor cores and no longer keeps the whole clip in memory (it once took 988 s when the laptop ran low on RAM) | 57 s → 21–29 s | None (identical output) |
| Pin, camera motion and ball path run at the same time | 3 steps → 41 s together | None |
| Tracking reuses the camera motion instead of measuring it again | 31–36 s → 5–12 s | 33 vs 32 player IDs |
| A small dedicated solver for pitch snapping, instead of a general one | 36–48 s → 19–28 s | Map 0.45 vs 0.47 m |
| PnLCalib every 4 s instead of every 2 s | 18 → 9 frames | Same map on this clip |
| A lighter detection model, trained for football | 70 s → 51 s | Chosen for speed; see the report |

Tried and dropped: decoding the video on the GPU (17.7 s against 6.1 s on the
processor), and running the camera step in a separate process (no gain).

---

## Limits (read these)

- **Team colours are not always right.** About 7–9 of 65 tracks are wrong: extra
  "goalkeepers", and one City player called referee. A wrong team turns a pass
  into an interception. Fix a single track with `teams.overrides` in
  `config.yaml`.
- **The ball** is found in 74% of the checked frames. A hand-over across a gap of
  more than 1.5 s without the ball isn't counted.
- **The checks use Claude's labels.** To check the map yourself, click your own
  points with `tools\annotate_landmarks.py data\match.mp4`, then run
  `tools\evaluate.py minimap data\match.mp4`.
- **One clip only.** Pass counts match the hand count on one 34.5 s clip (about
  11 events), by total and not event by event. Other stadiums, camera angles and
  clips with cuts are untested.
- **Player IDs:** about 25 players but 36 IDs. Give two IDs the same name in the
  app and they become one label.

## What's next

- **Faster:** a TensorRT build of the detector, PnLCalib at half precision, and
  drawing frames in parallel.
- **Better team colours:** a different shirt crop, or a detector better trained
  on goalkeepers and referees.
- **Ball and events:** a detector trained for the ball at high resolution. Events
  detected from touches, meaning sudden changes in the ball's speed, rather than
  closeness to the feet, with high balls flagged. Possession decided over the
  whole clip at once.
- **Fewer broken IDs:** recognising players by appearance or shirt number, not only
  by movement.
- **Proper test labels:** pitch points, ball positions and timed events marked by a
  person, on more than one clip.

---

## Check the results yourself

```powershell
.\.venv\Scripts\python.exe tools\sample_frames.py data\match.mp4      # 20 frames to look at
.\.venv\Scripts\python.exe tools\team_sheet.py data\match.mp4         # one picture per player, by team
.\.venv\Scripts\python.exe tools\annotate_landmarks.py data\match.mp4 # click pitch points
.\.venv\Scripts\python.exe tools\evaluate.py minimap|ball|events data\match.mp4
.\.venv\Scripts\python.exe docs\img\make_figures.py                   # rebuild the pictures above
```

Every setting lives in [`config.yaml`](config.yaml), with times in seconds.
Pitch pin rules (`outputs/<name>/calib.json`): your clicked points win;
`{"mode": "off"}` turns the map off; no file means automatic (PnLCalib).

## Training the models (Kaggle)

- `notebooks/train_player_detector.ipynb`: the football detector in use
  (`models/player_detector.pt`), trained on SoccerNet. The weights stay local.
- `notebooks/train_pitch_keypoints.ipynb`: the pitch-corner model that was tried
  and dropped (7 m error).

## Credits and licences

- Code: [AGPL-3.0](LICENSE). Ultralytics YOLO is AGPL-3.0; models trained with
  it fall under the same licence.
- Automatic pitch pin: [PnLCalib](https://github.com/mguti97/PnLCalib) by
  Marc Gutiérrez-Pérez and Antonio Agudo (code GPL-2.0-or-later, used under
  GPLv3 terms with this AGPL-3.0 project; weights CC BY 4.0). Not bundled:
  `tools/get_pnlcalib.py` fetches it into `third_party/` and `models/pnlcalib/`.
- Pitch keypoint data: [Football pitch keypoints detection](https://www.kaggle.com/datasets/danielmachniak/football-pitch-keypoints-detection)
  by Daniel Machniak on Kaggle (MIT).
- Fonts: Big Shoulders Display and Barlow, SIL Open Font License 1.1
  (`static/fonts/OFL-NOTICE.txt`).
- The test clip is not included. The one still frame in `docs/screenshot.png`
  is shown to illustrate the output; the broadcast belongs to its rights holders.
