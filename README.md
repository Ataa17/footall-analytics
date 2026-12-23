# footall-analytics

Turn a short wide-angle football clip into an annotated video and a few
honest statistics, locally on a laptop GPU (built and measured on an NVIDIA
RTX 2050, 4 GB, Windows).

On the video: a team-coloured ellipse under every player with their ID (or
the name you give them) and speed, a ball marker, a live stats bar
(possession, passes, interceptions) and a minimap of player positions. A web
app lets you upload a clip, pin the pitch (automatic, or 4 clicks), watch it
being processed, name players and re-draw.

> **Status:** all six milestones of [`docs/PLAN.md`](docs/PLAN.md) have been
> worked through. The table below says which pass, which fall short, and
> which rest on estimated labels. Nothing here is estimated unless it says so.
> A full technical report is in [`docs/report/report.pdf`](docs/report/report.pdf);
> it describes the pipeline before the speed work and detector switch below.

## Quick start (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1     # venv, CUDA PyTorch, deps, FFmpeg/NVENC check
.\.venv\Scripts\python.exe tools\get_pnlcalib.py         # optional: automatic pitch pin (~530 MB, asks first)
powershell -ExecutionPolicy Bypass -File .\run_app.ps1   # web app on http://localhost:8501
```

Command line, no UI:

```powershell
.\.venv\Scripts\python.exe analyze.py data\match.mp4
# -> outputs\match_annotated.mp4 and outputs\match_stats.json
.\.venv\Scripts\python.exe tools\calibrate.py data\match.mp4   # optional: pin the pitch by hand
```

Requirements: an NVIDIA GPU with CUDA (there is no CPU fallback, by design),
Python 3.12 (3.14 has no CUDA PyTorch wheels), and FFmpeg with NVENC
(`winget install Gyan.FFmpeg`).

The detector weights (`models/player_detector.pt`) are not in the repo. On a
fresh clone, train them with `notebooks/train_player_detector.ipynb`, or
switch `detect` in `config.yaml` to the stock YOLO11m settings given in its
comments (downloaded automatically by Ultralytics).

## How it works

Three cached stages; each reruns only when its settings in
[`config.yaml`](config.yaml) or its input change.

| Stage | What | Where |
|---|---|---|
| 1 · GPU | Players and ball (YOLO11n fine-tuned on football, 1280 px, FP16; stock YOLO11m in `config.yaml` comments) | `src/detect.py` |
| 1 · GPU | Automatic pitch pin: PnLCalib on one frame every 4 s (alone on the GPU, after YOLO) | `src/autopin.py` |
| 2 · CPU | Camera motion frame to frame + white pitch-line masks (thread pool, at the same time as the pin and the ball path) | `src/camera.py` |
| 2 · CPU | Ball path: one consistent chain through all candidates, short gaps filled, long gaps left *unknown* | `src/ball.py` |
| 2 · CPU | BoT-SORT tracking; camera motion comes from the camera stage, so the video is not read again | `src/track.py` |
| 2 · CPU | Pitch homography per frame: start from the pin, carry it with the camera motion, snap onto the white lines, re-anchor on PnLCalib frames where it drifts; frames that fail the line check hide their minimap dots | `src/calib.py` |
| 2 · CPU | Teams, goalkeepers, referees from torso colour (k-means, one vote per track); stewards dropped by an off-pitch rule | `src/teams.py` |
| 2 · CPU | Rejoining tracks broken by occlusion into one ID per player | `src/rejoin.py` |
| 2 · CPU | Ball control, possession, passes, interceptions (distances measured on the pitch) | `src/events.py` |
| 2 · CPU | Speed in km/h from pitch positions | `src/speed.py` |
| 3 | Overlays drawn on the original frames, encoded with NVENC | `src/render.py` |

**Pitch pin precedence** (`outputs/<name>/calib.json`): your clicked points
win; `{"mode": "off"}` turns the minimap off; no file means automatic
(PnLCalib). Without PnLCalib installed, the app asks for 4 clicks.

Every threshold lives in `config.yaml`, with times in seconds.

## Results on the development clip

Clip: Manchester City vs Liverpool, 34.5 s, 1080p, 30 fps (the clip itself is
not in the repo). "Claude's labels" means the ground truth was marked by eye
from still frames by Claude Code, not by a person; treat those as estimates.

| Milestone | Test from the plan | Measured | Verdict |
|---|---|---|---|
| 0 Setup | PyTorch sees the RTX 2050; no Claude line in commits | Yes; yes | Pass |
| 1 Players | ≥ 95% of visible players circled, 20 frames | Stock YOLO11m: 326 / 336 = **97.0%** (Claude's count). **Not recounted with the fine-tuned detector now in use** | Pass for YOLO11m; unmeasured for the current detector |
| 2 Teams | ≥ 95% of tracks on the right team, no flicker | Stock YOLO11m: 63 / 65 = **96.9%**. Current detector: about **7–9 of 65 tracks wrong (86–89%)** by eye on the team sheet: 6 "goalkeepers" instead of 2, a City player called referee, the Liverpool keeper called "other" | **Fails with the current detector** |
| 3 Minimap | Known pitch points within 2 m on average | Current pipeline, the maintainer's 4-click pin (frame 540): **0.47 m** mean, 1.75 m max, minimap valid in 99.9% of frames. Automatic pin (previous detector): 0.45 m. 15 points in 4 frames, Claude's labels | Pass on Claude's labels; **labels marked by a person still to come** |
| 4 Ball | Ball correct in ≥ 80% of frames where visible | Current detector: 14 / 19 = **74%**; stock YOLO11m: 15 / 19 = 79% (Claude's labels) | Short |
| 5 Events | Compared with a hand count; precision and recall reported | Maintainer's hand count: passes 7 / 2, interceptions 1 / 1. Pipeline: **7 / 2 and 1 / 1**, with both detectors (after raising `events.max_ball_missing_seconds` from 1.0 to 1.5 s: the current detector loses the ball for 1.07 s during one interception). The hand count has no times, so this compares totals per team, not event by event | Counts match; per-event precision/recall needs timed labels |
| 6 Finish | 30 s clip in ≤ 60 s, or the README states the real figure | See *Speed* below | Real figure stated |

Current output on the clip (fine-tuned detector): possession 86.7% / 13.3%,
passes 7 / 2, interceptions 1 / 1 (Man City / Liverpool); 65 raw tracks
rejoined into 36 player IDs (31 with stock YOLO11m; about 25 real players).

### Speed

Measured end-to-end on the RTX 2050, no caches, 34.5 s clip, laptop on
battery: **153.7 s**. Detect 50.6 s; then side by side: automatic pin,
camera motion (29.2 s) and ball path (6.7 s), 41.0 s together; track 4.8 s,
pitch calibration 23.2 s, teams 6.6 s, render 26.5 s; rejoin and events about
1 s. Still misses the plan's 60 s goal for a 30 s clip. Reruns reuse the
cached stages: re-drawing with new player names took 26.0 s.

Before the speed work it was 265.5 s (stock YOLO11m, everything one after
another). What changed, each measured on its own:

| Change | Before | After | Effect on results |
|---|---|---|---|
| Camera stage on a thread pool, two decoding passes instead of every frame in memory (it needed 3.3 GB and took 988 s when the laptop ran short of RAM) | 57.1 s | 21–29 s | Identical output |
| Pin, camera motion and ball path at the same time | one after another | 41.0 s for all three | None |
| Tracking reuses the camera stage's motion instead of its own optical flow | 31–36 s | 5–12 s | 33 vs 32 player IDs in a like-for-like test (stock detector) |
| Own robust Levenberg–Marquardt for the line snap instead of SciPy's `least_squares` | 36–48 s | 19–28 s | Minimap 0.45 vs 0.47 m (clicked pin), 0.45 vs 0.44 m (automatic) |
| PnLCalib every 4 s instead of 2 s | 18 frames | 9 frames | Same minimap on this clip; half as many re-anchor candidates |
| Fine-tuned YOLO11n instead of YOLO11m | 70.2 s | 50.6 s | Ball 74% vs 79%, team labels worse, 36 vs 31 IDs (see table above) |

Tried and dropped: GPU video decoding (FFmpeg NVDEC, 17.7 s vs 6.1 s for
OpenCV on the CPU) and running the camera stage in its own process (no
measurable gain). This OpenCV build has no CUDA, and the snap solver's
problems are too small for the GPU.

### Things that were tried and not kept

| Tried | Measured | Decision |
|---|---|---|
| Pitch-landmark model trained on Kaggle (YOLO11m-pose, 222 images, pose mAP50 0.558) | **6.9 m** mean error; keypoints 40–600 px off at 0.97+ confidence | Off (`pitch.enabled: false`); replaced by pin + tracking |
| Pooling that model's guesses over all frames, or snapping them onto the lines | 18% RANSAC inliers; best fit 31% of lines matched | Rejected |
| Using the fine-tuned detector's goalkeeper / referee classes for roles | Linesmen called "player"; with the goalkeeper class alone still 6 "goalkeepers" | Off (`role_classes: {}`) |

### Known limits (read these)

- **Team labels are worse with the current detector** (about 86–89% of tracks
  right, by eye, against 96.9% with stock YOLO11m): extra "goalkeepers", a
  player called referee. A wrong team turns a pass into an interception. Fix
  one track by hand with `teams.overrides` in `config.yaml`, or go back to
  YOLO11m.
- **The ball** is found in 74% of the checked frames (target 80%); hand-overs
  across a ball gap longer than 1.5 s are not counted as events.
- **Minimap test labels are Claude's.** To measure it properly, click your own:
  `tools\annotate_landmarks.py data\match.mp4`, then `tools\evaluate.py minimap data\match.mp4`
  (the frame the pitch was pinned on is excluded automatically).
- **Event counts match a hand count on one clip only** (totals, not timed
  events), with about 11 events in all. For event-by-event precision and
  recall, write timed labels to `data/match_events_gt.json` (see
  `tools/evaluate.py`) and run `python tools/evaluate.py events data/match.mp4`.
- **Player IDs:** about 25 different players appear but there are 36 IDs, so
  some players still have two. Give those IDs the same name in the app and
  they become one label.
- **PnLCalib alone is not used per frame:** in its trial it gave no answer on 4
  of 108 frames and a broken one on 3; it only starts and re-anchors the tracker.

## Checking the results yourself

```powershell
.\.venv\Scripts\python.exe tools\sample_frames.py data\match.mp4      # 20 check frames
.\.venv\Scripts\python.exe tools\team_sheet.py data\match.mp4         # one crop per track, by team
.\.venv\Scripts\python.exe tools\annotate_landmarks.py data\match.mp4 # click pitch points (minimap test)
.\.venv\Scripts\python.exe tools\evaluate.py minimap|ball|events data\match.mp4
```

## Training the models (Kaggle)

- `notebooks/train_pitch_keypoints.ipynb`: the pitch-landmark model (run; not used, see above).
- `notebooks/train_player_detector.ipynb`: a football detector on SoccerNet
  (run; in use, `models/player_detector.pt`). Weights trained on SoccerNet
  data stay local, so a fresh clone needs this notebook run, or the stock
  YOLO11m settings in `config.yaml`.

## Credits and licences

- Code: [AGPL-3.0](LICENSE). Ultralytics YOLO is AGPL-3.0; models trained with
  it fall under the same licence.
- Automatic pitch pin: [PnLCalib](https://github.com/mguti97/PnLCalib) by
  Marc Gutiérrez-Pérez and Antonio Agudo (code GPL-2.0-or-later, used under
  GPLv3 terms with this AGPL-3.0 project; weights CC BY 4.0). Not bundled:
  `tools/get_pnlcalib.py` fetches it into `third_party/` and `models/pnlcalib/`.
- Pitch keypoint data: [Football pitch keypoints detection](https://www.kaggle.com/datasets/danielmachniak/football-pitch-keypoints-detection)
  by Daniel Machniak on Kaggle (MIT), in the 32-point layout of Roboflow's
  football-field-detection dataset.
- Fonts: Big Shoulders Display and Barlow, SIL Open Font License 1.1
  (`static/fonts/OFL-NOTICE.txt`).
- Broadcast footage is not included and must not be published without permission.
