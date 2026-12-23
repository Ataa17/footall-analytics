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
> A full technical report is in [`docs/report/report.pdf`](docs/report/report.pdf).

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

## How it works

Three cached stages; each reruns only when its settings in
[`config.yaml`](config.yaml) or its input change.

| Stage | What | Where |
|---|---|---|
| 1 · GPU | Players and ball (Ultralytics YOLO11m, COCO classes, 1280 px, FP16) | `src/detect.py` |
| 1 · GPU | Automatic pitch pin: PnLCalib on one frame every 2 s (run alone, after YOLO) | `src/autopin.py` |
| 2 · CPU | BoT-SORT tracking with camera-motion compensation | `src/track.py` |
| 2 · CPU | Ball path: one consistent chain through all candidates, short gaps filled, long gaps left *unknown* | `src/ball.py` |
| 2 · CPU | Camera motion frame to frame + white pitch-line masks | `src/camera.py` |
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
| 1 Players | ≥ 95% of visible players circled, 20 frames | 326 / 336 = **97.0%** (Claude's count); 7 of 20 frames individually below 95% | Pass on the aggregate reading |
| 2 Teams | ≥ 95% of tracks on the right team, no flicker | 63 / 65 = **96.9%** of tracks; one label per track | Pass |
| 3 Minimap | Known pitch points within 2 m on average | Automatic pin: **0.44 m** mean, 1.44 m max; your 4-click pin (frame 540): **0.47 m** mean, 1.57 m max. 15 points in 4 frames, Claude's labels; minimap valid in 100% / 99.6% of frames | Pass on Claude's labels; **your own labels still to come** |
| 4 Ball | Ball correct in ≥ 80% of frames where visible | 15 / 19 = **79%** (Claude's labels); every drawn ball within 4.5 px, all 4 misses shown as *unknown* | Just short |
| 5 Events | Compared with a hand count; precision and recall reported | Precision checked frame by frame on the first version (6 / 8, two duels wrongly counted as events; fixed). **Recall not measured: no hand count yet.** | Incomplete |
| 6 Finish | 30 s clip in ≤ 60 s, or the README states the real figure | See *Speed* below | Real figure stated |

Current output on the clip: possession 88.1% / 11.9%, passes 7 / 2,
interceptions 1 / 1 (Man City / Liverpool); 65 raw tracks rejoined into 31
player IDs; speeds median 8.3 km/h, 90th percentile 18.3, maximum 36.8.

### Speed

Measured end-to-end on the RTX 2050, no caches, 34.5 s clip: **265.5 s**
(detect 70.2 s, automatic pin 33.0 s, track 31.3 s, ball 2.9 s, camera motion
57.1 s, pitch calibration 37.8 s, teams 5.9 s, render 26.4 s; rejoin and
events about 1 s). That misses the plan's 60 s goal for a 30 s clip. Reruns
reuse the cached stages: re-drawing with new player names takes about 30 s,
re-pinning the pitch about 70 s.

### Things that were tried and not kept

| Tried | Measured | Decision |
|---|---|---|
| Pitch-landmark model trained on Kaggle (YOLO11m-pose, 222 images, pose mAP50 0.558) | **6.9 m** mean error; keypoints 40–600 px off at 0.97+ confidence | Off (`pitch.enabled: false`); replaced by pin + tracking |
| Pooling that model's guesses over all frames, or snapping them onto the lines | 18% RANSAC inliers; best fit 31% of lines matched | Rejected |
| Football detector fine-tuned on Kaggle (YOLO11n, 1280 px, player / goalkeeper / referee / ball; val. mAP50 0.979 / 0.955 / 0.969 / 0.404) | Detect 47 s vs 74 s and fewer false boxes, but ball 14 / 19 vs 15 / 19, team labels about 94% vs 96.9%, 36–38 player IDs vs 31 | Not adopted; supported in config (`detect` comments) |

### Known limits (read these)

- **Minimap test labels are Claude's.** To measure it properly, click your own:
  `tools\annotate_landmarks.py data\match.mp4`, then `tools\evaluate.py minimap data\match.mp4`
  (the frame the pitch was pinned on is excluded automatically).
- **Pass counts are not validated.** Without a hand count, missed passes are
  unknown. To check: write `data/match_events_gt.json` (see `tools/evaluate.py`)
  and run `python tools/evaluate.py events data/match.mp4`.
- **Player IDs:** about 25 different players appear but there are 31 IDs, so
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
  (run; tested, not adopted). Weights trained on SoccerNet data stay local.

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
