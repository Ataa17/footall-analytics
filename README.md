# footall-analytics

Turn a short wide-angle football clip into an annotated video and a few
honest statistics, locally on a laptop GPU (built and measured on an NVIDIA
RTX 2050, 4 GB, Windows).

On the video: a team-coloured ellipse under every player with their ID (or
the name you give them) and speed, a ball marker, and a live stats bar
(possession, passes, interceptions, tackles). A web app lets you upload a
clip, watch it being processed, name players and re-draw.

> **Status:** all six milestones of [`docs/PLAN.md`](docs/PLAN.md) have been
> attempted. Three pass their tests, two fall short or depend on estimates,
> and the minimap is switched off because its model failed its test. The
> table below says which is which. Nothing here is estimated unless it says so.

## Quick start (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1     # venv, CUDA PyTorch, deps, FFmpeg/NVENC check
powershell -ExecutionPolicy Bypass -File .\run_app.ps1   # web app on http://localhost:8501
```

Command line, no UI:

```powershell
.\.venv\Scripts\python.exe analyze.py data\match.mp4
# -> outputs\match_annotated.mp4 and outputs\match_stats.json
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
| 1 · GPU | Pitch landmarks (YOLO11m-pose, 32 points; **off by default**, see below) | `src/pitch.py` |
| 2 · CPU | BoT-SORT tracking with camera-motion compensation | `src/track.py` |
| 2 · CPU | Ball path: one consistent chain through all candidates, short gaps filled, long gaps left *unknown* | `src/ball.py` |
| 2 · CPU | Teams, goalkeepers, referees from torso colour (k-means, one vote per track) | `src/teams.py` |
| 2 · CPU | Rejoining tracks broken by occlusion into one ID per player | `src/rejoin.py` |
| 2 · CPU | Ball control, possession, passes, interceptions, tackles | `src/events.py` |
| 2 · CPU | Speed (metric with the pitch model; approximate from player height without it) | `src/speed.py` |
| 3 | Overlays drawn on the original frames, encoded with NVENC | `src/render.py` |

Every threshold lives in `config.yaml`, with times in seconds.

## Results on the development clip

Clip: Manchester City vs Liverpool, 34.5 s, 1080p, 30 fps (the clip itself is
not in the repo). "Claude's labels" means the ground truth was marked by eye
from still frames by Claude Code, not by a person; treat those as estimates.

| Milestone | Test from the plan | Measured | Verdict |
|---|---|---|---|
| 0 Setup | PyTorch sees the RTX 2050; no Claude line in commits | Yes; yes | Pass |
| 1 Players | ≥ 95% of visible players circled, 20 frames | 326 / 336 = **97.0%** (Claude's count); 7 of 20 frames individually below 95% | Pass on the aggregate reading |
| 2 Teams | ≥ 95% of tracks on the right team, no flicker | 63 / 65 = **96.9%** of tracks (2 stewards wrong); one label per track | Pass |
| 3 Minimap | Known pitch points within 2 m on average, 20 frames | **6.9 m** mean on 20 points in 5 frames (Claude's labels) | **Fail**; minimap disabled |
| 4 Ball | Ball correct in ≥ 80% of frames where visible | 15 / 19 = **79%** (Claude's labels); every drawn ball within 4.5 px, all 4 misses shown as *unknown* | Just short |
| 5 Events | Compared with a hand count; precision and recall reported | Precision checked frame by frame on the first version (6 / 8, two duels counted as tackles; fixed). **Recall not measured: no hand count yet.** | Incomplete |
| 6 Finish | 30 s clip in ≤ 60 s, or the README states the real figure | See *Speed* below | Real figure stated |

### Speed

Measured end-to-end on the RTX 2050, no caches, 34.5 s clip:
**153.7 s** (detect 74.3 s, track 42.6 s, teams 6.4 s, render 26.0 s; ball,
rejoin and events about 4.5 s together). That misses the plan's 60 s goal for a 30 s clip. Reruns
after a setting change reuse the cached stages: re-drawing with new player
names takes about 30 s.

### Known limits (read these)

- **Minimap off.** The pitch-landmark model trained on Kaggle (222 images,
  MIT-licensed dataset, pose mAP50 0.558) put landmarks 40-600 px from the
  real markings, with 0.97+ confidence, so its errors cannot be filtered out.
  Per the plan, an unreliable minimap is hidden rather than drawn wrong.
  `config.yaml` -> `pitch.enabled` turns it back on for a better model.
- **Speeds are approximate (`~`).** Without the pitch model, metres come from
  each player's on-screen height; motion towards or away from the camera is
  corrected by an *assumed* factor (`speed.approx_depth_factor`).
- **Pass counts are not validated.** 7 City and 2 Liverpool passes are what
  the rules produce; without a hand count, missed passes are unknown. To check:
  write `data/match_events_gt.json` (see `tools/evaluate.py`) and run
  `python tools/evaluate.py events data/match.mp4`.
- **Player IDs:** rejoining cut 53 IDs to 33 (24 joins, each checked by eye);
  about 25 different players appear, so some players still have two IDs.
  Give those IDs the same name in the app and they become one label.
- **Stadium stewards** in yellow bibs can be labelled as players (their
  off-pitch filter needs the minimap).

## Checking the results yourself

```powershell
.\.venv\Scripts\python.exe tools\sample_frames.py data\match.mp4      # 20 check frames
.\.venv\Scripts\python.exe tools\team_sheet.py data\match.mp4         # one crop per track, by team
.\.venv\Scripts\python.exe tools\annotate_landmarks.py data\match.mp4 # click pitch points (minimap test)
.\.venv\Scripts\python.exe tools\evaluate.py minimap|ball|events data\match.mp4
```

## Training the models (Kaggle)

- `notebooks/train_pitch_keypoints.ipynb`: the pitch-landmark model (run).
- `notebooks/train_player_detector.ipynb`: a football player detector on
  SoccerNet (not run; needs the SoccerNet NDA and a terms check).

## Credits and licences

- Code: [AGPL-3.0](LICENSE). Ultralytics YOLO is AGPL-3.0; models trained with
  it fall under the same licence.
- Pitch keypoint data: [Football pitch keypoints detection](https://www.kaggle.com/datasets/danielmachniak/football-pitch-keypoints-detection)
  by Daniel Machniak on Kaggle (MIT), in the 32-point layout of Roboflow's
  football-field-detection dataset.
- Fonts: Big Shoulders Display and Barlow, SIL Open Font License 1.1
  (`static/fonts/OFL-NOTICE.txt`).
- Broadcast footage is not included and must not be published without permission.
