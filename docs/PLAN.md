# Football video analytics: build plan

Dec 22, 2026 · @amineataa

The tool takes a wide-angle broadcast clip and exports an annotated MP4 with team-coloured player circles, the ball, a minimap, possession, passes and interceptions. It runs locally on a Windows PC with an RTX 2050, and I build it with Claude Code.

## Scope of version 1

Version 1 is a command-line tool that processes one video file, then plays back the finished result.

- **Input:** a clip under 30 seconds, wide angle only, 1080p H.264 MP4 at its original frame rate. The development clip is Manchester City vs Liverpool.
- **Command:** `python analyze.py match.mp4`
- **Output:** `match_annotated.mp4` and `match_stats.json`
- **On screen:** a team-coloured ellipse under each player, a ball marker, a minimap at the bottom, and a stats bar
- **Stats:** possession %, passes and interceptions per team; short take-overs by an opponent are not counted, so they don’t inflate interceptions
- **Speed goal:** a 30-second clip finishes in 60 seconds or less on the RTX 2050. This is a target, not a measured figure.

**Left out of version 1:** live streams, shirt numbers, player names, offside lines, replays and close-ups, and a web interface.

## How it works

The pipeline has three stages, and each one saves its result to disk.

*Diagram: The slow models run once; rules and overlay rerun from saved files (processing pipeline · 3 stages)*

match.mp4\
1\. Analyse (GPU) · Detect players and referees · Detect the ball on tiles · Detect pitch landmarks · Runs once per clip\
2\. Refine (CPU) · Track players, assign teams · Fill gaps in the ball path · Map positions to the pitch · Count possession and events\
3\. Render · Draw circles and ball marker · Draw minimap and stats bar · Rereads the original video · Encodes with NVENC\
detections.parquet · saved, reused on every rerun\
tracks.parquet · plus match\_stats.json\
match\_annotated.mp4 · the finished video

Changing a pass rule reruns stages 2 and 3. Changing a colour reruns stage 3 only. Because the whole clip is available, stage 2 can look forward as well as back to repair tracks and ball gaps.

## Repository and Git setup

Everything lives in [Ataa17/footall-analytics](https://github.com/Ataa17/footall-analytics), which was public and empty on 22 December 2026.

```text
footall-analytics/
├── .claude/settings.json     # turns off Claude attribution
├── CLAUDE.md                 # standing rules for Claude Code
├── README.md
├── LICENSE                   # AGPL-3.0
├── analyze.py                # runs the three stages
├── setup.ps1                 # Windows install and GPU check
├── config.yaml               # every threshold and colour
├── docs/PLAN.md              # this document
├── src/
│   ├── detect.py             # stage 1
│   ├── track.py  teams.py  ball.py  pitch.py  events.py   # stage 2
│   └── render.py             # stage 3
├── tools/benchmark.py  tools/evaluate.py
├── tests/
└── data/  models/  outputs/  # ignored by Git
```

### Remove the Claude co-author line

Create `.claude/settings.json` before the first commit. Empty strings hide the attribution on commits and pull requests; `sessionUrl` covers the session link that cloud and Remote Control commits can carry.

```json
{
  "attribution": {
    "commit": "",
    "pr": "",
    "sessionUrl": false
  }
}
```

Some users have [reported the setting being ignored](https://github.com/anthropics/claude-code/issues/18253), so `CLAUDE.md` repeats the rule. Check the first commit with `git log -1 --format=full` before pushing.

### Git rules

- Set `git config user.name` and `user.email` to the Ataa17 GitHub account, using an email registered on it.
- Make one commit per working step, and push after each milestone passes.
- Never commit match footage, datasets, model weights or rendered videos.

## Technical choices

Start with PyTorch and CUDA on Windows. Add TensorRT only if the benchmark misses the 60-second goal.

| Part | First approach | If it isn’t good enough |
| --- | --- | --- |
| Players, goalkeepers, referees | Small Ultralytics YOLO model fine-tuned on football, 1280 px input, FP16 | Larger model, trained on Colab |
| Ball | Separate single-class model run on overlapping tiles of the 1080p frame | More ball labels from similar footage |
| Tracking | BoT-SORT with camera-motion compensation, because the broadcast camera pans | Rejoin broken tracks by position, time gap and team |
| Teams | Torso crop, grass removed, Lab colour, k-means with 2 clusters, one vote per whole track | Image embeddings instead of colour |
| Goalkeepers | Assign to the team whose players are nearest on average | Manual override in `config.yaml` |
| Ball path | Reject impossible jumps, then interpolate short gaps from both sides | Mark the gap as unknown |
| Minimap | Pitch-landmark model, RANSAC homography, smoothed over time | Carry the last good homography forward using background motion |
| Rendering | OpenCV overlays piped to FFmpeg with NVENC | Draw static layers once |

### Rules for the code

- **Memory:** the RTX 2050 has 4 GB, so load one model at a time and keep batches small.
- **Time:** store thresholds in seconds, not frames, so 25 and 50 fps clips behave the same.
- **Position:** a player’s position is the bottom centre of the box, mapped to a 105 × 68 m pitch.
- **Honesty:** when the homography is unreliable, hide the minimap dots instead of drawing wrong ones.
- **Cuts:** detect camera cuts and reset tracking and ball control at each one.

## Event rules

Every stat comes from one signal: which player controls the ball. The numbers below are starting values to tune against a hand count.

| Event | Rule |
| --- | --- |
| Control | The ball stays within 0.35 player heights of a player’s feet for at least 0.2 s |
| Possession % | A team’s controlled time ÷ both teams’ controlled time; loose and unknown time is excluded |
| Pass | Control moves to a teammate and the ball travels at least 3 m |
| Interception | Control moves to an opponent after the ball travels at least 3 m |
| No event | Control moves to an opponent and the ball travels less than 3 m; the ball goes out of play, a cut occurs, or the ball is missing for more than 1 s |

- **Measure control in the image, not on the minimap.** The homography assumes the ball is on the ground, so a ball in the air lands in the wrong place.
- **Guard against ID swaps.** If control changes between two teammates and the ball travelled less than 3 m, count nothing.
- **Time the event at the release.** The counter changes when the pass is played, because the whole clip is already known.

## Milestones

Build in this order, and don’t start a milestone until the previous one passes. The percentages are proposed targets.

| Milestone | What gets built | Passes when |
| --- | --- | --- |
| 0. Setup | Repo, attribution setting, `setup.ps1`, `benchmark.py` | PyTorch sees the RTX 2050, and the first commit has no Claude line |
| 1. Players | Detection, tracking, ellipses, cached detections, MP4 export | At least 95% of visible players are circled in 20 checked frames |
| 2. Teams | Team, goalkeeper and referee assignment | At least 95% of tracks have the right team, with no flicker |
| 3. Minimap | Landmarks, homography, pitch drawing | Known pitch points land within 2 m on average in 20 checked frames |
| 4. Ball | Ball detection and path | The ball is correct in at least 80% of the frames where it is visible |
| 5. Events | Possession, passes, interceptions, JSON export | Results are compared with a hand count, and precision and recall are reported |
| 6. Finish | Speed work, README, demo | A 30-second clip runs in 60 s or less, or the README states the real figure |

Before milestone 5, watch the clip and write down each pass and interception with its time and team. A clip under 30 seconds has few events, so report raw counts beside any percentage, and test on more clips before claiming accuracy.

## Models, data and licences

Train on SoccerNet, run Ultralytics YOLO, and publish the repo under AGPL-3.0.

| Resource | Use | Terms |
| --- | --- | --- |
| [SoccerNet-Tracking](https://arxiv.org/pdf/2204.06918) | Players, referees and ball; main-camera video at 1080p and 25 fps | Confirm on the download page before training |
| [SoccerNet-GSR](https://www.github.com/SoccerNet/sn-gamestate) | Pitch lines, roles and teams, built on the same clips | Code is GPL-3.0; the repo page doesn’t state a data licence |
| [Ultralytics YOLO](https://www.ultralytics.com/licensing) | Detection and landmark models | AGPL-3.0 by default, including models I train; closed-source use needs an Enterprise licence |
| Manchester City vs Liverpool clip | Local development only | Broadcast footage: don’t commit or publish it without permission |

The public demo needs footage whose terms allow republishing.

## Risks and open questions

The ball and the minimap are the two parts most likely to fall short.

- **Ball too small or hidden:** use 1080p footage, and show “unknown” instead of inventing a path.
- **Few pitch lines at midfield:** choose a clip where lines are visible most of the time.
- **Player IDs swap in crowds:** rejoin tracks in stage 2, and keep the 3 m rule for passes.
- **GPU runs out of memory:** reduce the batch, then the input size, and record the accuracy cost.

* [ ] Confirm the SoccerNet data terms allow use in a public portfolio project
* [ ] Choose footage that can be shown publicly
* [ ] Export the development clip: one continuous shot, with 5–10 passes and at least one interception

## Start in Claude Code

1. Clone the repo on the Windows PC: `git clone https://github.com/Ataa17/footall-analytics.git`
2. Export this doc as Markdown and save it as `docs/PLAN.md` in the repo.
3. Put the clip at `data/match.mp4`.
4. Open Claude Code in the repo folder and paste this prompt:

```text
Read docs/PLAN.md in full. It is the source of truth for this project.

Do milestone 0 only, in this order:
1. Before any commit, create .claude/settings.json with the attribution
   block from the plan, and a .gitignore covering data/, models/, outputs/,
   virtual environments and video files.
2. Create CLAUDE.md with these standing rules:
   - Follow docs/PLAN.md. Work on one milestone at a time and stop when
     it is done so I can check the result.
   - Never add Co-Authored-By, "Generated with Claude Code" or any other
     Claude attribution to commits or pull requests.
   - Never commit footage, datasets, weights or rendered videos.
   - Keep every threshold in config.yaml.
   - Report measured speed and accuracy only. Never estimate results.
3. Write setup.ps1 (virtual environment, PyTorch with CUDA, the other
   dependencies, an FFmpeg and NVENC check) and tools/benchmark.py.
4. Run both, and show me the GPU name, free memory and inference speed.
5. Commit, then show me `git log -1 --format=full` before pushing.

This is Windows with an RTX 2050 (4 GB). Ask me before downloading any
dataset or anything larger than 1 GB.
```

For each later milestone, use: `Milestone N passed. Start milestone N+1 from docs/PLAN.md, then stop and show me the pass test.`
