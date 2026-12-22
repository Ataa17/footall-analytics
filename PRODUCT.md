# Product

<!-- impeccable:product-schema 1 -->

> Inferred from the owner's brief and `docs/PLAN.md` without an interview
> (the owner asked for autonomous completion). Items marked *(inferred)*
> need confirmation.

## Platform

web

## Stack

Python + Streamlit (owner's explicit choice for the UI), running locally on
Windows next to the analysis pipeline (`analyze.py`, `src/`). FFmpeg/NVENC
encodes the output video. Custom HTML/CSS/SVG inside Streamlit for motion.

## Users

The owner (@amineataa / Ataa17): a developer-analyst who records a short
wide-angle football clip and wants an annotated breakdown of it, then shares
it as a portfolio piece. *(inferred)* Secondary: people the owner demos the
tool to, watching over a shoulder or on a shared screen.

## Product Purpose

Turn a short broadcast clip into an annotated video and a few honest
statistics: team-coloured player circles, the ball, a minimap, possession,
passes and interceptions, plus per-player IDs, names and speed. Success:
upload, wait while it is processed, then explore and name players without
touching the command line.

## Positioning

Runs entirely on the owner's own laptop GPU (RTX 2050), from one clip, with
every number traceable to a measured rule and no invented figures. Unknown
is shown as unknown (ball, minimap) rather than guessed.

## Operating Context

- Local Windows laptop, Streamlit on localhost, one user at a time.
- A clip under ~30 s takes minutes to analyse on a 4 GB GPU, so waiting is a
  real part of the experience; later edits (names) re-render in ~20-30 s
  from cached stages.
- Player IDs come from tracking, so one real player can appear as several IDs
  over a clip; naming several IDs the same merges them visually.

## Capabilities and Constraints

- Pipeline stages, cached: detect (GPU) -> track, ball, pitch/homography,
  teams, events, speed (CPU) -> render (NVENC).
- Speed and the minimap need the pitch-landmark model
  (`models/pitch_keypoints.pt`); without it they are unavailable and must be
  shown as unavailable, not zero.
- Stats: possession %, passes, interceptions, tackles per team; events list
  with times. Counts are measured, not hand-verified, unless the README says.
- Player names are stored per clip in `outputs/<clip>/names.json`.
- Version 1 scope in the plan excluded a web interface and player names; the
  owner explicitly added both on 2026-12-22.

## Brand Commitments

Owner's words for the UI: "simple and modern", "as interactive as possible",
"focus on animations and transitions", and a "funny football animation" on
the loading screen. No logo or palette exists. Team colours in the data are
Man City sky blue and Liverpool red (from the development clip only).

## Evidence on Hand

- Development clip `data/match.mp4` (Manchester City vs Liverpool broadcast
  footage): local only, must not be committed or published.
- Real pipeline outputs: `outputs/match_annotated.mp4`,
  `outputs/match_stats.json`, parquet caches.
- No users, testimonials or benchmarks exist; none may be invented.

## Product Principles

1. Honest numbers: show measured values, label approximations, show unknown as unknown.
2. Waiting is part of the product: make processing legible and pleasant, never a frozen screen.
3. The video is the hero; controls serve it.
4. Edits should feel cheap: naming a player and seeing it on the video is one short loop.

## Accessibility & Inclusion

No specific requirement given. *(inferred)* Keep text contrast WCAG AA and
respect reduced-motion preferences for the animations.
