# Standing rules for Claude Code

These rules apply to all work in this repository.

## Process

- **Follow `docs/PLAN.md`.** It is the source of truth for this project.
- **Work on one milestone at a time**, then stop so the maintainer can check
  the result. Do not start the next milestone unprompted.
- **If the plan looks wrong, say so before departing from it.** Do not
  silently deviate.

## Git / attribution

- **Never add Claude attribution** to commits or pull requests. No
  `Co-Authored-By`, no "Generated with Claude Code", no session URL, no other
  Claude attribution of any kind.
- Make one commit per working step, with a clear message.
- **Never commit footage, datasets, model weights or rendered videos.** These
  live under `data/`, `models/` and `outputs/`, which are git-ignored.

## Code

- **Keep every threshold in `config.yaml`.** Store times in **seconds**, not
  frames, so clips at different frame rates behave the same.
- **Memory:** the RTX 2050 has 4 GB. Load one model at a time and keep batches
  small.
- **Position:** a player's position is the bottom centre of the box, mapped to
  a 105 × 68 m pitch.
- **Honesty in output:** when the homography is unreliable, hide the minimap
  dots rather than drawing wrong ones.

## Reporting

- **Report only speed and accuracy you have measured.** Never estimate or
  invent results. If something was not measured, say so.
- **Never fall back to the CPU silently.** If CUDA is unavailable, stop and
  report why.
