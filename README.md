# footall-analytics

Football video analytics — a local command-line tool that takes a short
wide-angle match clip and exports an annotated MP4 with team-coloured player
circles, the ball, a minimap, possession, passes and interceptions.

Runs locally on Windows with an NVIDIA RTX 2050 (4 GB).

> **Status: in progress.** This project is being built milestone by milestone
> following [`docs/PLAN.md`](docs/PLAN.md). It is not yet usable end to end.

## Planned usage

```
python analyze.py match.mp4
```

Produces `match_annotated.mp4` and `match_stats.json`.

## License

[AGPL-3.0](LICENSE).
