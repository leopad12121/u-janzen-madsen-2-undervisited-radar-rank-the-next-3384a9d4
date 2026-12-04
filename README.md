# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leopad12121/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leopad12121/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

**Undervisited Radar** — a Roblox breakout forecaster. It reads one snapshot of game records (`/input/<id>.in`) and writes a ranked shortlist of the under-25,000-visit games most likely to pass 100,000 visits within 30 days (`/output/<id>.out`). Python 3.13, stdlib only, deterministic, ~0.05 s per snapshot.

## How it works

For each eligible game it fits a log-linear trend to the 14 days of daily visits, then projects the next 30 days with a regression calibrated on the 12 public practice snapshots (future mean daily visits ~ level + growth + staying power + platform drift). Three guards keep it honest:

- **Post-peak decline**: a game whose daily peak was ≥ 2 days ago and whose last day is under half the peak never broke out in practice (0 of 543) — excluded outright. This kills one-day spikes and fading launches.
- **New games**: games ≤ 4 days old are lottery tickets that pay off almost only in viral weeks — their projection is discounted 4× outside viral weeks.
- **Week kind**: the median eligible game's last-7/first-7 visit ratio separates viral weeks (≥ 1.10) from dead weeks (< 0.90). Quiet and normal weeks get short lists (max 3 picks), viral weeks up to 8, dead weeks an empty list.

## Run it

```sh
python3 main.py <snapshot.json> <answer.json>
# or, as the grader runs it (no arguments, reads /input/<id>.in):
python3 main.py
```

## Validation

All 13 public examples pass at their bars with the kit's checker — **100 / 100 dev points** (ex1: 1.0; practice weeks: 0.44–1.0, including 1.0 on all three no-breakout weeks via empty lists). Leave-one-case-out re-fitting of the regression still passes all 12 practice weeks.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
