# Pitch tunneling leaderboard

A pitch tunneling metric built from public Statcast data, with a leaderboard of 621 MLB pitchers from the 2026 regular season.

**Live page:** [https://jbayley23.github.io/pitch-tunneling/](https://jbayley23.github.io/Pitch-Tunneling/)

Pitch tunneling is the idea that two pitches should look the same to the hitter for as long as possible, then finish in very different places. There is no standard public stat for it, so this project builds one and tests whether it means anything.

## The metric

For every pair of back-to-back pitches of different types in the same plate appearance, the script measures:

- **Tunnel separation:** the distance between the two pitches 23.8 feet from the plate, where a hitter has to start deciding.
- **Plate separation:** the distance between them when they cross the plate.

**TS+** is a pitcher's total plate separation divided by his total tunnel separation, compared with what the same pitch pairs (fastball then slider, and so on) produce league-wide. 100 is average. **TS+ (release adjusted)** also removes the advantage of releasing every pitch from the same spot.

## Findings

Based on 353,752 pitch pairs and 621 pitchers (100 or more pairs each).

- Hitters chase more against tight tunnels. A tunnel gap about half the usual size for a pitch combination goes with roughly 6 more percentage points of chase, after controlling for pitch location, velocity, count and handedness.
- Tunnel gap by itself does not change the whiff rate once a hitter swings. Plate separation does, at about 1.8 points per standard deviation.
- TS+ is a stable pitcher trait. Splitting each season by game, a pitcher's score correlates 0.81 with itself.
- Release consistency explains part of it (correlation of -0.37 between TS+ and release separation).
- No detectable link between TS+ and a pitcher's overall run prevention. Samples are too small to say.

## Files

| File | What it is |
|---|---|
| `index.html` | The leaderboard page (open it in a browser). Filter starters and relievers, search, sort, scatter chart. |
| `tunneling_v2.py` | Downloads Statcast data, builds pitch pairs, computes the scores and runs the validation. |
| `season_pitchers.csv` | Output: one row per pitcher with TS+, release-adjusted TS+ and outcome columns. |

## Run it yourself

```
pip install pybaseball pandas numpy
python3 tunneling_v2.py --selftest
python3 tunneling_v2.py --start 2026-03-20 --end 2026-09-30 --out season
```

A full season takes 30 to 60 minutes to download. The run writes `season_pairs.csv`, `season_pitchers.csv` and `season_validation.csv`, and prints the validation table. To rerun the analysis without downloading again:

```
python3 tunneling_v2.py --from-pairs season_pairs.csv --out season
```

## How it works

Statcast gives each pitch's release velocity and acceleration at 50 feet. The script rebuilds each pitch's path from those values, anchored to where the pitch crossed the plate, then reads off the position at the tunnel point and at the plate. Validation compares each pair with the average for the same pitch combination, using regressions with standard errors clustered by pitcher.

## Limitations

- Observational data. Pitch movement, previous-pitch location and batter quality are not controlled, so none of this shows cause.
- The starter and reliever split is approximate (about 25 or more pitch pairs per appearance).
- Pitcher-level chase and whiff columns compare against the same pitch combinations but do not account for pitch location.
- Small samples are noisy. Pitchers under 200 pairs are labelled on the page.

## Data

Baseball Savant Statcast, accessed with [pybaseball](https://github.com/jldbc/pybaseball).
