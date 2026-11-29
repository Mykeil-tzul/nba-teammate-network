# NBA Teammate Network

Which pairs of teammates scored more efficiently together than a basic model expected, given the other players on the court?

I wanted to get closer to a coaching question than a box score can take me. Two guys can share a hot stretch, but they might also be playing with three great starters against a second unit. This project gives me a way to flag pairs for a film session and ask better follow-up questions.

## See it in action

Download the repository and open [the team network](reports/index.html) in a browser. The explorer starts on Atlanta. Switch between most shared possessions and highest or lowest adjusted score. Each player is a node and each qualifying teammate pair is an edge. Thicker edges mean more shared offensive possessions. A color shows whether the observed offense was above or below model expectation.

The [edge CSV](reports/teammate_edges.csv) is the complete output. The [run summary](reports/summary.json) gives the sample counts and model benchmark. The [pair chart](reports/top_pairs.png) shows the league leaders under the default ranking rule.

Use Python 3.11 or newer. The default run downloads the 2024–25 regular-season parquet from the [NBA Data project](https://github.com/ramirobentes/nba_data), which derives its tables from public NBA play-by-play feeds.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
python analyze.py --input data/lineup_stats_regular_2025.parquet --output local-output
```

Windows PowerShell activation is `.venv\Scripts\Activate.ps1`. Use the first analysis command for a direct download or the second after saving the parquet to the given local path. The raw NBA file is not committed.

## What I found

The 2024–25 run covers **30 teams, 1,230 games, 69,130 modeled team stints, 246,037 offensive possessions**, and **1,920 qualifying teammate pairs**. I required at least 350 shared offensive possessions and 15 games per pair. The source has 74,418 team-stint rows. The rate model excludes 5,288 rows with zero recorded offensive possessions, including 175 points on those rows, so the output uses the modeled sample’s possessions and points rather than reproducing official team totals.

| Pair | Shared possessions | Actual points per 100 | Expected points per 100 | Raw gap | Shrunk score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kevin Huerter / Josh Giddey · CHI | 903 | 128.1 | 116.1 | +12.0 | +7.74 |
| Terance Mann / Vít Krejčí · ATL | 459 | 123.1 | 114.2 | +8.9 | +4.27 |
| Trae Young / Terance Mann · ATL | 917 | 124.1 | 118.0 | +6.1 | +3.96 |

Huerter and Giddey had the highest **shrunk** score in this run. The approximate game-cluster interval for their unshrunk gap was **+3.9 to +20.1** points per 100. Mann and Krejčí’s interval was **−2.7 to +20.5**. The latter is the kind of result I’d use to pull clips and ask what lineups or matchups drove the gap. The intervals are descriptive approximations conditional on the fitted predictions and don’t adjust for selecting leaders from many pairs.

The context model’s held-out, possession-weighted stint RMSE was **63.52**, close to **63.68** for the training-mean baseline. Short stints are noisy, and the context features helped only slightly. The pairs are leads for further study. Shared possessions overlap across pairs, and player selection, game state and omitted context still affect comparisons.

![Highest adjusted offensive results and game-level intervals](reports/top_pairs.png)

## How it works, step by step

1. **Understand the grain.** A stint is a stretch with the same ten players on the floor. The source has separate team-perspective records, and each row contributes the focal team’s points and offensive possessions. Treating both rows as two counts of the same offense would be a grain error.
2. **Clean and validate.** [analyze.py](analyze.py) checks the required fields, rejects duplicate team stints, and parses lineups into five distinct player IDs with human-readable names. IDs are the true grouping keys. A pair is scoped to its team so traded players’ stints stay with the correct club.
3. **Define the target.** For a stint with possessions, calculate points per 100 possessions as `100 * points / possessions`. A 10-possession stint carries more weight than a one-possession stint. The model treats longer shared possession counts as more exposure. Shared minutes are also reported.
4. **Estimate what a lineup would normally score.** Fit ridge regression with flags for the five offensive players, five opposing players, opponent team, period and home court. Ridge shrinks unstable player coefficients, which matters when players frequently share the floor. The model contains no explicit pair feature. Default penalty 450 is a design choice, not a claim that this value is optimal.
5. **Keep entire games together.** Use five-fold `GroupKFold` keyed by game ID. Each stint gets an expected value from the four other groups. This is a season-level retrospective analysis. Folds are separated by game and can include dates on either side of the held-out games. A next-game forecast would train exclusively on past games.
6. **Turn stints into network edges.** A five-person lineup produces ten unordered pairs. For each pair, aggregate games played together, shared minutes, possessions, observed points and expected points. A stint contributes to every pair that shared it, so adding edge totals together would count possessions multiple times.
7. **Compare the rates.** Convert expected rates back to expected points before summing. For each pair, subtract expected points from observed points and divide by combined possessions, then multiply by 100. This accounts for different stint lengths.
8. **Temper small-sample leaders.** Multiply the raw gap by `shared_possessions / (shared_possessions + 500)` to get the ranking score. For the CHI pair, about `12.02 × 903 / 1,403 ≈ 7.74`. The approximate 95% interval uses game-level residual sums and applies to the raw gap. The shrinkage constant is a transparent heuristic, separate from the ridge penalty.
9. **Make it explorable.** [network.html](network.html) renders the exact selected metrics in a table and draws the connections in a browser canvas. The report opens without a live server. The chart and CSV make it possible to inspect the same analysis without the network.

## What the columns mean

| Field | Meaning |
| --- | --- |
| `games`, `possessions`, `minutes` | Qualifying games and shared modeled offensive exposure. |
| `actual_off_rating` | Observed points per 100 modeled offensive possessions. |
| `expected_off_rating` | Held-out ridge prediction aggregated over the pair’s actual context. |
| `above_expected_per_100` | Actual minus expected, in points per 100. |
| `shrunk_above_expected_per_100` | Sample-size-adjusted score used to sort pairs. |
| `approx_95_low` and `approx_95_high` | Approximate game-cluster interval around the raw gap. |

## Interview walkthrough

> “I wanted to know which duos gave me a reason to go look at film. I modeled the offense I’d expect given the other players, the opponent and the game context. Then I compared what happened with what the model expected. I held out whole games and gave pairs with limited minutes less influence on the rankings.”

| If asked | What to explain |
| --- | --- |
| Is +7.74 the pair’s causal effect? | No. It’s a shrunk residual for the situations they actually played in. It doesn’t isolate what would happen if a coach changed the rotation. |
| What about opponent strength? | The ridge model has flags for all five opposing players and the opponent team. That accounts for some context. It misses other factors such as score margin, rest and matchup assignments. |
| Why do you keep the games together? | Stints within the same game share rotations and opponents. Mixing them across folds would give the model information from the game it was evaluated on. |
| What would you improve? | Check that leaders persist across halves of the season and exposure thresholds. Add score margin, examine lineups with each player alone, and use film to understand the action behind the gap. |

**Make it yours.** Rerun with `--min-possessions 800 --min-games 20 --output local-output`, compare the Atlanta leaders, and pull two combinations whose ranks move. The initial implementation and documentation were prepared with AI assistance. In interviews, describe what you reran, checked, changed, and learned.
