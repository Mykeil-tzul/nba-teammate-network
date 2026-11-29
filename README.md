# NBA Teammate Network

[Open the interactive network](https://mykeil-tzul.github.io/nba-teammate-network/)

**Which teammate pairs give us a reason to look at film?** Pick a team, explore its connections, and compare actual offense with a model's expectation. Thick lines represent more shared possessions; colors show whether a pair's lineups scored above or below expectation.

This is exploratory basketball research. The numbers do not prove that a pair has good chemistry or that changing a rotation would improve scoring.

## Try it in a minute

1. Start with Atlanta and select **Most possessions** to see the combinations with the most evidence.
2. Switch to **Highest adjusted score**. Compare shared possessions and the uncertainty interval in the table.
3. Read **Do the rankings hold up?** before treating a leader as a recommendation.
4. Download the exact [pair data](reports/teammate_edges.csv), [run summary](reports/summary.json), or [stability report](reports/stability/stability.json).

## What the analysis found

The 2024–25 sample contains **30 teams, 1,230 games, 69,130 usable team stints and 246,037 modeled offensive possessions**. A stint is a stretch with the same ten players on the floor. The analysis excludes 5,288 zero-possession rows, which contain 175 points, and does not reproduce official team totals.

The default thresholds retain **1,920 teammate pairs**, each with at least 350 shared possessions and 15 games. The model's game-held-out weighted error is **63.52 points per 100 possessions**, versus **63.68** for a simple training-mean baseline. Short stints are noisy; this is only a small improvement.

### The stability check changes how I read the rankings

I split the season at **January 16, 2025**, keeping calendar dates together and fitting separate game-grouped analyses in each half. Across **583 pairs** qualifying in both halves:

- Rank correlation is **0.016**, close to zero.
- About **50.6%** keep the same sign.
- The two top-20 lists share **no pairs**.

Stricter full-season thresholds of 800 possessions and 20 games retain **962 pairs** and eight of the original top 20. Scores among retained pairs are unchanged because this check filters exposure; it does not refit the model.

**The evidence does not support stable pair rankings.** The explorer helps generate film questions, not rank causal player combinations.

## How it works

- A ridge model accounts for offensive players, opposing players, opponent team, period and home court. It has no explicit pair interaction.
- Five game-grouped folds predict each stint without fitting on that game's outcomes. This is retrospective season analysis, not a chronological next-game forecast.
- Each five-player lineup contributes ten pairs. Expected points and actual points are summed before calculating each pair's rate gap.
- A transparent exposure adjustment reduces small-sample scores. Approximate game-cluster intervals apply to the raw gap, conditional on fitted predictions. They do not correct for selecting leaders among many pairs.

## Reproduce and test

Use Python 3.13 for the recorded environment. `requirements.txt` allows compatible installations; the lock file pins the main measured libraries.

```sh
python -m pip install -r requirements-lock.txt
python analyze.py --input path/to/lineups-2025.parquet
python stability.py --input path/to/lineups-2025.parquet
python analyze.py --input path/to/lineups-2025.parquet
python -m unittest discover -s tests -v
```

The second analysis refreshes the page with the stability summary. Add `--output local-output` to keep published artifacts intact. Without `--input`, `analyze.py` reads the source URL directly.

Tests cover duplicate stints, invalid lineups, zero-possession exclusions, outcome leakage across game folds and possession-weighted pair calculations. GitHub Actions runs checks before publishing the report.

## Data and boundaries

Lineups come from the [NBA Data project's public 2024–25 parquet](https://github.com/ramirobentes/nba_data), derived from NBA play-by-play. The bundled date index comes from [NBA Matchup Lab's historical game table](https://github.com/Mykeil-tzul/knicks-win-probability-model/blob/main/data/history.csv). Input and date-index hashes are recorded. Raw lineup data is not redistributed here.

Omitted game state, overlapping lineups, roster changes and opponent assignments can all affect these gaps. Add film review and independent seasons before making coaching claims. [Interview walkthrough](INTERVIEW.md). Initial implementation and documentation used AI assistance.
