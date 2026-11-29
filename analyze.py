"""Build season-level teammate edges from NBA offensive lineup stints."""

import argparse
from hashlib import file_digest, sha256
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
SOURCE_URL = ("https://github.com/ramirobentes/nba_data/releases/download/"
              "lineup_stats/lineup_stats_regular_2025.parquet")
REQUIRED = {"game_id", "team", "opp", "location_team", "period", "stint",
            "lineup_team", "lineup_opp", "secs_played", "pts_team", "poss_team"}


def parse_lineup(value):
    players = [entry.partition(" ") for entry in value.split(", ")]
    valid = len(players) == 5 and len({entry[0] for entry in players}) == 5
    if not valid or any(not player_id.isdigit() or not name for player_id, _, name in players):
        raise ValueError(f"Expected five distinct players with IDs: {value!r}")
    return {player_id: name for player_id, _, name in players}


def prepare(raw):
    missing = REQUIRED.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    if raw[list(REQUIRED)].isna().any().any():
        raise ValueError("Required fields contain missing values.")
    if raw.duplicated(["game_id", "team", "period", "stint"]).any():
        raise ValueError("Duplicate team-stint rows.")
    if (raw[["secs_played", "pts_team", "poss_team"]] < 0).any().any():
        raise ValueError("Duration, points, and possessions must be nonnegative.")
    usable = raw.loc[raw["poss_team"] > 0].copy().reset_index(drop=True)
    excluded = raw.loc[raw["poss_team"] == 0, "pts_team"]
    if usable["game_id"].nunique() < 5:
        raise ValueError("At least five games with offensive possessions are required.")
    parsed = {value: parse_lineup(value)
              for value in pd.unique(pd.concat([usable["lineup_team"], usable["lineup_opp"]]))}
    names = {player_id: name for lineup in parsed.values() for player_id, name in lineup.items()}
    usable["offense"] = usable["lineup_team"].map(lambda value: tuple(sorted(parsed[value])))
    usable["defense"] = usable["lineup_opp"].map(lambda value: tuple(sorted(parsed[value])))
    return usable, names, int(len(excluded)), int(excluded.sum())


def model_design(stints):
    for row in stints.itertuples(index=False):
        features = {f"offense_player={player_id}": 1 for player_id in row.offense}
        features.update({f"defense_player={player_id}": 1 for player_id in row.defense})
        features.update({f"opp_team={row.opp}": 1, f"period={row.period:g}": 1,
                         "is_home": int(row.location_team == "home")})
        yield features


def cross_fit(stints, alpha):
    """Predict every stint with a model that never saw that game's results."""
    # Vectorization only defines column names. Fit it inside each training fold anyway.
    feature_rows = list(model_design(stints))
    weight = stints["poss_team"].to_numpy()
    target = 100 * stints["pts_team"].to_numpy() / weight
    prediction, baseline = np.empty(len(stints)), np.empty(len(stints))
    for training, validation in GroupKFold(n_splits=5).split(stints, groups=stints["game_id"]):
        vectorizer = DictVectorizer()
        x_train = vectorizer.fit_transform([feature_rows[idx] for idx in training])
        x_valid = vectorizer.transform([feature_rows[idx] for idx in validation])
        model = Ridge(alpha=alpha, solver="lsqr", tol=1e-6)
        model.fit(x_train, target[training], sample_weight=weight[training])
        prediction[validation] = model.predict(x_valid)
        baseline[validation] = np.average(target[training], weights=weight[training])
    errors = {"training_mean": np.sqrt(np.average((target - baseline) ** 2, weights=weight)),
              "ridge": np.sqrt(np.average((target - prediction) ** 2, weights=weight))}
    return prediction, {name: float(value) for name, value in errors.items()}


def teammate_edges(stints, names, minimum_possessions, minimum_games, shrinkage):
    rows = []
    for row in stints.itertuples(index=False):
        expected_points = row.expected_per_100 * row.poss_team / 100
        for first, second in combinations(row.offense, 2):
            rows.append((row.team, first, second, row.game_id, row.poss_team,
                         row.pts_team, expected_points, row.secs_played))
    columns = ["team", "player_a_id", "player_b_id", "game_id", "possessions",
               "points", "expected_points", "seconds"]
    keys = columns[:3]
    numeric = columns[4:]
    by_game = pd.DataFrame(rows, columns=columns).groupby(keys + ["game_id"], as_index=False)[numeric].sum()
    totals = by_game.groupby(keys).agg(
        games=("game_id", "count"), possessions=("possessions", "sum"), points=("points", "sum"),
        expected_points=("expected_points", "sum"), seconds=("seconds", "sum"),
    ).reset_index()
    totals = totals.loc[(totals["possessions"] >= minimum_possessions)
                        & (totals["games"] >= minimum_games)].copy()
    totals["minutes"] = totals.pop("seconds") / 60
    totals["actual_off_rating"] = 100 * totals["points"] / totals["possessions"]
    totals["expected_off_rating"] = 100 * totals["expected_points"] / totals["possessions"]
    totals["above_expected_per_100"] = totals["actual_off_rating"] - totals["expected_off_rating"]
    totals["shrunk_above_expected_per_100"] = (
        totals["above_expected_per_100"] * totals["possessions"] / (totals["possessions"] + shrinkage)
    )

    # Cluster the uncertainty calculation by game. Treat the fitted predictions as fixed.
    day = by_game.merge(totals[keys + ["above_expected_per_100"]], on=keys, validate="many_to_one")
    day["centered_sq"] = (day["points"] - day["expected_points"]
                          - day["possessions"] * day["above_expected_per_100"] / 100) ** 2
    totals = totals.merge(day.groupby(keys, as_index=False)["centered_sq"].sum(), on=keys)
    se = 100 * np.sqrt(totals["games"] / (totals["games"] - 1) * totals.pop("centered_sq")) / totals["possessions"]
    totals["approx_95_low"] = totals["above_expected_per_100"] - 1.96 * se
    totals["approx_95_high"] = totals["above_expected_per_100"] + 1.96 * se
    totals["player_a"] = totals["player_a_id"].map(names)
    totals["player_b"] = totals["player_b_id"].map(names)
    return totals.sort_values("shrunk_above_expected_per_100", ascending=False).reset_index(drop=True)


def make_chart(edges, path):
    chart = edges.head(10).iloc[::-1]
    labels = chart["player_a"] + " / " + chart["player_b"] + " (" + chart["team"] + ")"
    observed = chart["above_expected_per_100"].to_numpy()
    errors = [observed - chart["approx_95_low"], chart["approx_95_high"] - observed]
    y = np.arange(len(chart))
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    ax.axvline(0, color="#8d9a9c", linewidth=1)
    ax.errorbar(observed, y, xerr=errors, fmt="o", capsize=3, color="#208170",
                label="Observed gap and approximate 95% interval")
    ax.scatter(chart["shrunk_above_expected_per_100"], y, marker="D", color="#cd6541",
               label="Shrunk ranking score")
    ax.set_yticks(y, labels)
    ax.set(title="Teammate pairs · highest adjusted offensive results",
           xlabel="Points per 100 possessions above model expectation")
    ax.legend(loc="best", frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def network_report(edges, report, output):
    columns = ["team", "player_a", "player_b", "games", "possessions",
               "actual_off_rating", "expected_off_rating", "shrunk_above_expected_per_100",
               "approx_95_low", "approx_95_high"]
    payload = edges[columns].round(2).to_json(orient="values", force_ascii=False)
    template = (ROOT / "network.html").read_text()
    season = report["season"]
    heading = f"{season - 1}–{season % 100:02d} · " if season else ""
    scope = f"{heading}{report['teams']} teams · {report['eligible_pairs']:,} qualifying pairs"
    page = template.replace("__SCOPE__", scope).replace("__EDGES_JSON__", payload.replace("<", r"\u003c"))
    stability_path = output / "stability/stability.json"
    stability = json.loads(stability_path.read_text()) if stability_path.exists() else None
    page = page.replace("__STABILITY_JSON__", json.dumps(stability))
    (output / "index.html").write_text(page, encoding="utf-8")


def run(source, output, minimum_possessions, minimum_games, alpha, shrinkage):
    raw = pd.read_parquet(source)
    if "season" in raw and raw["season"].nunique() != 1:
        raise ValueError("Run the project separately for each season.")
    stints, names, excluded_rows, excluded_points = prepare(raw)
    stints["expected_per_100"], errors = cross_fit(stints, alpha)
    edges = teammate_edges(stints, names, minimum_possessions, minimum_games, shrinkage)
    if edges.empty:
        raise ValueError("No pairs pass these exposure thresholds.")
    report = {"source": SOURCE_URL if source == SOURCE_URL else Path(source).name,
              "season": int(raw["season"].iat[0]) if "season" in raw else None,
              "games": int(stints["game_id"].nunique()), "teams": int(stints["team"].nunique()),
              "source_team_stints": len(raw), "eligible_team_stints": len(stints),
              "zero_possession_stints_excluded": excluded_rows,
              "points_on_excluded_stints": excluded_points,
              "modeled_possessions": int(stints["poss_team"].sum()),
              "eligible_pairs": len(edges), "minimum_possessions": minimum_possessions,
              "minimum_games": minimum_games, "ridge_alpha": alpha, "shrinkage_possessions": shrinkage,
              "game_grouped_possession_weighted_rmse": errors}
    if source != SOURCE_URL:
        with Path(source).open("rb") as data_file:
            report["input_sha256"] = file_digest(data_file, sha256).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    edges.to_csv(output / "teammate_edges.csv", index=False, float_format="%.6f")
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    make_chart(edges, output / "top_pairs.png")
    network_report(edges, report, output)
    print(json.dumps(report, indent=2))
    print(edges[["team", "player_a", "player_b", "possessions",
                 "shrunk_above_expected_per_100"]].head().to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=SOURCE_URL, help="Season lineup_stats parquet or URL")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    parser.add_argument("--min-possessions", type=int, default=350)
    parser.add_argument("--min-games", type=int, default=15)
    parser.add_argument("--alpha", type=float, default=450)
    parser.add_argument("--shrinkage", type=float, default=500)
    args = parser.parse_args()
    if args.min_possessions < 1 or args.min_games < 2 or args.alpha <= 0 or args.shrinkage < 0:
        parser.error("Use positive possessions and alpha, at least two games, and nonnegative shrinkage.")
    run(args.input, args.output, args.min_possessions, args.min_games, args.alpha, args.shrinkage)


if __name__ == "__main__":
    main()
