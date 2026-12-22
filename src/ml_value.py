"""
Learned value coefficient: can a model beat the hand-built 50/50 blend?

The baseline value coefficient is value_per48 = 0.5 * trailing net rating
+ 0.5 * trailing Game Score per 48 (both shrunk, no lookahead). Here a ridge
regression predicts the same quantity for the next game from pre-game
information only, and a walk-forward backtest compares the two.

Plan, fixed before running (do not tune after looking at the results):
  target     y = 0.5 * net_rating_per48 + 0.5 * game_score_per48 realized in the
             game, i.e. what the baseline coefficient is trying to predict
  eval set   player-games with at least 10 minutes, weighted by minutes
  split      walk-forward: for game k, train on every earlier game (the two
             seasons in date order), predict game k. First 20 games are train only.
  model      Ridge(alpha=100) on standardized features; alpha sweep is only a check
  features   see FEATURES, every one built from games strictly before the game
  report     minutes-weighted RMSE for zero, baseline and ridge, paired
             bootstrap over games, and the real-vs-optimal gap under each
Run from the repo root:  python src/ml_value.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from optimize_rotation import prep_season, optimize_game, PROC  # noqa: E402
from gap import season_gap  # noqa: E402

ALPHA = 100.0
MIN_TRAIN_GAMES = 20
MIN_MINUTES = 10.0
LAM = 8.0
FEATURES = [
    "trailing_net_rating", "trailing_gmsc",   # the two baseline inputs (shrunk)
    "recent5_net", "recent5_gmsc",            # last 5 games
    "avg_minutes_prior",                      # role
    "trailing_load_7g", "rest_days", "back_to_back",
    "log_games",                              # how much history there is
]


def add_features(df):
    """df is one season as returned by prep_season. Every new column is built
    from shift(1), so row k never sees game k or anything after it."""
    df = df.sort_values(["player_name", "game_date"]).copy()
    g = df.groupby("player_name")
    df["recent5_gmsc"] = g["gmsc_per48"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["recent5_net"] = g["net_rating_per48"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["avg_minutes_prior"] = g["minutes"].transform(lambda s: s.shift(1).expanding().mean())
    df["recent5_gmsc"] = df["recent5_gmsc"].fillna(df["trailing_gmsc"])
    df["recent5_net"] = df["recent5_net"].fillna(df["trailing_net_rating"])
    df["avg_minutes_prior"] = df["avg_minutes_prior"].fillna(0.0)
    df["rest_days"] = df["rest_days"].fillna(7.0).clip(upper=7.0)
    df["back_to_back"] = df["back_to_back"].astype(int)
    df["log_games"] = np.log1p(df["games_played_so_far"])
    return df


def build_table():
    a = add_features(prep_season("2024-25"))
    a["season"] = "2024-25"
    b = add_features(prep_season("2025-26", prior_season_label="2024-25"))
    b["season"] = "2025-26"
    df = pd.concat([a, b], ignore_index=True)
    df["y"] = 0.5 * df["net_rating_per48"] + 0.5 * df["gmsc_per48"]
    df["value_baseline"] = df["value_per48"]
    df["game_idx"] = df.groupby(["game_date", "game_id"]).ngroup()
    return df.sort_values(["game_idx", "player_name"]).reset_index(drop=True)


def walk_forward(df, alpha=ALPHA):
    df = df.copy()
    df["pred_ml"] = np.nan
    for k in range(MIN_TRAIN_GAMES, int(df["game_idx"].max()) + 1):
        train = df[(df["game_idx"] < k) & (df["minutes"] >= MIN_MINUTES)]
        test = df["game_idx"] == k
        w = (train["minutes"] / train["minutes"].mean()).to_numpy()
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[FEATURES], train["y"], ridge__sample_weight=w)
        df.loc[test, "pred_ml"] = model.predict(df.loc[test, FEATURES])
    return df


def evaluate(df, n_boot=2000, seed=0):
    ev = df[df["pred_ml"].notna() & (df["minutes"] >= MIN_MINUTES)].copy()
    ev["zero"] = 0.0
    cols = {"zero": "zero", "baseline": "value_baseline", "ridge": "pred_ml"}

    def rmse(d, c):
        return float(np.sqrt(np.average((d["y"] - d[c]) ** 2, weights=d["minutes"])))

    out = []
    for label, d in [("both seasons", ev)] + [(s, ev[ev["season"] == s]) for s in sorted(ev["season"].unique())]:
        out.append({"set": label, "rows": len(d), **{n: rmse(d, c) for n, c in cols.items()}})
    table = pd.DataFrame(out)

    per_game = ev.groupby("game_id").apply(
        lambda g: pd.Series({n: np.average((g["y"] - g[c]) ** 2, weights=g["minutes"]) for n, c in cols.items()}),
        include_groups=False)
    diff = (per_game["baseline"] - per_game["ridge"]).to_numpy()  # positive = ridge better
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(diff, size=len(diff)).mean() for _ in range(n_boot)])

    def mean_spearman(c):
        vals = []
        for _, g in ev.groupby("game_id"):
            if len(g) >= 5 and g[c].nunique() > 1:
                vals.append(spearmanr(g["y"], g[c])[0])
        return float(np.nanmean(vals))

    paired = {
        "games": len(diff),
        "mean_mse_gain_baseline_minus_ridge": float(diff.mean()),
        "ci95": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
        "ridge_better_in_games": int((diff > 0).sum()),
        "within_game_spearman_baseline": mean_spearman("value_baseline"),
        "within_game_spearman_ridge": mean_spearman("pred_ml"),
    }
    return table, paired


def solve(df, value_col, lam=LAM):
    """Run the existing per-game optimizer with the chosen value column."""
    rows = []
    for gid, g in df[df["pred_ml"].notna()].groupby("game_id"):
        raw_total = g["minutes"].sum()
        if raw_total < 200:
            continue
        gg = g.copy()
        gg["value_per48"] = gg[value_col]
        opt = optimize_game(gg, round(raw_total / 5.0) * 5.0, lam)
        if opt is None:
            continue
        for (_, r), o in zip(gg.iterrows(), opt):
            rows.append({"season": r["season"], "game_id": gid, "player_name": r["player_name"],
                         "actual_minutes": r["minutes"], "optimal_minutes": o,
                         "value_per48": r["value_per48"], "trailing_load_7g": r["trailing_load_7g"],
                         "lambda": lam})
    return pd.DataFrame(rows)


def main():
    df = walk_forward(build_table())
    df.to_csv(PROC / "ml_walkforward_predictions.csv", index=False)

    table, paired = evaluate(df)
    print("\nMinutes-weighted RMSE of next-game value (lower is better)")
    print(table.round(2).to_string(index=False))
    print("\nPaired comparison, ridge vs baseline, by game")
    for k, v in paired.items():
        print(f"  {k}: {v}")

    print("\nAlpha check (RMSE, both seasons)")
    for a in (10.0, 100.0, 1000.0):
        t, _ = evaluate(walk_forward(build_table(), alpha=a), n_boot=10)
        print(f"  alpha={a:g}: ridge {t.loc[0, 'ridge']:.2f}  baseline {t.loc[0, 'baseline']:.2f}")

    print(f"\nReal-vs-optimal gap at lambda={LAM:g}, same games for both (game {MIN_TRAIN_GAMES + 1} onward)")
    base, ml = solve(df, "value_baseline"), solve(df, "pred_ml")
    for label, res in [("baseline", base), ("ridge", ml)]:
        for s in sorted(res["season"].unique()):
            r = season_gap(res[res["season"] == s])
            print(f"  {label:8s} {s}: gap {r['gap']:.1f} (value {r['gap_value']:.1f}, fatigue {r['gap_fatigue']:.1f}), "
                  f"games {r['games']:.0f}")
    print("\nValue coefficient spread (std of value per 48, rotation players)")
    rot = df[df["pred_ml"].notna() & (df["minutes"] >= 4)]
    print(f"  baseline {rot['value_baseline'].std():.1f}   ridge {rot['pred_ml'].std():.1f}")

    s = "2025-26"
    comp = (base[base["season"] == s].groupby("player_name")[["actual_minutes", "optimal_minutes"]].mean()
            .join(ml[ml["season"] == s].groupby("player_name")["optimal_minutes"].mean().rename("ridge_minutes"))
            .rename(columns={"optimal_minutes": "baseline_minutes"}))
    print(f"\nAverage minutes per game, {s}, top 8 by real minutes")
    print(comp.sort_values("actual_minutes", ascending=False).head(8).round(1).to_string())


if __name__ == "__main__":
    main()
