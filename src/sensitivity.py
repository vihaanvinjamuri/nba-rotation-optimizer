"""
Sensitivity of the real-vs-optimal gap to the two hand-set parameters:
the fatigue weight lambda and the fatigue floor (Section 5.1 of the paper).

Re-solves every game with the same value coefficient and constraints as
optimize_rotation.optimize_game, changing only lambda and the floor, and scores
each solution with gap.season_gap under the same lambda and floor.
Run from the repo root:  python src/sensitivity.py
"""
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from optimize_rotation import prep_season, optimize_game, PROC, MAX_MIN_PER_PLAYER, GARBAGE_TIME_MINUTES  # noqa: E402
from gap import season_gap  # noqa: E402

LAMBDAS = [1, 2, 4, 8, 16, 32]
FLOORS = [5, 20, 80]


def solve_game(g, total, lam, floor):
    actual = g["minutes"].to_numpy()
    rot = actual >= GARBAGE_TIME_MINUTES
    res = actual.astype(float).copy()
    if not rot.any():
        return res
    coef = g["value_per48"].to_numpy()[rot] / 48.0
    load = g["trailing_load_7g"].to_numpy()[rot]
    w = (load + floor) / (load.max() + floor + 1e-6)
    m = cp.Variable(int(rot.sum()), nonneg=True)
    prob = cp.Problem(cp.Maximize(coef @ m - lam * cp.sum(cp.multiply(w, cp.square(m / MAX_MIN_PER_PLAYER)))),
                      [cp.sum(m) == total - actual[~rot].sum(), m <= MAX_MIN_PER_PLAYER])
    prob.solve()
    res[rot] = np.clip(m.value, 0, None)
    return res


def run(df, season, lam, floor):
    rows = []
    for gid, g in df.groupby("game_id"):
        raw = g["minutes"].sum()
        if raw < 200:
            continue
        opt = solve_game(g, round(raw / 5.0) * 5.0, lam, floor)
        rows.append(pd.DataFrame({"game_id": gid, "actual_minutes": g["minutes"].to_numpy(),
                                  "optimal_minutes": opt, "value_per48": g["value_per48"].to_numpy(),
                                  "trailing_load_7g": g["trailing_load_7g"].to_numpy(), "lambda": lam}))
    return pd.concat(rows)


def main():
    seasons = {"2024-25": prep_season("2024-25"),
               "2025-26": prep_season("2025-26", prior_season_label="2024-25")}
    out = []
    for s, df in seasons.items():
        for floor in FLOORS:
            for lam in LAMBDAS:
                r = season_gap(run(df, s, lam, floor), lam=lam, floor=floor)
                out.append({"season": s, "floor": floor, "lambda": lam, "gap": r["gap"],
                            "gap_value": r["gap_value"], "gap_fatigue": r["gap_fatigue"], "se": r["gap_se"]})
    res = pd.DataFrame(out)
    res.to_csv(PROC / "sensitivity_lambda_floor.csv", index=False)
    for s in seasons:
        print(f"\n{s}: gap (value part / fatigue part)")
        t = res[res["season"] == s]
        piv = t.assign(txt=t.apply(lambda r: f"{r['gap']:.1f} ({r['gap_value']:.1f}/{r['gap_fatigue']:.1f})", axis=1)) \
               .pivot(index="lambda", columns="floor", values="txt")
        print(piv.to_string())


if __name__ == "__main__":
    main()
