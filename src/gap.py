"""
Real-versus-optimal gap, exactly as defined in the paper (Equation 1 and Table 1).

Objective for one game, over every player who appeared:
    sum_i c_i * m_i  -  lambda * sum_i w_i * (m_i / 48)^2
with c_i = value_per48 / 48 and w_i = (load_i + 20) / (max_j load_j + 20).
Garbage-time players (under 4 real minutes) keep their real minutes in both
the real and the optimal rotation, so they add the same amount to both and
cancel out of the gap. This definition reproduces Table 1 of the paper.

gap = objective(optimal) - objective(real), split into a value part and a
fatigue part. Works on any results table with the columns written by
optimize_rotation.run_season, so it can score the baseline coefficient and
any learned coefficient the same way.
"""
import numpy as np
import pandas as pd

MAX_MIN = 48.0
FATIGUE_FLOOR = 20.0
GARBAGE_TIME_MINUTES = 4.0


def game_objectives(g, lam, floor=FATIGUE_FLOOR):
    if not (g["actual_minutes"].to_numpy() >= GARBAGE_TIME_MINUTES).any():
        return None
    c = g["value_per48"].to_numpy() / 48.0
    load = g["trailing_load_7g"].to_numpy()
    w = (load + floor) / (load.max() + floor + 1e-6)
    real = g["actual_minutes"].to_numpy()
    opt = g["optimal_minutes"].to_numpy()
    v_real, v_opt = float(c @ real), float(c @ opt)
    f_real = float(lam * (w * (real / MAX_MIN) ** 2).sum())
    f_opt = float(lam * (w * (opt / MAX_MIN) ** 2).sum())
    return v_real - f_real, v_opt - f_opt, v_opt - v_real, f_real - f_opt


def season_gap(results, lam=None, floor=FATIGUE_FLOOR):
    rows = []
    for gid, g in results.groupby("game_id"):
        l = float(g["lambda"].iloc[0]) if lam is None else lam
        out = game_objectives(g, l, floor)
        if out is not None:
            rows.append(out)
    a = np.array(rows)
    return {
        "games": len(a),
        "objective_real": a[:, 0].mean(),
        "objective_optimal": a[:, 1].mean(),
        "gap": (a[:, 1] - a[:, 0]).mean(),
        "gap_value": a[:, 2].mean(),
        "gap_fatigue": a[:, 3].mean(),
        "gap_se": (a[:, 1] - a[:, 0]).std(ddof=1) / np.sqrt(len(a)),
    }
