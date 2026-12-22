"""Regression test: the published baseline numbers must keep reproducing.
Run from the repo root:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gap import season_gap  # noqa: E402

PROC = ROOT / "data" / "processed"
# season: (gap, value part, fatigue part), Table 1 of the paper
TABLE1 = {"2024-25": (9.0, 0.5, 8.5), "2025-26": (5.5, 4.8, 0.7)}


@pytest.mark.parametrize("season", list(TABLE1))
def test_table1_from_committed_results(season):
    r = season_gap(pd.read_csv(PROC / f"NYK_{season}_optimizer_results_lam8.0.csv"))
    gap, value, fatigue = TABLE1[season]
    assert r["games"] == 82
    assert r["gap"] == pytest.approx(gap, abs=0.06)
    assert r["gap_value"] == pytest.approx(value, abs=0.06)
    assert r["gap_fatigue"] == pytest.approx(fatigue, abs=0.06)


@pytest.mark.parametrize("season,prior", [("2024-25", None), ("2025-26", "2024-25")])
def test_resolve_matches_committed_results(season, prior):
    """Re-solving every game from the raw ratings gives the committed minutes."""
    from optimize_rotation import prep_season
    from sensitivity import run
    new = run(prep_season(season, prior_season_label=prior), season, 8.0, 20.0)
    old = pd.read_csv(PROC / f"NYK_{season}_optimizer_results_lam8.0.csv")
    assert len(new) == len(old)
    assert (new["optimal_minutes"].to_numpy() - old["optimal_minutes"].to_numpy()).__abs__().max() < 0.05
