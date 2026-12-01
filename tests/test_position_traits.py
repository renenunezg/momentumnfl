"""Position traits must never read the week being rated, the frozen grade
model must refuse a season it was developed on, and a contract surplus charges
the acquirer only the cash it would owe."""

import numpy as np
import pandas as pd
import pytest

from backend.players.adjust import adjust_rate
from backend.players.contracts import acquirer_schedule
from backend.players.grade import WEIGHT_COLUMNS, GradeModel, validate_grade_model
from backend.players.value import fair_values


def _games() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": ["g1", "g2", "g3"],
            "model_week": [1, 2, 3],
            "home_team": ["A", "A", "A"],
            "away_team": ["B", "B", "B"],
            "completed": [True, True, True],
        }
    )


def test_opponent_adjustment_uses_only_earlier_weeks():
    # Against B: a 1.0 rate in week 1, 0.0 in week 2, 1.0 in week 3. Against C
    # (the league's other opponent): 0.0 every week.
    events = pd.DataFrame(
        {
            "game_id": ["g1", "g2", "g3", "g1", "g2", "g3"],
            "opponent": ["B", "B", "B", "C", "C", "C"],
            "numerator": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "denominator": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    adjusted = adjust_rate(events, _games())
    # Week 1 has no prior evidence and is untouched.
    assert adjusted.loc[0, "numerator"] == 1.0
    # Week 2 against B: B allowed 1.0 through week 1, the league 0.5, so the
    # 0.0 numerator is marked up by 0.5. Week 3's result plays no part.
    assert adjusted.loc[1, "numerator"] == pytest.approx(-0.5)
    # Week 3 against B: B allowed 0.5 through week 2, the league 0.25.
    assert adjusted.loc[2, "numerator"] == pytest.approx(1.0 - 0.25)
    # Re-running with week 3 removed leaves weeks 1 and 2 identical.
    earlier = adjust_rate(events[events["game_id"].ne("g3")], _games())
    assert (
        earlier["numerator"].tolist()
        == adjusted.loc[[0, 1, 3, 4], "numerator"].tolist()
    )


def test_grade_model_refuses_a_season_it_was_developed_on():
    weights = pd.DataFrame(columns=WEIGHT_COLUMNS)
    model = GradeModel(weights=weights, dev_seasons=[2016, 2024])
    validate_grade_model(model, 2025)
    with pytest.raises(ValueError):
        validate_grade_model(model, 2024)
    with pytest.raises(ValueError):
        validate_grade_model(
            GradeModel(weights=weights, dev_seasons=[2016], model_version="other"), 2025
        )


def test_bootstrap_spearman_matches_the_published_definition():
    """The evaluation bootstrap ranks thousands of resamples at once; each must
    equal the backtest's pairwise-complete Spearman, including missing values,
    ties and the minimum sample."""
    from backend.players import backtest
    from backend.players.evaluation import _row_spearman

    rng = np.random.default_rng(3)
    x = rng.integers(0, 6, (40, 30)).astype(float)
    y = rng.normal(size=(40, 30))
    x[rng.random(x.shape) < 0.2] = np.nan
    y[rng.random(y.shape) < 0.2] = np.nan
    expected = [
        backtest._spearman(pd.Series(a), pd.Series(b))
        for a, b in zip(x, y, strict=True)
    ]
    assert np.allclose(
        _row_spearman(x, y, backtest.MIN_PAIR_PLAYERS), expected, equal_nan=True
    )


def test_contract_surplus_charges_the_acquirer_only_its_cash_and_cuts_when_cheaper():
    rows = pd.DataFrame(
        {
            "gsis_id": "p",
            "is_active": True,
            "season": [2026, 2027, 2030],
            "base_salary": [12.25, 27.25, 50.0],
            "guaranteed_salary": [12.25, 18.3, 0.0],
            "cash_paid": [35.25, 37.25, 0.0],
        }
    )
    schedule = acquirer_schedule(rows, 2026, 9)
    assert schedule["season"].tolist() == [2026, 2027]
    assert np.allclose(schedule["cash"], [6.125, 37.25])
    assert np.allclose(schedule["guaranteed"], [6.125, 18.3])

    worth = np.array([[2.0, 1.0, 0.5], [3.0, 3.0, 0.0]])
    cash = np.array([[1.0, 3.0, 3.0], [1.0, 1.0, 0.0]])
    guaranteed = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(fair_values(worth, cash, guaranteed, 0.0), [0.0, 4.0])


def test_form_is_last_three_credited_games_less_season_mean_from_four_games():
    from backend.players import EPA_TRAIT
    from backend.players.pipeline import form_values

    epa = {"hot": [0.0, 1.0, 2.0, 6.0, 7.0], "short": [5.0, 5.0, 5.0]}
    frames = pd.DataFrame(
        [
            {
                "athlete_id": athlete,
                "game_id": f"g{week}",
                "model_week": week,
                "trait": EPA_TRAIT,
                "numerator": value,
            }
            for athlete, values in epa.items()
            for week, value in enumerate(values, start=1)
        ]
        + [  # another trait's frame never enters form
            {
                "athlete_id": "hot",
                "game_id": "g5",
                "model_week": 5,
                "trait": "qb.other",
                "numerator": 99.0,
            }
        ]
    )
    out = form_values(frames, [3, 4, 5]).set_index(["athlete_id", "week"])["value"]
    # Three games is not enough; the four-game player is measured from week 4.
    assert set(out.index) == {("hot", 4), ("hot", 5)}
    assert out[("hot", 4)] == pytest.approx(3.0 - 2.25)
    assert out[("hot", 5)] == pytest.approx(5.0 - 3.2)
