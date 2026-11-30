import numpy as np
import pandas as pd
import pytest

from src import predict_cup
from src.features import add_race_features
from tests.test_evaluate import synthetic


def lineup(n=10, odds=None):
    rng = np.random.default_rng(3)
    return pd.DataFrame({
        "horse_number": range(1, n + 1),
        "horse_name": [f"H{i}" for i in range(1, n + 1)],
        "barrier": rng.permutation(n) + 1,
        "weight": rng.normal(54, 2, n),
        "odds": odds if odds is not None else rng.uniform(3, 60, n),
    })


def test_probabilities_sum_correctly():
    out = predict_cup.predict_lineup(lineup(), synthetic())
    assert out["p_win"].sum() == pytest.approx(1.0)
    assert out["p_top3"].sum() == pytest.approx(3.0, abs=1e-9)
    assert out["model"].nunique() == 1


def test_lineup_with_missing_odds_raises():
    odds = [5.0] * 9 + [np.nan]
    with pytest.raises(ValueError, match="H10"):
        predict_cup.predict_lineup(lineup(odds=odds), synthetic())


def test_lineup_with_odds_of_one_raises():
    odds = [5.0] * 9 + [1.0]
    with pytest.raises(ValueError, match="H10"):
        predict_cup.predict_lineup(lineup(odds=odds), synthetic())


def races(market_is_truth, years=range(2006, 2026), n=24, seed=1):
    """Plackett-Luce races. If market_is_truth, BSP is exactly 1/p_true and weight/barrier
    are noise; otherwise BSP is noise and weight drives the result."""
    rng = np.random.default_rng(seed)
    rows = []
    for y in years:
        w = rng.normal(54, 2, n)
        b = rng.permutation(n) + 1
        strength = rng.normal(0, 1.5, n) if market_is_truth else -1.5 * (w - 54) / 2
        p_true = np.exp(strength) / np.exp(strength).sum()
        pos = np.argsort(np.argsort(-(strength - np.log(-np.log(rng.random(n)))))) + 1
        bsp = 1.0 / p_true if market_is_truth else rng.uniform(3, 60, n)
        for i in range(n):
            rows.append(dict(year=y, horse_number=i + 1, weight=w[i], barrier=b[i],
                             finishing_position=pos[i], bsp=bsp[i]))
    return add_race_features(pd.DataFrame(rows))


def test_choose_model_keeps_market_when_odds_are_the_truth():
    assert predict_cup.choose_model(races(market_is_truth=True)) == "market"


def test_choose_model_picks_combined_when_weight_beats_noisy_odds():
    assert predict_cup.choose_model(races(market_is_truth=False)) == "combined"


def test_choose_model_only_scores_market_years(monkeypatch):
    df = races(market_is_truth=True)
    df.loc[df.year < 2015, "bsp"] = np.nan
    df = add_race_features(df.drop(columns=["w_z", "b_z", "log_mkt"]))
    seen = []
    real_logo, real_market = predict_cup.logo_pl, predict_cup.market_scores
    monkeypatch.setattr(predict_cup, "logo_pl",
                        lambda d, cols: seen.append(set(d.year)) or real_logo(d, cols))
    monkeypatch.setattr(predict_cup, "market_scores",
                        lambda d: seen.append(set(d.year)) or real_market(d))
    assert predict_cup.choose_model(df) == "market"
    assert seen == [set(range(2015, 2026))] * 2


def test_predict_lineup_uses_the_chosen_model():
    lu = lineup(n=24)
    market = predict_cup.predict_lineup(lu, races(market_is_truth=True))
    assert (market["model"] == "market").all()
    combined = predict_cup.predict_lineup(lu, races(market_is_truth=False))
    assert (combined["model"] == "combined").all()
    p_mkt = dict(zip(market["horse_number"], market["p_win"]))
    p_cmb = dict(zip(combined["horse_number"], combined["p_win"]))
    assert max(abs(p_mkt[k] - p_cmb[k]) for k in p_mkt) > 1e-3
