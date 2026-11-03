import numpy as np
import pandas as pd
import pytest

from src.market_history import (MIN_FIELD, _assert_no_placegetter_dropped, complete_sp_years,
                                derive_place_bsp, mapping_is_sound)


def _runners(names, numbers=None):
    numbers = numbers or list(range(1, len(names) + 1))
    return pd.DataFrame({"horse_number": numbers, "horse_name": names})


def test_mapping_is_sound_accepts_identical_numbering():
    names = ["AMERICAIN", "DUNADEN (FR)", "GREEN MOON"]
    assert mapping_is_sound(_runners(names), _runners(names))


def test_mapping_is_sound_tolerates_spelling_drift():
    """2015 really does spell the same horses two ways in the two files."""
    hist = _runners(["ALMOONQITH (USA)", "GRAND MARSHAL (GB)"])
    ver = _runners(["ALMOONQUITH", "GRAND MARSHALL"])
    assert mapping_is_sound(hist, ver)


def test_mapping_is_sound_rejects_scrambled_numbering():
    """The 2023 failure mode: numbers attached to entirely different horses."""
    hist = _runners(["VAUBAN", "GOLD TRIP", "ALENQUER"])
    ver = _runners(["ALENQUER", "VAUBAN", "GOLD TRIP"])
    assert not mapping_is_sound(hist, ver)


def test_complete_sp_years_drops_incomplete_and_scrambled():
    names = ["A", "B", "C"]
    historical = pd.concat([
        _runners(names).assign(year=2012, odds=[2.0, 3.0, 4.0]),      # overround 1.08, sound
        _runners(names).assign(year=2013, odds=[2.0, np.nan, 4.0]),   # a missing price
        _runners(["X", "Y", "Z"]).assign(year=2014, odds=[2.0, 3.0, 4.0]),  # scrambled names
    ], ignore_index=True)
    verified = pd.concat([_runners(names).assign(year=y) for y in (2012, 2013, 2014)],
                         ignore_index=True)
    assert complete_sp_years(historical, verified) == [2012]


def test_complete_sp_years_drops_implausible_book():
    """An overround below 1 means the odds column is not a real book."""
    names = ["A", "B"]
    historical = _runners(names).assign(year=2016, odds=[50.0, 60.0])
    verified = _runners(names).assign(year=2016)
    assert complete_sp_years(historical, verified) == []


def test_derive_place_bsp_round_trips_to_top_three_probability():
    """_prices() recovers P(top 3) as 3 * (1/place_bsp) / sum(1/place_bsp); it must sum to 3."""
    prices = np.array([2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    implied = 1.0 / derive_place_bsp(prices)
    assert implied.sum() == pytest.approx(3.0, rel=1e-9)
    assert np.all(implied > 0) and np.all(implied <= 1.0 + 1e-9)
    # A shorter price must never have a smaller chance of placing.
    assert np.all(np.diff(implied) <= 1e-12)


def test_assert_no_placegetter_dropped_allows_unpriced_also_rans():
    """Red Cadeaux 2015 and friends broke down and carry no price; dropping them is fine."""
    verified = pd.DataFrame({"horse_number": [1, 2, 3, 9],
                             "horse_name": ["W", "P", "T", "RED CADEAUX"],
                             "finishing_position": [1, 2, 3, 24]})
    _assert_no_placegetter_dropped(verified, {1, 2, 3}, 2015)


def test_assert_no_placegetter_dropped_rejects_lost_placegetter():
    verified = pd.DataFrame({"horse_number": [1, 2, 3],
                             "horse_name": ["W", "P", "T"],
                             "finishing_position": [1, 2, 3]})
    with pytest.raises(ValueError, match="top-three finisher"):
        _assert_no_placegetter_dropped(verified, {1, 2}, 2020)


def test_min_field_matches_the_strategy_engine():
    from src.strategies import strategy_bets
    with pytest.raises(ValueError):
        strategy_bets(MIN_FIELD - 1)
    strategy_bets(MIN_FIELD)
