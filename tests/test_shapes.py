import numpy as np
import pandas as pd
import pytest

from src.shapes import STAKE, Shape, all_shapes, materialise
from src.strategies import SCENARIOS, _prices


def frame(n=23):
    """A field priced 5, 6, 7 ... so market rank equals row order."""
    return pd.DataFrame({"horse_number": range(1, n + 1),
                         "bsp": [5.0 + i for i in range(n)],
                         "finishing_position": range(1, n + 1)})


def staked(bets):
    return sum(stake for _, _, stake in bets)


@pytest.mark.parametrize("n", [21, 22, 23, 24])
@pytest.mark.parametrize("kind", ["win", "place", "ew"])
@pytest.mark.parametrize("staking", ["equal", "dutch"])
def test_every_shape_stakes_exactly_one_hundred(n, kind, staking):
    for lo in range(1, n + 1):
        for hi in range(lo, n + 1):
            bets = materialise(Shape(kind, lo, hi, staking), frame(n))
            assert staked(bets) == pytest.approx(STAKE)


def test_bands_outside_the_field_do_not_materialise():
    assert materialise(Shape("win", 1, 30), frame(23)) == []
    assert materialise(Shape("win", 0, 5), frame(23)) == []
    assert materialise(Shape("win", 9, 3), frame(23)) == []


def test_each_way_is_half_win_half_place_on_the_same_runners():
    bets = materialise(Shape("ew", 4, 6), frame())
    wins = [b for b in bets if b[0] == "win"]
    places = [b for b in bets if b[0] == "place"]
    assert {b[1] for b in wins} == {b[1] for b in places} == {(3,), (4,), (5,)}
    assert staked(wins) == pytest.approx(STAKE / 2)
    assert staked(places) == pytest.approx(STAKE / 2)


def test_dutch_staking_equalises_the_return():
    f = frame()
    bets = materialise(Shape("win", 5, 10, "dutch"), f)
    prices = f.sort_values("bsp")["bsp"].to_numpy()
    payouts = [stake * prices[ranks[0]] for _, ranks, stake in bets]
    assert np.allclose(payouts, payouts[0])


def priced_frame(n=23):
    """frame() plus a place market flatter than the win market, as real place markets are."""
    f = frame(n)
    f["place_bsp"] = 1.0 + (f["bsp"] - 1.0) / 4.0
    return f


def settled_payouts(bets, f, scenario):
    """What each bet pays if its runner collects, at the prices settle() actually uses."""
    g = f.sort_values("bsp", kind="stable").reset_index(drop=True)
    _, win_price, place_price = _prices(g, SCENARIOS[scenario])
    price = {"win": win_price, "place": place_price}
    return np.array([stake * price[kind][ranks[0]] for kind, ranks, stake in bets])


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_dutch_win_equalises_the_settled_return(scenario):
    bets = materialise(Shape("win", 4, 11, "dutch"), priced_frame())
    payouts = settled_payouts(bets, priced_frame(), scenario)
    assert np.allclose(payouts, payouts[0])


@pytest.mark.parametrize("kind", ["place", "ew"])
def test_dutch_place_legs_are_weighted_by_win_price_and_do_not_equalise(kind):
    """Documents src/shapes.py: dutch always weights by 1/bsp (win), so place returns differ."""
    f = priced_frame()
    bets = [b for b in materialise(Shape(kind, 6, 11, "dutch"), f) if b[0] == "place"]
    bsp = f.sort_values("bsp")["bsp"].to_numpy()
    stake_x_win_price = [stake * bsp[ranks[0]] for _, ranks, stake in bets]
    assert np.allclose(stake_x_win_price, stake_x_win_price[0])
    payouts = settled_payouts(bets, f, "exchange")
    assert not np.allclose(payouts, payouts[0])


def test_equal_staking_does_not_equalise_the_return():
    f = frame()
    bets = materialise(Shape("win", 5, 10, "equal"), f)
    prices = f.sort_values("bsp")["bsp"].to_numpy()
    payouts = [stake * prices[ranks[0]] for _, ranks, stake in bets]
    assert not np.allclose(payouts, payouts[0])


def test_trifecta_is_a_single_boxed_bet_over_the_band():
    bets = materialise(Shape("tri", 6, 10), frame())
    assert len(bets) == 1
    kind, ranks, stake = bets[0]
    assert kind == "tri" and ranks == (5, 6, 7, 8, 9) and stake == pytest.approx(STAKE)


def test_ranks_are_zero_based_and_contiguous():
    """settle() indexes the bsp-sorted field, so rank 1 must become index 0."""
    bets = materialise(Shape("win", 1, 3), frame())
    assert sorted(r[0] for _, r, _ in bets) == [0, 1, 2]


def test_all_shapes_covers_the_new_kinds_and_is_deduplicated():
    shapes = all_shapes(24)
    kinds = {s.kind for s in shapes}
    assert kinds == {"win", "place", "ew", "tri"}
    assert {s.staking for s in shapes if s.kind != "tri"} == {"equal", "dutch"}
    assert len(shapes) == len(set(shapes))
    # Trifecta boxes stay within a sane size range.
    assert {s.width for s in shapes if s.kind == "tri"} <= set(range(3, 9))


def test_label_is_stable_and_unique_per_shape():
    shapes = all_shapes(24)
    assert len({s.label() for s in shapes}) == len(shapes)
