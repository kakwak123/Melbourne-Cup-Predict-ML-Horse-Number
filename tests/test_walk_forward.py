"""The load-bearing property of the walk-forward analysis: no year informs its own bet."""

import numpy as np
import pandas as pd
import pytest

from scripts.walk_forward import sel_hit_rate, sel_mean, sel_median, summarise_wf, walk_forward

SELECTORS = [sel_mean, sel_median, sel_hit_rate]


def matrix(seed=0, n_shapes=40, years=(2012, 2013, 2014, 2015, 2017, 2020)):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.gamma(1.2, 90, size=(n_shapes, len(years))),
                        index=[f"shape {i}" for i in range(n_shapes)], columns=list(years))


@pytest.mark.parametrize("selector", SELECTORS)
def test_test_year_cannot_influence_its_own_pick(selector):
    """Corrupt one held-out year's returns; the shape chosen for it must not move."""
    m = matrix()
    base = walk_forward(m, selector).set_index("test_year")["shape"]
    for year in list(m.columns)[1:]:
        tampered = m.copy()
        tampered[year] = tampered[year].to_numpy()[::-1] * 7.5
        got = walk_forward(tampered, selector).set_index("test_year")["shape"]
        assert got[year] == base[year], f"{year}: its own result changed its pick"


@pytest.mark.parametrize("selector", SELECTORS)
def test_later_years_never_affect_earlier_picks(selector):
    """Editing the final Cup must leave every earlier held-out pick untouched."""
    m = matrix(seed=3)
    base = walk_forward(m, selector).set_index("test_year")["shape"]
    tampered = m.copy()
    tampered[m.columns[-1]] = 10_000.0
    got = walk_forward(tampered, selector).set_index("test_year")["shape"]
    earlier = list(base.index)[:-1]
    assert [got[y] for y in earlier] == [base[y] for y in earlier]


@pytest.mark.parametrize("selector", SELECTORS)
def test_one_row_per_held_out_year(selector):
    m = matrix()
    assert list(walk_forward(m, selector)["test_year"]) == list(m.columns)[1:]


def test_shapes_that_do_not_fit_a_year_are_never_chosen_for_it():
    m = matrix(seed=5)
    m.iloc[0] = np.nan                      # a shape that fits no year
    m.iloc[1, -1] = np.nan                  # fits every year but the last
    m.iloc[1, :-1] = 1e6                    # and would otherwise dominate selection
    wf = walk_forward(m, sel_mean)
    assert "shape 0" not in set(wf["shape"])
    assert wf.set_index("test_year").loc[m.columns[-1], "shape"] != "shape 1"


def test_summarise_reports_median_and_hit_rate_not_just_mean():
    """A single freak year must not be able to disguise itself as a good record."""
    wf = pd.DataFrame({"test_year": range(5), "shape": ["s"] * 5,
                       "returned": [0.0, 0.0, 0.0, 0.0, 5000.0]})
    s = summarise_wf(wf)
    assert s["mean"] > 100 and s["median"] == 0.0 and s["hit_rate"] == pytest.approx(0.2)
