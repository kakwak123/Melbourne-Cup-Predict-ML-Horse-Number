"""Regression tests for the legacy DataPreprocessor.clean_data under pandas 3.

pandas 3 enables Copy-on-Write, so `df[col].fillna(..., inplace=True)` no longer
writes back into `df`, and text columns get the "str" dtype instead of object.
"""

import io

import numpy as np
import pandas as pd

from src.data_fetch import DataPreprocessor

CSV = """year,horse_number,horse_name,age,weight,barrier,odds,recent_race_times
2020,1,A,5,53.0,1,4.5,"[120.0, 121.0]"
2020,2,B,6,55.0,2,,"[119.5, 122.0]"
2020,3,C,,57.0,3,11.0,"[121.0]"
"""


def _clean():
    return DataPreprocessor().clean_data(pd.read_csv(io.StringIO(CSV)))


def test_missing_odds_and_age_are_filled_with_the_median():
    df = _clean()
    for col in ("odds", "odds_probability", "log_odds", "age"):
        assert not df[col].isna().any(), col
    assert df.loc[1, "odds"] == 7.75          # median of 4.5 and 11.0
    assert df.loc[2, "age"] == 5.5            # median of 5 and 6


def test_recent_race_times_strings_are_parsed_to_lists():
    df = _clean()
    assert df.loc[0, "recent_race_times"] == [120.0, 121.0]
    assert np.isclose(df.loc[0, "avg_recent_time"], 120.5)
