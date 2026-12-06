"""Regression tests for the legacy DataPreprocessor.clean_data under pandas 3.

pandas 3 enables Copy-on-Write, so `df[col].fillna(..., inplace=True)` no longer
writes back into `df`, and text columns get the "str" dtype instead of object.
"""

import io
import json

import numpy as np
import pandas as pd
import pytest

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


# Added 2026-12-07 (AGY audit): the test above passes on the pre-pandas-3 code too, because the
# second parsing pass in clean_data turns the strings into the same lists. The two tests below
# fail if the `dtype == 'object'` gate or `eval` comes back.

def test_strings_are_parsed_even_when_the_first_row_is_missing():
    """pandas 3 reads this column as "str", not object. With the old dtype gate the JSON pass was
    skipped, and the second pass only runs when row 0 is a string, so rows 1-2 stayed unparsed
    and fell back to the 120.0 default."""
    csv = CSV.replace('"[120.0, 121.0]"', "")
    df = DataPreprocessor().clean_data(pd.read_csv(io.StringIO(csv)))
    assert df.loc[1, "recent_race_times"] == [119.5, 122.0]
    assert np.isclose(df.loc[1, "avg_recent_time"], 120.75)
    assert np.isclose(df.loc[2, "avg_recent_time"], 121.0)


def test_a_data_file_cannot_run_code(tmp_path):
    """A JSON string survives json.loads as a str and reaches the second pass; it must be parsed
    with ast.literal_eval, never eval."""
    marker = tmp_path / "ran"
    payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"
    df = pd.DataFrame({"year": [2020, 2020], "horse_number": [1, 2], "horse_name": ["A", "B"],
                       "age": [5, 6], "weight": [53.0, 55.0], "barrier": [1, 2],
                       "odds": [4.5, 11.0],
                       "recent_race_times": [json.dumps(payload), "[119.5, 122.0]"]})
    with pytest.raises(ValueError):
        DataPreprocessor().clean_data(df)
    assert not marker.exists()
