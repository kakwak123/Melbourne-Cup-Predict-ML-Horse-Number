"""A 12-Cup price corpus, built from three sources, in the shape src.strategies.settle consumes.

Why this module exists: every conclusion in this repo rested on six Cups (2020-2025), the only
years Betfair publishes BSP for. Six races cannot separate a real edge from noise. Betfair's
archive 404s outside that window, so the sample was extended a different way.

Sources, in precedence order per year:
  bsp   data/market/cup_bsp.csv                     2020-2025, real win and place BSP
  sp    data/historical/melbourne_cup_<year>.csv    bookmaker SP; used for 2012-2015 and 2017
  board data/raceday/melbourne_cup_2026_raceday.csv 2026 race-morning board

Corrected 2026-12-01: the sp line said "nine years of real bookmaker SP". Nine historical files
have a complete odds column (2012-2015, 2017, 2020-2023), but 2021-2023 were written by the
legacy create_data_from_format.py, whose own docstring calls those fields made up, and 2023 is
rejected by mapping_is_sound(). 2020-2022 are superseded by BSP. Only 2012-2015 and 2017 are
used, so only those five years are relied on as a real book.

Corrected 2026-12-02: the note above repeated create_data_from_format.py's docstring. Only the
2023 file is still that script's output (it alone has its margin/penalty columns). The "Clean
data" commit (ad20f60) overwrote 2021 and 2022 with process_raw_data.py output, which has real
fields and no margin/penalty columns. Age, wins, places and recent race times there are still
np.random filler. None of this changes a result: 2021-2022 are superseded by BSP either way.

The `odds` column in data/historical/ was previously assumed synthetic. It is not: Prince Of
Penzance 2015 prices at $101, Fiorente 2013 at $7, Rekindling 2017 at $15, and per-year overrounds
fall between 1.08 and 1.18 — a real book. Only that column is taken from historical/. Finishing
positions come from data/verified/, because historical/ has demonstrably wrong placings (it lists
the wrong third placegetter in 2023).

Five years differ by one runner between the two files. Every one is a non-placegetter that failed
to complete (Verema 2013, Red Cadeaux 2015, Anthony Van Dyck 2020, Interpretation 2022) plus a
2023 scratching. `_assert_no_placegetter_dropped` enforces that this stays true rather than
trusting it.

Place prices are real only for BSP years. For sp and board years they are DERIVED from the win
market via Plackett-Luce top-three probabilities, so every place figure on those years is an
estimate and must be labelled as one wherever it is reported.
"""

import glob
import os
import sys
from difflib import SequenceMatcher
from typing import Dict, List

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plackett_luce import top3_probs
from src.validate import _norm_name

VERIFIED_GLOB = "data/verified/melbourne_cup_*.csv"
HISTORICAL_GLOB = "data/historical/melbourne_cup_*.csv"
BSP_PATH = "data/market/cup_bsp.csv"
RACEDAY_2026 = "data/raceday/melbourne_cup_2026_raceday.csv"

COLUMNS = ["year", "horse_number", "horse_name", "finishing_position",
           "bsp", "place_bsp", "price_source"]
MIN_FIELD = 17          # src.strategies.strategy_bets refuses smaller fields


def _read_glob(pattern: str) -> pd.DataFrame:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no files matched {pattern}; run from the repo root")
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def derive_place_bsp(win_prices: np.ndarray) -> np.ndarray:
    """Place prices implied by the win market, for years with no recorded place market.

    _prices() recovers P(top three) as 3 * (1/place_bsp) / sum(1/place_bsp). top3_probs already
    sums to 3, so storing 1/P(top three) round-trips exactly.
    """
    pw = (1.0 / win_prices) / (1.0 / win_prices).sum()
    return 1.0 / top3_probs(pw)


MAPPING_TOLERANCE = 0.85    # difflib ratio below which two names are different horses


def mapping_is_sound(hist_year: pd.DataFrame, ver_year: pd.DataFrame) -> bool:
    """Do historical and verified agree on which horse carries which saddlecloth number?

    This is the load-bearing check for the SP extension. Historical 2023 attaches numbers to the
    wrong horses entirely (22 of 23 disagree with verified), so its odds would price the wrong
    runners. Genuine spelling drift is tolerated: 2015 has ALMOONQITH/ALMOONQUITH and GRAND
    MARSHAL/MARSHALL, which are the same horses spelled two ways.
    """
    m = hist_year[["horse_number", "horse_name"]].merge(
        ver_year[["horse_number", "horse_name"]], on="horse_number", suffixes=("_h", "_v"))
    if m.empty:
        return False
    for a, b in zip(m["horse_name_h"], m["horse_name_v"]):
        na, nb = _norm_name(a), _norm_name(b)
        if na != nb and SequenceMatcher(None, na, nb).ratio() < MAPPING_TOLERANCE:
            return False
    return True


def complete_sp_years(historical: pd.DataFrame, verified: pd.DataFrame = None) -> List[int]:
    """Years whose `odds` column is a plausible book AND whose numbering matches verified."""
    out = []
    for year, g in historical.groupby("year"):
        if not (g["odds"].notna().all() and (1.0 / g["odds"]).sum() > 1.0):
            continue
        if verified is not None and not mapping_is_sound(g, verified[verified["year"] == year]):
            continue
        out.append(int(year))
    return sorted(out)


def _assert_no_placegetter_dropped(verified: pd.DataFrame, priced_numbers: set, year: int) -> None:
    dropped = verified[~verified["horse_number"].isin(priced_numbers)]
    lost = dropped[dropped["finishing_position"] <= 3]
    if not lost.empty:
        names = ", ".join(f"#{r.horse_number} {r.horse_name}" for r in lost.itertuples())
        raise ValueError(f"{year}: dropped a top-three finisher for want of a price: {names}")


def _year_frame(verified: pd.DataFrame, prices: pd.DataFrame, year: int, source: str,
                place_col: str = None) -> pd.DataFrame:
    """Inner-join one year's verified result to its prices and shape it like build_frame()."""
    _assert_no_placegetter_dropped(verified, set(prices["horse_number"]), year)
    f = verified.merge(prices, on="horse_number", how="inner")
    if len(f) < MIN_FIELD:
        raise ValueError(f"{year}: only {len(f)} priced runners, need >= {MIN_FIELD}")
    f["place_bsp"] = (f[place_col] if place_col
                      else derive_place_bsp(f["bsp"].to_numpy()))
    f["price_source"] = source
    return f[COLUMNS]


def load_all(include_2026: bool = True) -> pd.DataFrame:
    """Every Cup for which a real price source and a real result both exist."""
    verified = _read_glob(VERIFIED_GLOB)
    historical = _read_glob(HISTORICAL_GLOB)
    bsp = pd.read_csv(BSP_PATH)

    frames, claimed = [], set()

    for year, g in bsp.groupby("year"):
        year = int(year)
        prices = g[["horse_number", "bsp", "place_bsp"]].rename(
            columns={"place_bsp": "_place"})
        frames.append(_year_frame(verified[verified["year"] == year], prices, year,
                                  "bsp", place_col="_place"))
        claimed.add(year)

    for year in complete_sp_years(historical, verified):
        if year in claimed:                      # BSP is the better source; skip the SP copy
            continue
        g = historical[historical["year"] == year]
        prices = g[["horse_number", "odds"]].rename(columns={"odds": "bsp"})
        frames.append(_year_frame(verified[verified["year"] == year], prices, year, "sp"))
        claimed.add(year)

    if include_2026 and os.path.exists(RACEDAY_2026):
        frames.append(_raceday_2026())

    out = pd.concat(frames, ignore_index=True).sort_values(
        ["year", "horse_number"], kind="stable").reset_index(drop=True)
    if out["bsp"].isna().any() or out["place_bsp"].isna().any():
        raise ValueError("null price survived the join")
    return out


def _raceday_2026() -> pd.DataFrame:
    """2026 from the race-morning board. Only the first four placings are published; settle()
    reads nothing below third, and the filler positions are kept strictly above it."""
    d = pd.read_csv(RACEDAY_2026)
    known = d["finishing_position"].notna()
    if sorted(d.loc[known, "finishing_position"]) != [1.0, 2.0, 3.0, 4.0]:
        raise ValueError("2026: expected exactly the first four placings to be known")
    d.loc[~known, "finishing_position"] = np.arange(5, 5 + int((~known).sum()), dtype=float)
    d["year"] = 2026
    d["bsp"] = d["board_price"]
    d["place_bsp"] = derive_place_bsp(d["bsp"].to_numpy())
    d["price_source"] = "board"
    return d[COLUMNS]


def source_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per Cup: field size, price source, and the winner's market rank."""
    rows = []
    for year, g in frame.groupby("year"):
        g = g.sort_values("bsp", kind="stable").reset_index(drop=True)
        winner = g.index[g["finishing_position"] == 1][0]
        rows.append({"year": int(year), "runners": len(g),
                     "price_source": g["price_source"].iloc[0],
                     "winner": g.loc[winner, "horse_name"],
                     "winner_price": round(float(g.loc[winner, "bsp"]), 2),
                     "winner_market_rank": int(winner) + 1})
    return pd.DataFrame(rows)


def main() -> None:
    frame = load_all()
    print(source_summary(frame).to_string(index=False))
    print(f"\n{frame['year'].nunique()} Cups, {len(frame)} runners")
    print(frame.groupby("price_source")["year"].nunique().to_string())


if __name__ == "__main__":
    main()
