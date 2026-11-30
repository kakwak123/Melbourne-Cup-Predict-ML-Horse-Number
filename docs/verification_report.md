# Verification report: Melbourne Cup results

Verified files in `data/verified/` were built from the field table on each year's Wikipedia page
(`https://en.wikipedia.org/wiki/{year}_Melbourne_Cup`, wikitext). No value was copied from
`data/historical`. Scratched horses are excluded. Runners without a numeric placing on Wikipedia
(DNF, FF) are given the last position (equal to the number of runners), since each year has exactly one
and the numbered placings fill 1..n-1. Reproduce the counts with `python scripts/compare_historical.py`.

| year | verified | mismatches vs old CSV | note |
|------|----------|-----------------------|------|
| 2010 | yes | 23 | 22 barriers differ; 1 runner missing from old CSV |
| 2011 | yes | 10 | barriers differ |
| 2012 | yes | 1 | one weight (53.5 vs 54.0) |
| 2013 | yes | 1 | one runner (Verema) missing from old CSV |
| 2014 | yes | 20 | barriers differ |
| 2015 | yes | 3 | Red Cadeaux missing from old CSV; two name spellings |
| 2016 | not verified | not verified | dropped, see below |
| 2017 | yes | 4 | four barriers differ |
| 2018 | not verified | not verified | dropped, see below |
| 2019 | yes | 1 | one name differs (Il Paradiso) |
| 2020 | yes | 7 | 6 barriers differ; 1 runner missing from old CSV |
| 2021 | yes | 9 | finishing positions differ |
| 2022 | yes | 12 | 11 barriers differ; 1 runner missing from old CSV |
| 2023 | yes | 82 | barriers, names, weights and positions broadly differ; 1 runner only in old CSV. Without A Fight's barrier corrected from Wikipedia's 10 to 16 (see Notes) |
| 2024 | yes | no old CSV | from Wikipedia (earlier `data/backtest`, moved to `data/verified`); barriers and weights not re-checked a second time; numbers and names cross-checked against Betfair TAB numbers and selection names |
| 2025 | yes | no old CSV | from Wikipedia (earlier `data/backtest`, moved to `data/verified`); barriers and weights not re-checked a second time; numbers and names cross-checked against Betfair TAB numbers and selection names |

## Dropped years

- 2016: Wikipedia's results table has no barrier column.
- 2018: Wikipedia's field table has no weight column.

## Notes

- DNF/FF runners were given last place in 2010, 2015, 2020, 2022 and 2023. In 2013 Verema did not finish (pulled up, did not survive); Wikipedia lists her as 24th, which is also last place, so she is treated the same way.
- 2019's "II PARADISO" is Wikipedia's spelling of Il Paradiso (the join is by horse number).
- 2023 correction (2026-11-30): Wikipedia's 2023 table gives barrier 10 to both Without A Fight (No. 3) and True Marvel (No. 24) and no runner barrier 16, yet the file was marked verified. The final field published before the race gives Without A Fight barrier 16 and True Marvel barrier 10 ([horseracing.com.au](https://horseracing.com.au/2023-melbourne-cup-final-field-barriers-betting-update), [races.com.au](https://www.races.com.au/2023/11/04/melbourne-cup-field-2023-confirmed-vauban-favourite-of-24-horses/)), so the file now has 16. The same sources and Betfair spell four names that Wikipedia had wrong; the file now uses SOULCOMBE, OKITA SOUSHI, VIRTUOUS CIRCLE and MORE FELONS (the join is by horse number, so this does not change results). `validate_race` now rejects duplicate barriers.
- Barriers and weights for the other years were not re-checked against a second source, except where noted in the table.
- Only 2012, 2019 and 2022 were spot-checked against Wikipedia by a reviewer.

## Conclusion

The old CSVs are mostly close to the real fields for 2012, 2013, 2015, 2017 and 2019 (a handful of
disagreements each), which suggests they were derived from real data with errors, mainly in barriers and
missing runners. 2010, 2011, 2014, 2020, 2021 and 2022 have systematic barrier or position disagreements, and
2023 disagrees on almost every field (82 mismatches), so it looks synthetic or badly corrupted. The old
CSVs should not be trusted for training or evaluation; use `data/verified` instead.
