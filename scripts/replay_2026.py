"""Replay the 2026 Melbourne Cup against the repo's strategies and the race-day cards, then sweep
for shapes that paid.

2026 is the first Cup this repo has scored out-of-sample: every ROI in docs/strategy_report.md was
produced by shapes chosen after looking at 2020-2025. This script keeps that distinction visible.

Provenance, repeated in the generated report because it limits every number here:
  - Prices are the race-morning bookmaker board, not Betfair BSP. The 2026 Betfair archive
    (ANZ_Thoroughbreds_2026.zip) 404s until after November, so data/market/cup_bsp.csv is
    untouched and 2026 is NOT promoted into the six-Cup backtest.
  - _prices() normalises (1/price) across the field, which strips the book's 21.5% overround
    before re-applying the scenario margin, so the board gets the same treatment as a BSP year.
  - Place prices are DERIVED from the win market via Plackett-Luce top-three probabilities.
    No place market was recorded, so every place figure is an estimate, not an observed dividend.
  - The official finishing order below 4th is not published. settle() only ever reads 1st/2nd/3rd,
    so this does not affect any result; the filler positions are asserted to be unreachable.
"""

import itertools
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plackett_luce import top3_probs
from src.strategies import SCENARIOS, Bet, load_frame, settle, strategy_bets

RACEDAY = "data/raceday/melbourne_cup_2026_raceday.csv"
REPORT = "docs/2026_counterfactual.md"
YEAR = 2026
STAKE = 100.0

# The two $100 cards in predictions/2026_betting_card_final.md, as rank rules (0-based ranks, as
# settle() indexes them). Card B is the card that was selected on race day. It is NOT one of the
# six strategies in src/strategies.py: its mix is $60 win / $24 place / $16 trifecta box on ranks
# 6-10, not the "$40 longshots, $30 place 4-6, $30 tri 2-6" mixed strategy.
CARD_A = "Card A (alternative): $10 win x ranks 8-17"
CARD_B = "Card B (selected): $6 win x ranks 8-17, $8 place x ranks 4-6, $16 tri box ranks 6-10"
RACEDAY_CARDS: Dict[str, List[Bet]] = {
    CARD_A: [("win", (i,), 10.0) for i in range(7, 17)],
    CARD_B: [("win", (i,), 6.0) for i in range(7, 17)]
            + [("place", (i,), 8.0) for i in (3, 4, 5)]
            + [("tri", tuple(range(5, 10)), 16.0)],
}
SELECTED_CARD = CARD_B

# A bet shape is a kind plus an inclusive 1-based market-rank band, so the same idea can be
# re-materialised against a different year's field size.
Shape = Tuple[str, int, int]


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without pulling in tabulate, which the repo does not depend on."""
    cols = [str(c) for c in df.columns]
    rows = [[("" if pd.isna(v) else str(v)) for v in row] for row in df.itertuples(index=False)]
    widths = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c)
              for i, c in enumerate(cols)]
    head = "| " + " | ".join(c.ljust(w) for c, w in zip(cols, widths)) + " |"
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = ["| " + " | ".join(v.ljust(w) for v, w in zip(r, widths)) + " |" for r in rows]
    return "\n".join([head, rule, *body])


def build_2026_frame() -> pd.DataFrame:
    """Shape today's board like build_frame()'s output: bsp, place_bsp, finishing_position."""
    d = pd.read_csv(RACEDAY).sort_values("board_price", kind="stable").reset_index(drop=True)

    pw = (1 / d["board_price"]) / (1 / d["board_price"]).sum()
    d["bsp"] = d["board_price"]
    # (1/place_bsp) == P(top three), which sums to 3, so _prices()'s 3 * x / sum(x) recovers it.
    d["place_bsp"] = 1.0 / top3_probs(pw.to_numpy())

    known = d["finishing_position"].notna()
    if sorted(d.loc[known, "finishing_position"]) != [1.0, 2.0, 3.0, 4.0]:
        raise ValueError("expected exactly the first four placings to be known")
    # Unknown finishers get deterministic filler positions below 4th. settle() reads only the
    # first three, so these are never consulted; assert_filler_unused() proves it.
    d.loc[~known, "finishing_position"] = np.arange(5, 5 + int((~known).sum()), dtype=float)
    d["year"] = YEAR
    return d


def assert_filler_unused(frame: pd.DataFrame) -> None:
    """The three finishers settle() reads must all come from the published part of the result."""
    g = frame.sort_values("bsp", kind="stable").reset_index(drop=True)
    top3 = np.argsort(g["finishing_position"].to_numpy(), kind="stable")[:3]
    if not (g.loc[top3, "finishing_position"] <= 3).all():
        raise AssertionError("settle() would read a filler position; the result data is wrong")


def market_rank(frame: pd.DataFrame, horse_number: int) -> int:
    """1-based market rank (1 = shortest price) of a saddlecloth number."""
    g = frame.sort_values("bsp", kind="stable").reset_index(drop=True)
    return int(g.index[g["horse_number"] == horse_number][0]) + 1


def materialise(shape: Shape, n_runners: int) -> List[Bet]:
    """Turn a rank band into $100 of bets, or [] if the band does not fit this field."""
    kind, lo, hi = shape
    if hi > n_runners or lo < 1 or lo > hi:
        return []
    ranks = tuple(range(lo - 1, hi))          # settle() indexes ranks 0-based
    if kind == "tri":
        return [("tri", ranks, STAKE)]
    return [(kind, (i,), STAKE / len(ranks)) for i in ranks]


def sweep_shapes(n_runners: int) -> List[Shape]:
    shapes: List[Shape] = []
    for lo, hi in itertools.combinations(range(1, n_runners + 2), 2):
        hi -= 1
        if hi < lo:
            continue
        shapes.append(("win", lo, hi))
        shapes.append(("place", lo, hi))
        if 3 <= hi - lo + 1 <= 8:
            shapes.append(("tri", lo, hi))
    return shapes


def label(shape: Shape) -> str:
    kind, lo, hi = shape
    width = hi - lo + 1
    if kind == "tri":
        return f"box trifecta, ranks {lo}-{hi} ({width} horses)"
    per = STAKE / width
    return f"{kind} spread, ranks {lo}-{hi} (${per:.2f} x {width})"


def score(bets: List[Bet], frame: pd.DataFrame, scenario: str) -> Tuple[float, float]:
    return settle(bets, frame, SCENARIOS[scenario])


def replay_named(frame: pd.DataFrame) -> pd.DataFrame:
    """The six strategies from docs/strategy_report.md, scored against 2026 only."""
    rows = []
    for scenario in SCENARIOS:
        for name, bets in strategy_bets(len(frame)).items():
            staked, returned = score(bets, frame, scenario)
            rows.append({"scenario": scenario, "strategy": name,
                         "staked": staked, "returned": returned})
    return pd.DataFrame(rows).round(2)


def replay_cards(frame: pd.DataFrame) -> pd.DataFrame:
    """The race-day cards from predictions/2026_betting_card_final.md, scored against 2026."""
    rows = []
    for scenario in SCENARIOS:
        for name, bets in RACEDAY_CARDS.items():
            staked, returned = score(bets, frame, scenario)
            rows.append({"scenario": scenario, "card": name,
                         "staked": staked, "returned": returned})
    return pd.DataFrame(rows).round(2)


def run_sweep(frame: pd.DataFrame, scenario: str) -> pd.DataFrame:
    rows = []
    for shape in sweep_shapes(len(frame)):
        bets = materialise(shape, len(frame))
        if not bets:
            continue
        staked, returned = score(bets, frame, scenario)
        rows.append({"shape": shape, "label": label(shape),
                     "staked": round(staked, 2), "returned": round(returned, 2)})
    return pd.DataFrame(rows).sort_values("returned", ascending=False).reset_index(drop=True)


def survival(shapes: List[Shape], scenario: str) -> pd.DataFrame:
    """Re-score shapes that won in 2026 across the six BSP Cups, to separate shape from fluke."""
    frame = load_frame()
    years = sorted(frame["year"].unique())
    rows = []
    for shape in shapes:
        per_year, staked_total, returned_total, paid = {}, 0.0, 0.0, 0
        for year in years:
            g = frame[frame["year"] == year]
            bets = materialise(shape, len(g))
            if not bets:
                per_year[year] = float("nan")
                continue
            staked, returned = score(bets, g, scenario)
            per_year[year] = round(returned, 0)
            staked_total += staked
            returned_total += returned
            paid += returned > 0
        rows.append({"label": label(shape), **per_year,
                     "staked_20_25": round(staked_total, 0),
                     "returned_20_25": round(returned_total, 0),
                     "cups_paid": paid,
                     "roi_20_25_pct": round((returned_total / staked_total - 1) * 100, 1)
                     if staked_total else float("nan")})
    return pd.DataFrame(rows)


def verdict_lines(frame: pd.DataFrame) -> List[str]:
    """The two answers, computed rather than asserted: did anything published pay, and does
    anything the sweep found survive contact with the other six Cups?"""
    out, held_count, won_count, swept = [], {}, {}, 0
    held_shapes: Dict[str, List[Shape]] = {}
    for scenario in SCENARIOS:
        named = replay_named(frame)
        named = named[named["scenario"] == scenario]
        profitable = named[named["returned"] > named["staked"]]
        best_named = named.loc[named["returned"].idxmax()]

        sw = run_sweep(frame, scenario)
        won = [s for s, r, st in zip(sw["shape"], sw["returned"], sw["staked"]) if r > st]
        surv = survival(won, scenario) if won else pd.DataFrame()

        # Combined 7-Cup ROI. The 2026 leg is in-sample for these shapes by construction:
        # they were selected *because* they won in 2026.
        if len(surv):
            by_label = dict(zip(sw["label"], sw["returned"]))
            surv = surv.assign(
                returned_7cup=lambda d: d["returned_20_25"] + d["label"].map(by_label),
                staked_7cup=lambda d: d["staked_20_25"] + STAKE)
            surv = surv.assign(
                roi_7cup_pct=lambda d: ((d["returned_7cup"] / d["staked_7cup"] - 1) * 100).round(1))
            held = surv[surv["roi_20_25_pct"] > 0]
        else:
            held = pd.DataFrame()
        # survival() keeps won's order, so the mask maps straight back to the shapes.
        held_shapes[scenario] = ([s for s, keep in zip(won, surv["roi_20_25_pct"] > 0) if keep]
                                 if len(surv) else [])
        held_count[scenario] = len(held)
        won_count[scenario] = len(won)
        swept = len(sw)

        out += [
            f"**{scenario}.** Of the six published strategies, "
            f"**{len(profitable)} beat its stake** in 2026; the best returned "
            f"**${best_named['returned']:.2f}** on $100 "
            f"(_{best_named['strategy']}_). "
            f"The sweep tested {len(sw)} rank-band shapes and **{len(won)} beat $100** on the day — "
            f"but re-scored on 2020-2025, only **{len(held)} of those {len(won)}** were also "
            f"profitable across the six earlier Cups"
            + (f" (that subset is positive by construction; within it the median shape paid in "
               f"{int(held['cups_paid'].median())} of 6 Cups)." if len(held) else "."),
            "",
        ]
    out += [
        "Read the second clause carefully before treating any survivor as a strategy.",
        "",
        "- Survivors were chosen *because* they won in 2026, so their 2026 leg is in-sample by "
        "construction and any 7-Cup ROI quoting it is inflated.",
        f"- {swept} shapes were searched on 2026, and only the ones that beat $100 there "
        f"({won_count.get('exchange', 0)} exchange, {won_count.get('bookmaker', 0)} bookmaker) "
        "were re-scored against the six earlier Cups. Re-scoring that many shapes, some clear 0% "
        "by chance; a positive ROI here is a multiple-comparisons artefact, not evidence.",
        survivor_mix_line(held_shapes),
        f"- The exchange scenario applies only a 2% margin. Real betting happens at the bookmaker "
        f"column, where survivors drop from {held_count.get('exchange', 0)} to "
        f"{held_count.get('bookmaker', 0)}.",
        "",
        "Nothing here is an edge, and the repo's standing conclusion is unchanged.",
        "",
        *selected_card_lines(frame),
    ]
    return out


def survivor_mix_line(held_shapes: Dict[str, List[Shape]]) -> str:
    """What the survivors are, counted from the replay rather than asserted.

    Corrected 2026-12-02: this bullet used to be the fixed sentence "Most survivors are wide
    place spreads", which was true on the data but never computed."""
    parts, n_place, n_all, widths = [], 0, 0, []
    for scenario in SCENARIOS:
        shapes = held_shapes.get(scenario, [])
        place = [s for s in shapes if s[0] == "place"]
        n_place += len(place)
        n_all += len(shapes)
        widths += [hi - lo + 1 for _, lo, hi in place]
        parts.append(f"{len(place)} of {len(shapes)} {scenario}")
    mix = ", ".join(parts)
    if n_all == 0:
        return "- No shape survived in either scenario."
    if n_place * 2 <= n_all:
        return (f"- Place spreads are {mix} survivors, not the majority, so the survivors are not "
                "explained by place-price arithmetic alone.")
    median_width = float(np.median(widths))
    return (f"- Most survivors are place spreads ({mix}; median width {median_width:g} horses). "
            "`_prices()` normalises place probabilities to sum to exactly 3, so a broad place "
            "spread is near-fair by construction and lands within a few percent of break-even "
            "either way. That is arithmetic, not an edge.")


def selected_card_lines(frame: pd.DataFrame) -> List[str]:
    """What the race-day card actually returned, computed from the replay rather than asserted."""
    cards = replay_cards(frame)
    sel = cards[cards["card"] == SELECTED_CARD].set_index("scenario")
    alt = cards[cards["card"] == CARD_A].set_index("scenario")
    lost = bool((sel["returned"] < sel["staked"]).all())
    paid = " / ".join(f"**${sel.loc[s, 'returned']:.2f}** ({s})" for s in SCENARIOS)
    alt_paid = " / ".join(f"${alt.loc[s, 'returned']:.2f} ({s})" for s in SCENARIOS)
    return [
        f"The out-of-sample fact: the card selected on race day (Card B in "
        f"`predictions/2026_betting_card_final.md`) returned {paid} on $100, "
        + ("a loss on the first Cup it had never seen. "
           if lost else "beating its stake in at least one scenario. ")
        + f"The alternative Card A (ten $10 win bets on ranks 8-17) returned {alt_paid}.",
        "",
        "_Corrected 2026-12-01: an earlier version of this report said \"the strategy the repo "
        "actually recommends returned **$0**\". That was hardcoded prose. $0 is what Card A (the "
        "provisional card's pick, the same bets as the longshot spread) returned; the selected "
        "Card B was never replayed and is not one of "
        "the six strategies in `src/strategies.py`. It also said 663 shapes were scored against "
        "six Cups; only the shapes that beat $100 in 2026 were._",
    ]


def build_report(frame: pd.DataFrame) -> str:
    g = frame.sort_values("bsp", kind="stable").reset_index(drop=True)
    winner, second, third = 20, 15, 11
    ranks = {n: market_rank(frame, n) for n in (winner, second, third)}

    parts = [
        "# 2026 Melbourne Cup: out-of-sample replay and counterfactual sweep",
        "",
        "Generated by `scripts/replay_2026.py`. Race run 3 November 2026, Flemington, Soft 5.",
        "",
        "## Provenance (every number below inherits these limits)",
        "",
        "- Prices are the **race-morning bookmaker board, not Betfair BSP**. The 2026 Betfair "
        "archive 404s until after November, so `data/market/cup_bsp.csv` is untouched and **2026 "
        "is not part of the six-Cup backtest**. `docs/strategy_report.md` is unchanged.",
        "- `_prices()` normalises `(1/price)` across the field, stripping the board's "
        f"{(1 / g['bsp']).sum() - 1:.1%} overround before the scenario margin is applied, so the board "
        "is treated the same way a BSP year is.",
        "- **Place prices are derived**, not observed: Plackett-Luce top-three probabilities from "
        "the win market. Every place figure is an estimate.",
        "- The official finishing order below 4th is unpublished. `settle()` reads only the first "
        "three, which are known and asserted.",
        "- The sweep searches a single race. Anything it finds is **hindsight** until the "
        "survival table says otherwise.",
        "",
        "## Result",
        "",
        f"1st **#{winner} Point Of Law** (market rank {ranks[winner]}), "
        f"2nd **#{second} Zahrann** (rank {ranks[second]}), "
        f"3rd **#{third} Juja Kibo** (rank {ranks[third]}), 4th #1 Sons And Lovers.",
        "",
        f"The trifecta spanned market ranks {ranks[winner]}, {ranks[second]} and {ranks[third]}. "
        "In the six backtested Cups the winners came from ranks 4, 4, 7, 9, 11 and 23, so 2026's "
        "winner was shorter in the market than any of them.",
        "",
        "## Verdict",
        "",
        *verdict_lines(frame),
        "",
        "## The six published strategies, scored on 2026",
        "",
    ]

    named = replay_named(frame)
    for scenario in SCENARIOS:
        sub = named[named["scenario"] == scenario].drop(columns="scenario")
        parts += [f"### {scenario}", "", md_table(sub), ""]

    parts += [
        "## The race-day cards, scored on 2026",
        "",
        "The two $100 cards in `predictions/2026_betting_card_final.md`, as rank rules. Card B "
        "was the one selected. Its place leg is an estimate (place prices are derived, see "
        "Provenance).",
        "",
    ]
    cards = replay_cards(frame)
    for scenario in SCENARIOS:
        sub = cards[cards["scenario"] == scenario].drop(columns="scenario")
        parts += [f"### {scenario}", "", md_table(sub), ""]

    parts += ["## Sweep: every rank band, $100 staked, 2026 only", ""]
    for scenario in SCENARIOS:
        sw = run_sweep(frame, scenario)
        winners = sw[sw["returned"] > sw["staked"]]
        parts += [
            f"### {scenario}",
            "",
            f"{len(sw)} shapes tested, **{len(winners)} beat the $100 stake**.",
            "",
        ]
        parts += [(md_table(winners.head(15).drop(columns="shape"))
                   if len(winners) else "_No shape returned more than it staked._"), ""]

    parts += [
        "## Survival check: do 2026's winners hold up on 2020-2025?",
        "",
        "Each shape that beat its stake in 2026, re-scored on the six BSP Cups. A shape that only "
        "works in 2026 is a fluke of one race, not a strategy.",
        "",
    ]
    for scenario in SCENARIOS:
        sw = run_sweep(frame, scenario)
        won = [s for s, r, st in zip(sw["shape"], sw["returned"], sw["staked"]) if r > st]
        parts += [f"### {scenario}", ""]
        if not won:
            parts += ["_Nothing to check: no shape beat its stake in 2026._", ""]
            continue
        surv = survival(won[:15], scenario)
        parts += [md_table(surv), ""]

    return "\n".join(parts)


def main() -> None:
    frame = build_2026_frame()
    assert_filler_unused(frame)
    report = build_report(frame)
    os.makedirs("docs", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    # Windows consoles default to a legacy codepage that cannot render the report's dashes.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(report)


if __name__ == "__main__":
    main()
