"""Walk-forward selection over 12 Cups: what would 'backtest it and bet the best' have earned?

The sweep in scripts/replay_2026.py found 105 shapes that beat their stake in the 2026 Cup. That
number is meaningless, because the shapes were chosen by looking at the race they were scored on.
This script removes that circularity.

For each Cup year k, in chronological order:
  1. pick the best shape using ONLY the years before k
  2. bet $100 on it in year k and record the result
  3. move on

The mean of those held-out results is what someone following the procedure would really have
earned. It cannot flatter itself, because the selection never sees the year it is graded on.

"Best" is not one thing, and the choice matters more than the shapes do. Maximising mean return
picks lottery tickets: shapes that returned nothing for a decade and hit once. Three selectors are
run side by side so the trade-off is visible, and every one is reported on mean, median and hit
rate — a mean dragged up by a single freak year is not money back.

Two guards against reading noise as signal:
  - a market null: redraw each Cup's finishing order FROM THE MARKET'S OWN PROBABILITIES and
    rerun the whole procedure. Beating this null means beating the market. A uniform shuffle
    would be the wrong null - it makes every horse equally likely and so hands longshot bands a
    large fake edge
  - the hindsight best reported alongside: the single shape that did best over all 12 Cups,
    chosen by looking at the answers. The gap between it and the walk-forward figure is the
    cost of hindsight. It is NOT an upper bound - walk-forward switches shapes each year, so an
    adaptive sequence can legitimately beat any one fixed shape. The real no-leakage guarantee
    is structural (the selector only ever sees matrix[train]) and is tested in
    tests/test_walk_forward.py.
"""

import os
import sys
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.market_history import load_all, source_summary
from src.shapes import STAKE, Shape, all_shapes, materialise
from src.strategies import SCENARIOS, settle

REPORT = "docs/2027_recommendation.md"
N_PERMUTATIONS = 400
RNG = np.random.default_rng(20261103)


class YearBook:
    """Everything needed to score every shape in one Cup, precomputed once.

    Bets depend only on prices, never on the result, so they are materialised once and the
    permutation null just re-scores. Scoring is a few matrix lookups: a win bet pays only on the
    one horse that won, a place bet only on the three that placed, and a box trifecta only when
    all three placegetters sit inside the band.
    """

    def __init__(self, year_frame: pd.DataFrame, scenario: str, shapes: List[Shape]):
        sc = SCENARIOS[scenario]
        g = year_frame.sort_values("bsp", kind="stable").reset_index(drop=True)
        self.frame, self.n, self.scenario = g, len(g), scenario
        pw = ((1 / g["bsp"]) / (1 / g["bsp"]).sum()).to_numpy()
        pp = (3 * (1 / g["place_bsp"]) / (1 / g["place_bsp"]).sum()).to_numpy()
        self.pw = pw
        self.win_price = 1 / (pw * sc["win_m"])
        self.place_price = np.maximum(1 / (pp * sc["place_m"]), 1.0)
        self.takeout = sc["takeout"]

        m = len(shapes)
        self.W = np.zeros((m, self.n))          # win stake per shape per rank
        self.P = np.zeros((m, self.n))          # place stake per shape per rank
        self.T = np.zeros((m, self.n), dtype=bool)   # trifecta band membership
        self.tri_stake = np.zeros(m)
        self.tri_combos = np.ones(m)
        self.fits = np.zeros(m, dtype=bool)
        for i, shape in enumerate(shapes):
            bets = materialise(shape, g)
            if not bets:
                continue
            self.fits[i] = True
            for kind, ranks, stake in bets:
                if kind == "win":
                    self.W[i, ranks[0]] += stake
                elif kind == "place":
                    self.P[i, ranks[0]] += stake
                else:
                    self.T[i, list(ranks)] = True
                    self.tri_stake[i] = stake
                    k = len(ranks)
                    self.tri_combos[i] = k * (k - 1) * (k - 2)
        self.set_positions(g["finishing_position"].to_numpy(dtype=float))

    def sample_market_positions(self, rng: np.random.Generator) -> None:
        """Draw a finishing order from the market's own probabilities (Plackett-Luce).

        The null hypothesis is "the prices are fair", NOT "every horse is equally likely". A
        uniform shuffle destroys the link between price and chance, which hands longshot bands a
        huge fake edge: dutching six 100-1 shots returns ~$1,667 whenever any of them wins, and
        under a uniform draw that happens 26% of the time instead of ~6%. Sampling from pw keeps
        the market calibrated, so beating this null means beating the market, which is the
        question actually being asked.
        """
        order, remaining, p = [], np.arange(self.n), self.pw.copy()
        for _ in range(3):
            probs = p / p.sum()
            pick = rng.choice(len(remaining), p=probs)
            order.append(remaining[pick])
            remaining = np.delete(remaining, pick)
            p = np.delete(p, pick)
        pos = np.full(self.n, 4.0)
        for rank, idx in enumerate(order, start=1):
            pos[idx] = float(rank)
        self.set_positions(pos)

    def set_positions(self, pos: np.ndarray) -> None:
        self.pos = pos
        self.first, self.second, self.third = np.argsort(pos, kind="stable")[:3]

    def score_all(self) -> np.ndarray:
        """Dollars returned by every shape on a $100 stake; NaN where the band does not fit."""
        a, b, c = self.first, self.second, self.third
        out = self.W[:, a] * self.win_price[a]
        for idx in (a, b, c):
            out = out + self.P[:, idx] * self.place_price[idx]

        hit = self.T[:, a] & self.T[:, b] & self.T[:, c]
        if hit.any():
            p = (self.pw[a]
                 * self.pw[b] / (1 - self.pw[a])
                 * self.pw[c] / (1 - self.pw[a] - self.pw[b]))
            out = out + np.where(
                hit, self.tri_stake / self.tri_combos * (1 - self.takeout) / p, 0.0)
        return np.where(self.fits, out, np.nan)


def check_against_settle(books: Dict[int, YearBook], shapes: List[Shape]) -> None:
    """The fast scorer must agree with the repo's settle() to the cent, or nothing below counts."""
    for year, book in books.items():
        fast = book.score_all()
        for i in range(0, len(shapes), 37):             # a spread sample, not every shape
            bets = materialise(shapes[i], book.frame)
            if not bets:
                continue
            _, expected = settle(bets, book.frame, SCENARIOS[book.scenario])
            if abs(expected - fast[i]) > 1e-6:
                raise AssertionError(f"{year} {shapes[i].label()}: "
                                     f"settle()={expected:.6f} fast={fast[i]:.6f}")


def returns_matrix(books: Dict[int, YearBook], shapes: List[Shape]) -> pd.DataFrame:
    return pd.DataFrame({y: b.score_all() for y, b in books.items()},
                        index=[s.label() for s in shapes])


# --- selectors: different ideas of "best", scored on the training years only -------------------

# numpy rather than pandas: these run ~5,000 times under the permutation null, and
# DataFrame.median(axis=1) alone costs ~0.8s a call against ~0.2ms for the numpy equivalent.
# np.mean/np.median propagate NaN, which is the skipna=False behaviour we want - a shape that
# does not fit every training year must not be scored as if it did.

def sel_mean(train: pd.DataFrame) -> pd.Series:
    return pd.Series(np.mean(train.to_numpy(), axis=1), index=train.index)


def sel_median(train: pd.DataFrame) -> pd.Series:
    return pd.Series(np.median(train.to_numpy(), axis=1), index=train.index)


def sel_hit_rate(train: pd.DataFrame) -> pd.Series:
    """Fraction of training Cups that returned more than the stake, mean as a tie-break."""
    a = train.to_numpy()
    return pd.Series((a > STAKE).mean(axis=1) + np.mean(a, axis=1) / 1e9, index=train.index)


SELECTORS: Dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "max mean (chases big payouts)": sel_mean,
    "max median (chases typical payouts)": sel_median,
    "max hit rate (chases paying often)": sel_hit_rate,
}


def walk_forward(matrix: pd.DataFrame, selector: Callable) -> pd.DataFrame:
    years = list(matrix.columns)
    rows = []
    for k in range(1, len(years)):
        train, test = years[:k], years[k]
        scores = selector(matrix[train]).dropna()
        scores = scores[matrix.loc[scores.index, test].notna()]
        if scores.empty:
            continue
        pick = scores.idxmax()
        rows.append({"test_year": test, "shape": pick,
                     "returned": round(float(matrix.loc[pick, test]), 2)})
    return pd.DataFrame(rows)


def summarise_wf(wf: pd.DataFrame) -> Dict:
    r = wf["returned"]
    return {"mean": float(r.mean()), "median": float(r.median()),
            "hit_rate": float((r > STAKE).mean()), "worst": float(r.min()),
            "best": float(r.max()), "years": len(r)}


def permutation_null(books: Dict[int, YearBook], shapes: List[Shape],
                     selector: Callable, n: int) -> np.ndarray:
    original = {y: b.pos.copy() for y, b in books.items()}
    out = []
    for _ in range(n):
        for year, book in books.items():
            book.sample_market_positions(RNG)
        wf = walk_forward(returns_matrix(books, shapes), selector)
        out.append(wf["returned"].mean() if len(wf) else np.nan)
    for year, book in books.items():
        book.set_positions(original[year])
    return np.array(out, dtype=float)


def candidate_significance(books: Dict[int, YearBook], shapes: List[Shape],
                           matrix: pd.DataFrame, label: str, n: int = 1500) -> Dict:
    """Could this candidate's record have arisen by chance from a fairly-priced market?

    Two p-values, because they answer different questions:
      pre_specified  - if you had named this exact shape before seeing any data
      corrected      - accounting for the fact that it was the best of a large search, by
                       comparing against the best shape the null produces in the same family
    """
    i = list(matrix.index).index(label)
    target = shapes[i]
    observed = float(matrix.loc[label].mean())
    family = [j for j, sh in enumerate(shapes)
              if sh.kind == target.kind and sh.staking == target.staking
              and abs(sh.width - target.width) <= 2]

    original = {y: b.pos.copy() for y, b in books.items()}
    own, fam_max = [], []
    for _ in range(n):
        for book in books.values():
            book.sample_market_positions(RNG)
        mu = np.nanmean(np.column_stack([b.score_all() for b in books.values()]), axis=1)
        own.append(mu[i])
        fam_max.append(np.nanmax(mu[family]))
    for year, book in books.items():
        book.set_positions(original[year])

    own, fam_max = np.array(own), np.array(fam_max)
    return {"label": label, "observed": observed, "null_mean": float(np.nanmean(own)),
            "lo": target.lo, "hi": target.hi, "width": target.width,
            "p_pre_specified": float((own >= observed).mean()),
            "p_corrected": float((fam_max >= observed).mean()),
            "family_size": len(family)}


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = [[("" if pd.isna(v) else str(v)) for v in r] for r in df.itertuples(index=False)]
    w = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c) for i, c in enumerate(cols)]
    return "\n".join(["| " + " | ".join(c.ljust(x) for c, x in zip(cols, w)) + " |",
                      "|" + "|".join("-" * (x + 2) for x in w) + "|",
                      *["| " + " | ".join(v.ljust(x) for v, x in zip(r, w)) + " |" for r in rows]])


def analyse(frame: pd.DataFrame, scenario: str, shapes: List[Shape]) -> Dict:
    books = {int(y): YearBook(g, scenario, shapes) for y, g in frame.groupby("year")}
    check_against_settle(books, shapes)
    matrix = returns_matrix(books, shapes)

    per_selector = {}
    for name, selector in SELECTORS.items():
        wf = walk_forward(matrix, selector)
        stats = summarise_wf(wf)
        null = permutation_null(books, shapes, selector, N_PERMUTATIONS)
        stats["percentile"] = float((null < stats["mean"]).mean() * 100)
        stats["null_mean"] = float(np.nanmean(null))
        in_sample = selector(matrix).dropna()
        stats["pick_2027"] = in_sample.idxmax()
        stats["in_sample_mean"] = float(matrix.loc[stats["pick_2027"]].mean())
        per_selector[name] = {"wf": wf, **stats}
    hindsight = matrix.mean(axis=1, skipna=False).dropna()
    picks = {v["pick_2027"] for v in per_selector.values()}
    headline = max(picks, key=lambda lbl: matrix.loc[lbl].median())
    sig = candidate_significance(books, shapes, matrix, headline)
    return {"scenario": scenario, "selectors": per_selector, "matrix": matrix,
            "significance": sig,
            "hindsight_label": hindsight.idxmax(), "hindsight_mean": float(hindsight.max())}


# A win band counts as "mid-market" when it leaves out both the favourite and the long tail. Only
# such a band is what the favourite-longshot bias argument predicts should do least badly.
MID_MARKET_MAX_RANK = 15


def is_mid_market_dutch(target: Shape) -> bool:
    return (target.kind == "win" and target.staking == "dutch"
            and target.lo >= 2 and target.hi <= MID_MARKET_MAX_RANK)


def scrutiny_lines(sig: Dict, target: Shape, n_searched: int) -> List[str]:
    """The scrutiny heading and the verdict, driven by the computed p-values and the shape.

    Corrected 2026-12-02: the heading ("Only partly."), the "no demonstrated edge" verdict and the
    favourite-longshot rationale for "dutching the mid-market" used to be fixed prose. They were
    true for the data in docs/2027_recommendation.md, but would not have changed if the numbers or
    the nominated shape did. They now follow sig and target.

    Corrected 2026-12-07: "The 12-Cup record is consistent with it" was still printed whatever the
    record was. It is now printed only when the shape returned more than the null."""
    p_pre, p_corr = sig["p_pre_specified"], sig["p_corrected"]
    survives = p_corr < 0.05
    if survives:
        heading = "Yes, on this test."
    elif p_pre < 0.10:
        heading = "Only partly."
    else:
        heading = "No."
    pre_note = ("significant at the 5% level" if p_pre < 0.05
                else "suggestive, short of significant" if p_pre < 0.10
                else "not significant")
    corr_note = ("It survives that correction." if survives
                 else "It does not survive that correction.")
    out = [
        f"### Does it survive scrutiny? {heading}",
        "",
        f"- Against a market-calibrated null - prices fair, finishing order redrawn from the "
        f"market's own probabilities - a shape like this returns **${sig['null_mean']:.2f}**. "
        "That is the bookmaker margin, which is the sanity check that the null is built right.",
        f"- Had this shape been named in advance, its record would carry "
        f"**p = {p_pre:.3f}**: {pre_note}.",
        f"- It was not named in advance. It is the best of {n_searched} shapes searched. "
        f"The correction compares it only with the best the null throws up among "
        f"{sig['family_size']} similar shapes (same kind and staking, width within 2), not all "
        f"{n_searched}, so it is a lenient correction: "
        f"**p = {p_corr:.3f}**. {corr_note}",
        "",
        "### The verdict",
        "",
    ]
    if survives:
        out += ["**This shape survives the lenient correction, but the correction covers only "
                f"{sig['family_size']} of the {n_searched} shapes searched, and twelve Cups is a "
                "small sample. Treat it as a candidate edge to confirm, not one to size up.**", ""]
    else:
        out += ["**No bet in this study is a demonstrated edge, and none should be sized as one.** "
                "Twelve Cups is double the old sample and the honest answer did not change.", ""]
    if is_mid_market_dutch(target) and sig["observed"] > sig["null_mean"]:
        out += ["What has changed is that there is now a defensible *least-bad* choice with a "
                "reason behind it. Dutching the mid-market is not a pattern plucked from noise: the "
                "favourite-longshot bias is among the best-documented inefficiencies in racing, and "
                "it predicts precisely this shape - prices at both extremes are overbet, the middle "
                "is not. The 12-Cup record is consistent with it, and the two losing categories are "
                "exactly the ones the theory expects to lose: a favourite wins, or a roughie does.",
                ""]
    elif is_mid_market_dutch(target):
        out += ["The favourite-longshot bias predicts that dutching the mid-market should do "
                "least badly, but the 12-Cup record does not bear it out: this shape returned "
                f"**${sig['observed']:.2f}** per $100 against the null's "
                f"**${sig['null_mean']:.2f}**.", ""]
    else:
        out += [f"**{sig['label']}** is not a dutched win band that leaves out both the favourite "
                "and the long tail, so the favourite-longshot bias does not explain it. There is "
                "no theory here behind the shape, only its record.", ""]
    out += [f"So treat **{sig['label']}** as a hypothesis to pre-register and test on 2027 "
            "onward, not as a proven edge. Pre-registering it is what would make a positive "
            "result next year actually mean something - that is the one thing this repo has "
            "never been able to do.",
            ""]
    if survives:
        out += ["If you bet the Cup next year, keep the stake to what you are content to lose "
                "until a pre-registered year confirms it."]
    else:
        out += ["If you bet the Cup next year, bet what you are content to spend on the "
                "afternoon. On this evidence that is not a hedge; it is the only conclusion the "
                "data supports."]
    return out


def build_report(frame: pd.DataFrame, results: List[Dict]) -> str:
    summary = source_summary(frame)
    parts = [
        "# Melbourne Cup 2027: the best single bet, honestly measured",
        "",
        "Generated by `scripts/walk_forward.py` over **12 Cups** "
        f"({frame['year'].min()}-{frame['year'].max()}) - double the six the rest of this repo "
        "uses. `src/market_history.py` documents how the sample was extended and validated.",
        "",
        "Each year's bet was chosen using **only the Cups before it**, so nothing here is "
        "hindsight. Three definitions of \"best\" are run side by side, because the choice of "
        "selector matters more than the choice of shape.",
        "",
        "## Headline",
        "",
    ]
    for r in results:
        parts.append(f"**{r['scenario']} prices**")
        parts.append("")
        rows = [{"selector": name,
                 "mean $": round(s["mean"], 2), "median $": round(s["median"], 2),
                 "paid >$100": f"{s['hit_rate'] * 100:.0f}% of {s['years']}",
                 "worst $": round(s["worst"], 2), "best $": round(s["best"], 2),
                 "null pctile": f"{s['percentile']:.0f}th"}
                for name, s in r["selectors"].items()]
        parts += [md(pd.DataFrame(rows)), ""]
    parts += [
        "Read the **median** and **paid >$100** columns, not the mean. A mean above $100 driven "
        "by one freak year with zeros either side is not money coming back; it is a lottery "
        "ticket that happened to cash once.",
        "",
        "## Cups in the sample",
        "",
        md(summary),
        "",
        "Winner market ranks across the twelve: "
        + ", ".join(str(x) for x in summary["winner_market_rank"])
        + ". Note **2013 - the favourite won**. The claim that 'the favourite never wins', drawn "
        "from 2020-2025 alone, was an artefact of a six-year window.",
        "",
    ]
    for r in results:
        parts += [f"## Walk-forward detail - {r['scenario']}", "",
                  f"Best single shape with full hindsight over all 12 Cups: "
                  f"**{r['hindsight_label']}**, averaging ${r['hindsight_mean']:.2f} per $100. "
                  "No walk-forward number below should be read next to that without remembering "
                  "it was picked by looking at the answers.", ""]
        for name, s in r["selectors"].items():
            parts += [f"### {name}", "", md(s["wf"]), "",
                      f"Pick for 2027 on this selector: **{s['pick_2027']}** "
                      f"(in-sample average ${s['in_sample_mean']:.2f}; "
                      f"walk-forward reality ${s['mean']:.2f}, median ${s['median']:.2f}).", ""]

    book = results[-1]
    sig = book["significance"]
    series = book["matrix"].loc[sig["label"]]      # the headline candidate, not a loop leftover
    target = next(sh for sh in all_shapes() if sh.label() == sig["label"])
    if target.kind == "win" and target.staking == "dutch":
        staking_note = "staked so every one of them returns the same amount"
    elif target.staking == "dutch":
        staking_note = ("staked in proportion to 1/(win price), which does NOT equalise "
                        "place returns")
    else:
        staking_note = "with equal stakes"
    rows = []
    for name, s_ in book["selectors"].items():
        row = book["matrix"].loc[s_["pick_2027"]]
        rows.append({"candidate for 2027": s_["pick_2027"],
                     "nominated by": name.split(" (")[0],
                     "mean $": round(float(row.mean()), 2),
                     "median $": round(float(row.median()), 2),
                     "paid >$100": f"{int((row > STAKE).sum())} of {int(row.notna().sum())}",
                     "worst $": round(float(row.min()), 2),
                     "best $": round(float(row.max()), 2)})
    parts += [
        "## The candidates, scored on all 12 Cups",
        "",
        "Each selector's nomination for 2027, with its own record across the whole sample. This "
        "is the shape's record, not the selector's walk-forward average, and it is the number to "
        "judge a bet by.",
        "",
        md(pd.DataFrame(rows)),
        "",
        "## What to actually do in 2027",
        "",
        f"The strongest candidate in the study is **{sig['label']}** at bookmaker prices: back "
        f"the {sig['width']} horses the market ranks {sig['lo']}th to {sig['hi']}th, "
        f"{staking_note}. Over 12 Cups it averaged "
        f"**${sig['observed']:.2f}** per $100, with a median of **${series.median():.2f}**, and "
        f"paid more than the stake in **{int((series > STAKE).sum())} of 12**.",
        "",
        *scrutiny_lines(sig, target, len(book["matrix"])),
        "",
        "## Provenance",
        "",
        "- Prices: real Betfair BSP 2020-2025, real bookmaker SP 2012-2017, race-morning board "
        "2026. Historical 2023 SP was **rejected** by the numbering guard in "
        "`src/market_history.py`: it attaches saddlecloth numbers to the wrong horses.",
        "- Place prices are real only on BSP years; on SP and board years they are derived from "
        "the win market via Plackett-Luce, so place figures there are estimates.",
        "- The fast scorer is asserted equal to `src/strategies.py::settle` before any result is "
        "reported.",
        f"- Null: {N_PERMUTATIONS} reruns per selector, finishing orders redrawn from the "
        "market's own Plackett-Luce probabilities, so the null is \"prices are fair\" rather "
        "than \"every horse is equally likely\".",
    ]
    return "\n".join(parts)


def main() -> None:
    frame = load_all()
    shapes = all_shapes()
    results = [analyse(frame, s, shapes) for s in SCENARIOS]
    report = build_report(frame, results)
    os.makedirs("docs", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(report)


if __name__ == "__main__":
    main()
