import pytest

from scripts.replay_2026 import (CARD_A, RACEDAY_CARDS, SELECTED_CARD, build_2026_frame,
                                 replay_cards, run_sweep, selected_card_lines, survival,
                                 survivor_mix_line, verdict_lines)
from src.strategies import SCENARIOS, settle


@pytest.fixture(scope="module")
def frame():
    return build_2026_frame()


def numbers(frame, bets, kind):
    g = frame.sort_values("bsp", kind="stable").reset_index(drop=True)
    return sorted(int(g.loc[r, "horse_number"]) for k, ranks, _ in bets if k == kind for r in ranks)


def test_selected_card_is_the_one_printed_on_the_race_day_card(frame):
    """Saddlecloth numbers as listed in predictions/2026_betting_card_final.md, Card B."""
    bets = RACEDAY_CARDS[SELECTED_CARD]
    assert sum(stake for _, _, stake in bets) == pytest.approx(100.0)
    assert numbers(frame, bets, "win") == sorted([1, 14, 18, 10, 6, 22, 23, 15, 8, 19])
    assert numbers(frame, bets, "place") == sorted([16, 24, 11])
    assert numbers(frame, bets, "tri") == sorted([11, 4, 1, 14, 18])


def test_selected_card_collects_only_on_the_juja_kibo_place_leg(frame):
    """2026: Point Of Law (rank 2) won, Zahrann (15) second, Juja Kibo (6) third.
    Card B's win and trifecta legs miss; $8 on Juja Kibo to place is the only return."""
    cards = replay_cards(frame)
    for scenario, sc in SCENARIOS.items():
        row = cards[(cards["scenario"] == scenario) & (cards["card"] == SELECTED_CARD)].iloc[0]
        juja_place_only = settle([("place", (5,), 8.0)], frame, sc)[1]
        assert juja_place_only > 0
        assert row["returned"] == pytest.approx(round(juja_place_only, 2))
        alt = cards[(cards["scenario"] == scenario) & (cards["card"] == CARD_A)].iloc[0]
        assert alt["returned"] == 0.0


def test_verdict_reports_what_the_selected_card_returned_not_zero(frame):
    text = "\n".join(selected_card_lines(frame))
    cards = replay_cards(frame)
    for scenario in SCENARIOS:
        r = cards[(cards["scenario"] == scenario) & (cards["card"] == SELECTED_CARD)]["returned"].iloc[0]
        assert r > 0
        assert f"**${r:.2f}** ({scenario})" in text


def test_survivor_mix_is_counted_not_asserted():
    mostly_place = {"exchange": [("place", 1, 12), ("place", 3, 10), ("win", 4, 6)],
                    "bookmaker": [("place", 2, 9)]}
    line = survivor_mix_line(mostly_place)
    assert line.startswith("- Most survivors are place spreads (2 of 3 exchange, 1 of 1 bookmaker;")
    assert "median width 8 horses" in line

    mostly_win = {"exchange": [("win", 1, 12), ("win", 3, 10), ("place", 4, 6)], "bookmaker": []}
    line = survivor_mix_line(mostly_win)
    assert "Most survivors" not in line
    assert "1 of 3 exchange, 0 of 0 bookmaker" in line


def test_survivor_mix_matches_the_real_2026_replay(frame):
    """Recount the survivors straight from run_sweep/survival, by label, and check that the
    bullet verdict_lines() prints carries the same counts."""
    report = "\n".join(verdict_lines(frame))
    for scenario in SCENARIOS:
        sw = run_sweep(frame, scenario)
        won = [s for s, r, st in zip(sw["shape"], sw["returned"], sw["staked"]) if r > st]
        surv = survival(won, scenario)
        kind_of = {lab: s[0] for s, lab in zip(sw["shape"], sw["label"])}
        held = surv.loc[surv["roi_20_25_pct"] > 0, "label"]
        n_place = sum(1 for lab in held if kind_of[lab] == "place")
        assert 0 < len(held) < len(won)
        assert f"{n_place} of {len(held)} {scenario}" in report
