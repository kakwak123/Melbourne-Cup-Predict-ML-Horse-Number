import pytest

from scripts.replay_2026 import (CARD_A, RACEDAY_CARDS, SELECTED_CARD, build_2026_frame,
                                 replay_cards, selected_card_lines)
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
