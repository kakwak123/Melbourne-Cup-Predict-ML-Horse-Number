# Melbourne Cup 2026: final $100 card (race day, 3 Nov)

Race: Tuesday 3 November 2026, Flemington R7, 3:00pm AEDT. Track: Soft 5.
Field: 23 runners. Prices: race-morning board (races.com.au), cross-checked against Ladbrokes.
Supersedes `2026_betting_card_provisional.md` (written 27 Oct, pre-draw).

## What changed since the provisional card

1. **#9 Asterix (NZ) scratched at 10:33am** on stewards' orders — Penetrene applied to both
   forelegs on race morning, inquiry ongoing. Field is 23. Asterix was a provisional Card C pick.
2. **Stinger Glass (JPN) and Saint George never made the field.** Both were in provisional
   Cards A and B.
3. **The market compressed.** Hopewell Rock plunged $11 to $5.50 and took favouritism off
   Point Of Law ($6.50 to $7.50). Nothing is $101 or longer any more, so the provisional
   Card C's seven horses no longer exist at those prices.

The strategies are unchanged. `src/strategies.py` addresses runners purely by market rank
(`long_ranks = range(7, 17)`, i.e. 1-indexed ranks 8-17), so the only work was re-ranking the
live board and re-applying the rules.

*Correction (2026-12-01): "the strategies are unchanged" means unchanged from the provisional
card, not that they come from `src/strategies.py`. Card A is that file's "longshot spread $10 x
ranks 8-17", but Card B (selected below) is not in `src/strategies.py`: its file's "mixed" strategy
is $40 win / $30 place 4-6 / $30 trifecta on ranks 2-6, not $60 / $24 / $16 on ranks 6-10. Card B's
-36% / -44% backtest was re-run with `settle()` and reproduces ($179 / $0 / $147 / $29 / $0 / $30
at exchange prices). On 2026 itself Card B returned about $43.78 (exchange) / $35.73 (bookmaker)
from the Juja Kibo place bet; see `docs/2026_counterfactual.md`, which now replays both cards.*

## What the evidence supports (and doesn't)

- 6 Cups of Betfair prices (2020-2025), verified results, leave-one-year-out scoring.
- Nothing beat guessing: not the market, not weight/barrier, not a blend. There is no edge.
- The favourite lost all six Cups. Winners were the market's 4th, 4th, 7th, 9th, 11th and 23rd
  choice. 13 of 18 placegetters came from outside the top three.
- The bet shapes were chosen after seeing these same six Cups, so every number below is
  in-sample, not a forecast.
- Card B's backtested ROI is -36% (exchange) / -44% (bookmaker), worse than Card A's -9% / -20%.
  It paid something in 4 of 6 Cups but beat the $100 stake in only 2 of 6, and its trifecta slice
  never hit once. Expect to lose roughly $35-45 of the $100. Fun budget, not an investment.
- Barriers below are reference only. Barrier and weight showed no predictive power, so they are
  not used to select or filter anything.

## Live market board (23 runners)

| Rank | # | Horse | Bar | Wgt | Odds |
| ---- | -- | ----------------------- | -- | ---- | ----- |
| 1 | 12 | Hopewell Rock (GB) | 15 | 54.5 | $5.50 |
| 2 | 20 | Point Of Law (GB) | 9 | 53.0 | $7.50 |
| 3 | 2 | Trustyourinstinct (IRE) | 18 | 57.0 | $9.00 |
| 4 | 16 | So You Are | 7 | 54.0 | $11 |
| 5 | 24 | Shockletz (NZ) | 17 | 51.0 | $11 |
| 6 | 11 | Juja Kibo (IRE) | 14 | 55.0 | $14 |
| 7 | 4 | Middle Earth (GB) | 1 | 56.5 | $17 |
| 8 | 1 | Sons And Lovers (GB) | 3 | 57.5 | $21 |
| 9 | 14 | Soul Of Spain (IRE) | 5 | 54.5 | $21 |
| 10 | 18 | James J Braddock (GB) | 24 | 53.5 | $21 |
| 11 | 10 | Goodie Two Shoes (IRE) | 19 | 55.0 | $23 |
| 12 | 6 | Enfjaar (IRE) | 8 | 56.0 | $26 |
| 13 | 22 | Mr Monaco (GB) | 16 | 52.5 | $26 |
| 14 | 23 | Zakouma | 10 | 52.0 | $26 |
| 15 | 15 | Zahrann (IRE) | 11 | 54.5 | $34 |
| 16 | 8 | Wine Dark Sea (GB) | 23 | 56.0 | $35 |
| 17 | 19 | Kizlyar (IRE) | 20 | 53.5 | $41 |
| 18 | 17 | Future History (GB) | 12 | 53.5 | $51 |
| 19 | 3 | Knight's Choice | 2 | 56.5 | $61 |
| 20 | 5 | Vauban (FR) | 22 | 56.5 | $61 |
| 21 | 7 | Royal Supremacy (IRE) | 21 | 56.0 | $71 |
| 22 | 13 | Onesmoothoperator (USA) | 13 | 54.5 | $71 |
| 23 | 21 | Strictly Business | 4 | 53.0 | $81 |

Scratched: #9 Asterix (NZ), barrier 6.

Ranks 8/9/10 are a three-way tie at $21 and ranks 21/22 a two-way tie at $71. Tie-break order is
arbitrary, as in the provisional card.

## The card: Card B, $100 (chosen for hit rate, not ROI)

### Leg 1 — win spread, $6 each on market ranks 8-17 ($60)

| # | Horse | Odds | Pays |
| -- | ----------------- | ----- | ---- |
| 1 | Sons And Lovers | $21 | $126 |
| 14 | Soul Of Spain | $21 | $126 |
| 18 | James J Braddock | $21 | $126 |
| 10 | Goodie Two Shoes | $23 | $138 |
| 6 | Enfjaar | $26 | $156 |
| 22 | Mr Monaco | $26 | $156 |
| 23 | Zakouma | $26 | $156 |
| 15 | Zahrann | $34 | $204 |
| 8 | Wine Dark Sea | $35 | $210 |
| 19 | Kizlyar | $41 | $246 |

Combined book-implied win chance about 38%; after bookmaker margin, true chance about 33%.
Nothing here is on the favourite.

### Leg 2 — place, $8 each on market ranks 4-6 ($24)

| # | Horse | Win odds | Approx. place |
| -- | ----------- | -------- | ------------- |
| 16 | So You Are | $11 | ~$3.40 → ~$27 |
| 24 | Shockletz | $11 | ~$3.40 → ~$27 |
| 11 | Juja Kibo | $14 | ~$4.20 → ~$34 |

Place dividends are not fixed until settlement; take whatever the site shows. Roughly a 55-60%
chance at least one of the three places. That is where Card B's hit rate comes from, and also why
it usually pays less than the $100 staked.

### Leg 3 — boxed trifecta, market ranks 6-10 ($16)

Box: **#11 Juja Kibo, #4 Middle Earth, #1 Sons And Lovers, #14 Soul Of Spain, #18 James J Braddock.**

60 combinations. $16 / 60 = 26.7% flexi, so you collect 26.7% of the declared dividend. This slice
never hit in six backtested Cups and the repo's historical dividends for it are simulated, not
real tote results. Treat it as a lottery ticket.

**Total: $60 + $24 + $16 = $100.**

## Alternatives considered (not taken)

- **Card A** — ten $10 win bets on ranks 8-17. Best backtested ROI of anything tested
  (-9% exchange / -20% bookmaker), about a 33% chance of collecting $210-$410. Rejected only
  because it pays less often than Card B.
- **Card C, the $1,000 shot** — stake $1,000/price on the six longest (Strictly Business $13,
  Royal Supremacy $15, Onesmoothoperator $15, Knight's Choice $17, Vauban $17, Future History $20;
  $97 total). About an 8% chance of $1,020+ and a 92% chance of losing the lot. Same expected loss
  as Card A in dollars, far higher variance.

## Execution checklist (before 3:00pm AEDT)

1. Re-check the board on your own site. Prices move and bookmakers differ. If the order has
   shifted, re-rank by your site's prices and re-pick ranks 8-17 (win), 4-6 (place), 6-10
   (trifecta). The rank rule is the strategy; the names are just today's output of it.
2. If anything else is scratched, drop it and move its stake to the next rank down. A scratching
   this late is not replaced.
3. Watch Goodie Two Shoes ($23, rank 11) — one tick outside the win spread. If it firms past any
   of the three $21 horses it comes in and the drifter goes out.
   *Correction (2026-12-01): rank 11 is already inside the win spread (ranks 8-17, Leg 1 above).
   It is one place outside Leg 3's trifecta box (ranks 6-10); firming past a $21 horse would move
   it into the box, not into the win spread.*
4. Hopewell Rock's plunge is not a reason to back it. It is the reason the mid-market prices you
   are taking got slightly better.
5. The $100 is the whole budget. No top-ups, no chasing after the race.

Source disagreement noted on the morning board: Wine Dark Sea $35 vs $41, Royal Supremacy and
Onesmoothoperator $71 vs $67 between races.com.au and Ladbrokes.
