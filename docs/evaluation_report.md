```
Melbourne Cup evaluation (leave-one-year-out; lower log loss is better)
Uniform winner log loss for a 24-runner field is ln 24 = 3.178.

All verified years (14 races), baseline = uniform
      model  races  win_ll  top3_ll  top3_ll_minus_uniform  ci_lo  ci_hi
    uniform     14   3.144    9.299                  0.000  0.000  0.000
fundamental     14   3.135    9.361                  0.062 -0.221  0.373

Market years [2020, 2021, 2022, 2023, 2024, 2025], baseline = market
      model  races  win_ll  top3_ll  top3_ll_minus_market  ci_lo  ci_hi
    uniform      6   3.135    9.270                -0.025 -1.521  1.538
     market      6   3.365    9.295                 0.000  0.000  0.000
fundamental      6   3.018    9.619                 0.324 -1.123  1.812
   combined      6   3.198    9.703                 0.408 -0.465  1.411

Verdict: combined did not beat the market on mean top-3 log loss (difference +0.408 nats, 95% CI [-0.465, +1.411]); the CI includes 0.
```
