| Setting | Rule A | Rule B (weight 1) | Capped rule C (weight ≤ 10) | Rule C (weight up to 1,400) |
|---|---|---|---|---|
| NB2, stationary, seed 0 | 350k (81.9%) | 356k (81.8%) | 407k (78.6%) | 755k (64.4%) |
| NB3, stationary, seed 0 | 606k (73.0%) | 586k (74.4%) | 2,021k (11.7%) | 1,179k (46.1%) |
| NB2, stationary, 10 seeds | 361k ± 8k (81.3%) | 361k ± 8k (81.2%); higher regret than A on 5/10 seeds | 397k ± 9k (79.2%); higher regret than A on 10/10 seeds | 802k ± 38k (63.6%); higher regret than A on 10/10 seeds |
| NB3, stationary, 10 seeds | 577k ± 14k (73.3%) | 581k ± 17k (73.0%); higher regret than A on 5/10 seeds | 998k ± 579k (58.3%); 2/10 collapsed; higher regret than A on 8/10 seeds | 1,521k ± 443k (31.6%); 3/10 collapsed; higher regret than A on 10/10 seeds |
| NB2, drift, 10 seeds | 561k ± 33k (71.6%) | 590k ± 26k (71.4%); higher regret than A on 7/10 seeds | 596k ± 32k (70.7%); higher regret than A on 9/10 seeds | 1,024k ± 30k (56.4%); higher regret than A on 10/10 seeds |
| NB3, drift, 10 seeds | 787k ± 74k (66.6%) | 779k ± 31k (66.9%); higher regret than A on 6/10 seeds | 1,420k ± 441k (28.1%); 6/10 collapsed; higher regret than A on 10/10 seeds | 1,886k ± 108k (2.6%); 10/10 collapsed; higher regret than A on 10/10 seeds |
| 15 single models, stationary, seed 0 | 339k–776k (best C=100, lr 1) | 334k–758k (best C=100, lr 1) | – | 721k–2,094k (best C=5, lr 0.01) |

Cells: cumulative regret at 2.5M steps (mean last-100k accuracy in brackets). 10-seed cells: mean ± sample std (ddof=1); collapsed = last-100k accuracy < 20%; "higher regret than A" compares the same seed (same start row).
