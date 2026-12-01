### Reproduction agents (paper, Table 4)

| Algorithm | Acc. last 100k | Regret at 2.5M | Acc. in 100k after rotations | Median recovery | Not recovered |
|---|---|---|---|---|---|
| NB2 | 71.6% ± 1.2 | 561k ± 33k | 56.6% | 80k | 0/40 |
| NB3 | 66.6% ± 1.9 | 787k ± 74k | 44.6% | 96k | 1/40 |
| Banditron | 57.4% ± 1.3 | 953k ± 4k | 48.0% | 48k | 0/40 |
| LinUCB | 55.0% ± 8.0 | 1,222k ± 39k | 13.9% | 360k | 14/40 |
| CTS | 50.1% ± 8.8 | 1,277k ± 56k | 13.2% | 297k | 16/40 |
| Random | 14.3% ± 0.1 | 1,968k ± 0k | 14.3% | 10k | 0/40 |

### NeuralBandit++ and extension agents (paper, Table 6)

| Algorithm | Acc. last 100k | Regret at 2.5M | Acc. in 100k after rotations | Median recovery | Not recovered |
|---|---|---|---|---|---|
| Ens-CE (NeuralBandit++) | 79.5% ± 0.2 | 409k ± 2k | 72.0% | 28k | 0/40 |
| Ens-CE, lr 0.1 | 78.2% ± 0.7 | 471k ± 9k | 64.9% | 47k | 0/40 |
| NB2 | 71.6% ± 1.2 | 561k ± 33k | 56.6% | 80k | 0/40 |
| Single NB1, cross-entropy (lr 0.1) | 72.5% ± 1.3 | 596k ± 116k | 58.8% | 74k | 1/40 |
| Single NB1 (squared error) | 66.3% ± 12.9 | 701k ± 170k | 50.9% | 82k | 6/40 |
| Ens-SE | 67.7% ± 13.0 | 748k ± 104k | 48.6% | 88k | 8/40 |
| Ens-SE + gamma = 0.005 | 58.5% ± 13.1 | 778k ± 144k | 49.1% | 65k | 11/40 |
| NB3 | 66.6% ± 1.9 | 787k ± 74k | 44.6% | 96k | 1/40 |
| Neural UCB (nu = 0.01, lambda = 1) | 61.8% ± 14.1 | 788k ± 195k | 46.6% | 88k | 9/40 |

Ten seeds, mean ± sample std (ddof=1). Recovery: steps until the 10k-step moving accuracy is back to 90% of its level in the 10k steps before the rotation; median over recovered cases; not recovered = not before the next rotation or the end (4 rotations x 10 seeds).
