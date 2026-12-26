# Data card: Elliptic Bitcoin transactions

**Source:** <https://www.kaggle.com/datasets/ellipticco/elliptic-data-set>, released with Weber et al. (2019),
*Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*,
[arXiv:1908.02591](https://arxiv.org/abs/1908.02591).

**Licence:** not yet verified for this project. Read the terms on the Kaggle page before sharing data or publishing.

**Real or synthetic:** real Bitcoin transactions, anonymised.

| Item | Value |
|---|---|
| Transactions | 203,769 |
| Payment-flow edges | 234,355 (never cross a time step) |
| Illicit / licit / unknown | 4,545 / 42,019 / 157,205 |
| Features | 165 per transaction (93 local, 72 aggregated from neighbours), names withheld, already scaled by the publisher |
| Time steps | 49 |
| Missing values | none found |
| Rows identical apart from the ID | 34 (kept) |

## Splits used

| Split | Time steps | Labelled rows | Illicit share |
|---|---|---|---|
| Train | 1-29 | 26,381 | 10.9% |
| Validation | 30-34 | 3,513 | 16.8% |
| Test | 35-49 | 16,670 | 6.5% |

## Things to know

- A dark market closed at time step 43 (Weber et al. 2019). Models trained before it perform far worse afterwards.
- Unknown-label rows are not used to train or score classifiers. They are used for scaling and for label-free features.
- The data is anti-money-laundering data. It says nothing about credit card, bank or mobile money fraud.
- The optional ULB card dataset is supported by the loader but has not been run.
