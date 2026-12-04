# Privacy-Preserving Analytics Engine — Evaluation

## Differencing Attack (Target Customer #1, 300 orders)

- True bounded customer spend: `23724.09`
- Raw SQL differencing error: `0.0` (exact recovery)
- DP engine (eps=1.0) error: `20331.9572`

## Open-Domain Partition Leak Audit (`VIP_SINGLETON`, n=1)

- Raw SQL leaked singleton: `True`
- DP stability threshold tau: `30.6310`
- DP singleton leaks across 100 trials: `0` (0.0%)

## Empirical Distinguishing Audit (2,000 trials, claimed eps=1.0)

- Valid DP engine: empirical eps LB = `0.7489`, passed = `True`
- Broken half-sensitivity engine: empirical eps LB = `1.3804`, passed = `False`

## OpenDP 0.16.0 Cross-Check

- Laplace privacy map diff: `0.00e+00`, KS p-value = `0.2595`
- Gaussian zCDP rho diff: `1.11e-16`, KS p-value = `0.1701`

## Utility vs Epsilon (`SELECT SUM(amount) FROM orders`, 30 trials each)

| Epsilon | Median Relative Error | P90 Relative Error |
| ------- | --------------------- | ------------------ |
| 0.1     | 0.00185               | 0.01297            |
| 0.5     | 0.00091               | 0.00229            |
| 1.0     | 0.00040               | 0.00115            |
| 2.0     | 0.00021               | 0.00065            |
| 5.0     | 0.00012               | 0.00033            |

## Composition Accounting (per-query eps=0.2, delta=1e-5)

| Queries | Basic Epsilon | zCDP Epsilon | Savings |
| ------- | ------------- | ------------ | ------- |
| 1       | 0.2           | 0.2          | 0.0%    |
| 5       | 1.0           | 0.4496       | 55.04%  |
| 10      | 2.0           | 0.6383       | 68.08%  |
| 25      | 5.0           | 1.0172       | 79.66%  |
| 50      | 10.0          | 1.4512       | 85.49%  |
