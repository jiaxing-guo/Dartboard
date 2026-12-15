<h1 align="center">Dartboard</h1>

<p align="center"><b>Does your signal beat a dartboard?</b></p>

<p align="center">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
  <img alt="Rust core" src="https://img.shields.io/badge/core-Rust-dea584">
  <img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-green">
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-orange">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#why-dartboard">Why Dartboard</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#api">API</a> ·
  <a href="#limitations">Limitations</a>
</p>

---

Dartboard tests cross-sectional trading signals: does a high score today come before a high
return tomorrow? It computes rank ICs, quantile returns, turnover and Newey–West t-statistics
on pandas tables. Then it throws the darts: it runs the same test on thousands of random
signals that change as fast as yours, and tells you how often luck alone does as well.

The name comes from Burton Malkiel's *A Random Walk Down Wall Street* (1973), in which a
blindfolded monkey throwing darts at the stock pages picks as well as the experts.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/false-positives-dark.svg">
  <img alt="Column chart. A plain t-test calls 34%, 62% and 78% of random signals significant at 5, 21 and 63 sessions. Newey-West calls 7%, 8% and 11%. Dartboard calls 5%, 5% and 4%." src="docs/false-positives-light.svg">
</picture>

## Features

- **Calibrated significance.** p-values and t-statistics come from random signals tested on
  your own returns, not from a normal table.
- **Matched noise.** Random signals get the turnover of the signal they are compared with,
  because slow signals get lucky more often than fast ones.
- **Fast.** A multithreaded Rust core computes rank ICs about 60 times faster than pandas or
  SciPy, which makes a thousand random signals a matter of seconds.
- **Careful with data.** Universes that change, missing values, ties, trading delays and
  total losses all have defined behavior. Misaligned tables raise an error.
- **Small.** Nine public names, full type hints, and only NumPy and pandas as dependencies.

## Installation

Dartboard is not on PyPI yet. From a checkout, with a [Rust toolchain](https://rustup.rs)
(1.96 or later):

```sh
pip install .
```

## Quick start

Every table is a `DataFrame` of sessions by names. This signal is pure noise, with a seed
picked because it looks good:

```python
import numpy as np
import pandas as pd

import dartboard

sessions = pd.bdate_range("2020-01-01", periods=1260)
names = [f"N{i:03}" for i in range(500)]
random = np.random.default_rng(0)
returns = pd.DataFrame(random.normal(0, 0.02, (1260, 500)), sessions, names)
signal = dartboard.persistent_noise(sessions, names, persistence=0.99, seed=11)

report = dartboard.evaluate(signal, returns, horizon=21)
null = dartboard.null_distribution(returns, horizon=21, turnover=report.turnover)

print(report)
print(f"  Calibrated t-statistic {null.calibrate(report.t_stat):+15.2f}")
print(f"  p-value                {null.p_value(report.t_stat):15.3f}")
```

```text
Signal test, 21-session returns
  Sessions with an IC              1,238
  Names per session                500.0
  Mean rank IC                   +0.0105
  t-statistic (42 lags)            +2.19
  Top minus bottom quantile      +0.171%
  Top quantile turnover             0.34
  Calibrated t-statistic           +1.89
  p-value                          0.059
```

The Newey–West t-statistic clears the usual bar of 1.96. Among random signals of the same
speed, it is not rare enough to pass a 5% test.

To use your own data, start from prices and a table of scores:

```python
returns = prices.pct_change(fill_method=None)
report = dartboard.evaluate(scores.reindex_like(returns), returns, horizon=21, universe=universe)
```

Coming from Alphalens? `factor.unstack()` turns its date and asset index into this layout.

## Why Dartboard

The t-statistic of an information coefficient (IC) is usually too large, for three reasons:

1. **Forward returns overlap.** Two neighboring 21-day returns share 20 days, so daily ICs
   are far from independent. A plain t-test, as in
   [Alphalens](https://github.com/stefan-jansen/alphalens-reloaded), ignores this.
2. **Corrections are approximate.** A Newey–West variance accounts for the overlap, but it is
   itself a noisy estimate that tends to be too small in a few years of data.
3. **Markets have memory.** A slow signal keeps the same accidental exposures for months. If
   they pay off for a while, the signal looks skilled.

Simulation handles all three at once. The random signals face the same returns, overlaps and
variance estimate as yours, so their t-statistics show what luck is worth in your test.

The chart above counts false positives among 2,000 random signals per horizon:

| Forward return | Plain t-test | Newey-West | Dartboard |
|---|---:|---:|---:|
| 5 sessions | 34.0% | 7.4% | 5.1% |
| 21 sessions | 62.1% | 8.2% | 4.7% |
| 63 sessions | 77.8% | 11.0% | 4.5% |

These returns are independent normal draws, the easiest case. Rates have a sampling error of
about one percentage point. Reproduce them with `examples/false_positives.py`.

### Compared with other tools

| | Dartboard | Alphalens | Deflated Sharpe ratio, PBO |
|---|---|---|---|
| Question | Is this signal better than noise? | What does this signal look like? | Did I pick the best of many backtests? |
| Significance | Simulated, matched on turnover | Plain t-test | Corrected for the number of trials |
| Output | Numbers | Charts and tear sheets | One probability |

They answer different questions and work well together. Dartboard judges one signal at a time:
if you tried a hundred, correct its p-value for that as well.

## Performance

2,000 sessions by 3,000 names, on a 14-core Apple Silicon laptop:

| Operation | Time |
|---|---:|
| Rank IC, `scipy.stats.spearmanr` per session | 0.95 s |
| Rank IC, pandas rank and corrwith | 0.97 s |
| Rank IC, `dartboard.rank_ic` | 16 ms |
| Full test, `dartboard.evaluate` | 42 ms |
| 1,000 random signals, `dartboard.null_distribution` | 3.3 s |

Reproduce them with `examples/benchmark.py`.

## How it works

1. **Forward returns.** A signal from the close of session *t* trades at the close of *t* +
   `delay` and earns the next `horizon` returns.
2. **Rank IC.** In each session, the Spearman correlation between scores and forward returns.
3. **t-statistic.** The mean IC over its Newey–West standard error, with `2 * horizon` lags.
4. **Null distribution.** Each random signal gives every name a uniform score, which it keeps
   from one session to the next with a fixed probability. Dartboard finds the probability that
   reproduces your signal's turnover, then runs steps 2 and 3 on every random signal.
5. **Calibration.** The p-value is the share of random signals with a t-statistic at least as
   far from zero, counting yours as one of them. The calibrated t-statistic is the standard
   normal value with the same p-value.

The number of draws limits what you can claim. With 1,000 draws the smallest p-value is about
0.001 and the largest calibrated t-statistic is 3.29.

## API

| Name | Purpose |
|---|---|
| `evaluate` | Test a signal; returns a `SignalReport` |
| `null_distribution` | Test random signals of the same speed; returns a `NullDistribution` |
| `NullDistribution.p_value` | Two-sided p-value of a t-statistic |
| `NullDistribution.calibrate` | Standard normal equivalent of a t-statistic |
| `persistent_noise` | One random signal, to check your own pipeline |
| `forward_returns`, `rank`, `rank_ic`, `newey_west_t` | The steps of the test on their own |

Every function has a full docstring: try `help(dartboard.evaluate)`. The Rust crate works without
Python too; run `cargo doc --open` for its documentation.

## Limitations

- **Costs are not included.** A significant IC can still lose money after trading costs.
- **One kind of noise.** Random signals keep or redraw their scores. A moving-window signal
  changes more smoothly, so matching its turnover is an approximation.
- **Your data's flaws remain.** Survivorship bias and look-ahead in the inputs affect your
  signal but not the noise, so calibration cannot find them.

## Contributing

Bug reports and pull requests are welcome, above all on the statistics, on other platforms and
on performance. To set up with [uv](https://docs.astral.sh/uv/) and run every check:

```sh
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
cargo test && cargo clippy --all-targets --features python -- -D warnings
```

Please add a test with each change in behavior, and a benchmark with each claim about speed.

## References

- Newey and West (1987), *A Simple, Positive Semi-Definite, Heteroskedasticity and
  Autocorrelation Consistent Covariance Matrix*, Econometrica.
- Kiefer and Vogelsang (2005), *A New Asymptotic Theory for
  Heteroskedasticity-Autocorrelation Robust Tests*, Econometric Theory.
- Phipson and Smyth (2010), *Permutation P-values Should Never Be Zero*, Statistical
  Applications in Genetics and Molecular Biology.
- Bailey and López de Prado (2014), *The Deflated Sharpe Ratio*, Journal of Portfolio
  Management.

## Author

Created by [Guo Jiaxing](https://github.com/jiaxing-guo).

## License

Copyright 2026 Guo Jiaxing. Released under the [Apache License 2.0](LICENSE). Dartboard is
research software and not investment advice.
