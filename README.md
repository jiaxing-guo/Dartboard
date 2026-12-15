<h1 align="center">Dartboard</h1>

<p align="center"><b>Alpha factor significance testing for Python: does your factor beat a dartboard?</b></p>

<p align="center">
  <a href="https://pypi.org/project/dartboard-quant/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/dartboard-quant"></a>
  <a href="https://github.com/jiaxing-guo/Dartboard/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/jiaxing-guo/Dartboard/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
  <img alt="Rust core" src="https://img.shields.io/badge/core-Rust-dea584">
  <img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-green">
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-orange">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#why-is-my-ic-t-statistic-so-high">Why it matters</a> ·
  <a href="#how-does-dartboard-compare">Comparison</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#api">API</a> ·
  <a href="#limitations">Limitations</a>
</p>

---

Dartboard is a Python library that tests whether an alpha factor (a trading signal that scores
many stocks each day) predicts returns better than luck. It computes the factor's rank
information coefficient (IC), then runs the same test on a thousand random factors with
similar turnover. The p-value is the share of random factors that do as well.

This matters because the usual test is far too easy to pass. In our simulation, a plain t-test
on overlapping 21-day returns called **66% of useless factors significant** at the 5% level.
Dartboard called 6%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jiaxing-guo/Dartboard/main/docs/false-positives-dark.svg">
  <img alt="False positive rates of three tests on useless factors, for holding periods of 5, 21 and 63 days. Plain t-test: 36%, 66% and 79%. Newey-West: 7%, 10% and 12%. Dartboard: 5%, 6% and 5%." src="https://raw.githubusercontent.com/jiaxing-guo/Dartboard/main/docs/false-positives-light.svg">
</picture>

The name comes from Burton Malkiel's *A Random Walk Down Wall Street* (1973), in which a
blindfolded monkey throwing darts at the stock pages picks as well as the experts.

## Features

- **p-values you can trust.** Random factors take the same test as yours, on your own returns.
- **Sector-neutral tests.** Rank stocks only against their own sector, industry or country.
- **Many factors at once.** Test a whole list over several holding periods, with p-values
  corrected for the number of tests.
- **Fast.** A multithreaded Rust core computes rank ICs more than 50 times faster than
  pandas or SciPy, so a thousand random factors take seconds.
- **Hard to misuse.** Prices passed as returns, percentages, unsorted dates and too few stocks
  raise clear errors instead of giving wrong answers.
- **Works with your data.** Takes pandas tables of dates by assets, or the date and asset
  `Series` that Alphalens uses. Only NumPy and pandas are required.

## Installation

```sh
pip install dartboard-quant
```

The package is called `dartboard-quant` and is imported as `dartboard`. It needs Python 3.12 or
later and comes ready to use on Linux, macOS and Windows. To build it from a checkout instead,
run `pip install .` with a [Rust toolchain](https://rustup.rs) (1.96 or later).

## Quick start

### Test one factor

This factor is pure noise, with a seed picked because it looks good:

```python
import numpy as np
import pandas as pd

import dartboard

dates = pd.bdate_range("2020-01-01", periods=1260)
stocks = [f"STOCK{number:03}" for number in range(500)]
random = np.random.default_rng(0)
returns = pd.DataFrame(random.normal(0, 0.02, (1260, 500)), dates, stocks)
factor = dartboard.generate_random_factor(dates, stocks, persistence=0.99, random_seed=29)

report = dartboard.evaluate_factor(factor, returns, holding_period=21)
print(report)
```

```text
Factor test, holding period of 21
  Dates with an IC               1,238
  Assets per date                500.0
  Mean rank IC                 +0.0085
  Newey-West t-statistic         +2.01
  Calibrated t-statistic         +1.79
  p-value                        0.074
  Top minus bottom quantile    +0.107%
  Top quantile turnover           0.33
```

The Newey–West t-statistic clears the usual bar of 1.96. Among random factors with similar
turnover, it is not rare enough to pass a 5% test.

### Test many factors

The more factors you try, the luckier the best one looks. These twenty are all noise:

```python
factors = {
    f"factor {number}": dartboard.generate_random_factor(
        dates, stocks, persistence=0.95, random_seed=1, factor_number=number
    )
    for number in range(1, 21)
}
results = dartboard.compare_factors(factors, returns, holding_periods=[5, 21])
best = results.nsmallest(3, "p_value").reset_index()
print(best[["factor", "holding_period", "p_value", "adjusted_p_value"]].round(3))
```

```text
      factor  holding_period  p_value  adjusted_p_value
0  factor 11               5    0.004             0.160
1  factor 12              21    0.017             0.682
2  factor 12               5    0.026             0.988
```

On its own, the best one looks convincing. After 40 tests, it is nothing special.

### Use your own data

Start from prices, your factor and a sector for each stock:

```python
returns = prices.pct_change(fill_method=None)
report = dartboard.evaluate_factor(factor, returns, holding_period=21, groups=sectors)
```

Returns are fractions: 0.01 means 1%. By default, a factor from today's close trades at
tomorrow's close; change that with `trading_delay`.

## Why is my IC t-statistic so high?

A t-statistic on the information coefficient is usually too large, for three reasons:

1. **Forward returns overlap.** Two neighboring 21-day returns share 20 days, so daily ICs are
   far from independent. A plain t-test ignores this.
2. **Corrections are approximate.** A Newey–West variance accounts for the overlap, but it is
   itself a noisy estimate that tends to be too small in a few years of data.
3. **Markets trend.** A slow factor keeps the same accidental exposures for months. If they pay
   off for a while, the factor looks skilled.

Dartboard handles all three at once. Random factors face the same returns, overlaps and
variance estimate as yours, so their t-statistics show what luck is worth in your test.

### False positive rates

Each number is the share of 2,000 useless factors that a test calls significant at the 5%
level. A sound test gives about 5%.

| Independent returns | Plain t-test | Newey-West | Dartboard |
|---|---:|---:|---:|
| 5-day holding period | 35.8% | 7.3% | 4.6% |
| 21-day holding period | 65.5% | 9.7% | 5.7% |
| 63-day holding period | 78.8% | 12.2% | 5.5% |

Independent returns are the easiest case. When sector returns trend, Newey–West misses much
more, and factors that favor whole sectors need `groups` (21-day holding period):

| Trending sectors | Newey-West | Dartboard | Dartboard with `groups` |
|---|---:|---:|---:|
| 0% of the factor is its sector | 16.2% | 4.9% | 5.6% |
| 30% of the factor is its sector | 18.8% | 7.4% | 5.6% |
| 70% of the factor is its sector | 18.6% | 7.6% | 5.6% |

Rates have a sampling error of one to two percentage points. Reproduce them with
[`examples/false_positives.py`](https://github.com/jiaxing-guo/Dartboard/blob/main/examples/false_positives.py).

## How does Dartboard compare?

| | Dartboard | [Alphalens](https://github.com/stefan-jansen/alphalens-reloaded) | [ml4t-diagnostic](https://github.com/ml4t/diagnostic), [factrix](https://github.com/awwesomeman/factrix), [skfolio](https://github.com/skfolio/skfolio) | Deflated Sharpe ratio |
|---|---|---|---|---|
| Question | Is this factor better than luck? | What does this factor look like? | Several, from factor analysis to portfolios | Is my best backtest just the luckiest? |
| IC significance | Random factors with similar turnover | Plain t-test | Newey–West or a similar correction | Not its purpose |
| Charts and backtests | No | Charts | Varies | No |

They work well together: explore a factor in Alphalens, test it here, and judge the final
strategy with a deflated Sharpe ratio.

## Performance

2,000 dates by 3,000 stocks, on a 14-core Apple Silicon laptop:

| Operation | Time |
|---|---:|
| Rank IC: `scipy.stats.spearmanr` for each date | 1.0 s |
| Rank IC: pandas rank and corrwith | 1.0 s |
| Rank IC: `compute_rank_ic` | 17 ms |
| One factor against 1,000 random ones: `evaluate_factor` | 3.7 s |
| The same within 11 sectors | 3.6 s |
| 20 factors against 2,000 random ones each: `compare_factors` | 35 s |

Factors with the same stocks and similar turnover share their random factors, so testing many
costs less than testing each alone. Reproduce the times with
[`examples/benchmark.py`](https://github.com/jiaxing-guo/Dartboard/blob/main/examples/benchmark.py).

## How it works

1. **Forward returns.** A factor from the close of day *t* trades at the close of day *t* +
   `trading_delay` and earns the returns of the next `holding_period` days.
2. **Rank IC.** Each day, the Spearman correlation between the factor and the forward returns.
   With `groups`, stocks are ranked within their group and the correlation pools the groups.
3. **t-statistic.** The mean IC over its Newey–West standard error, with twice the holding
   period as lags.
4. **Random factors.** Each one gives every stock a random score, which it keeps from day to
   day with a fixed probability. Dartboard picks the probability whose turnover is closest to
   your factor's, then runs steps 2 and 3 on every random factor.
5. **p-value.** The share of random factors with a t-statistic at least as far from zero,
   counting yours as one of them. The calibrated t-statistic is the standard normal value with
   the same p-value.
6. **Many tests.** `compare_factors` adjusts p-values with Holm's method, which stays valid
   when factors are related to each other.

The number of random factors limits what you can claim. With 1,000, the smallest p-value is
about 0.001 and the largest calibrated t-statistic is 3.29.

## API

| Name | Purpose |
|---|---|
| `evaluate_factor` | Test one factor; returns a `FactorReport` |
| `compare_factors` | Test many factors and holding periods; returns a `DataFrame` |
| `generate_random_factor` | A useless factor, to check your own backtest |
| `compute_forward_returns`, `rank_assets`, `compute_rank_ic`, `newey_west_t_statistic` | The steps of the test on their own |
| `FactorReport.null_distribution` | The t-statistics of the random factors |

Every function has a full docstring: try `help(dartboard.evaluate_factor)`. The Rust crate
works without Python too; run `cargo doc --open` for its documentation.

## Limitations

- **Trading costs are not included.** A significant factor can still lose money after costs.
- **One kind of randomness.** Random factors keep or redraw their scores, while a moving
  average changes smoothly. In our tests, 4% to 7% of useless moving averages passed the 5%
  test.
- **Sector bets need `groups`.** Without it, factors that favor whole sectors pass a little too
  often when sectors trend, as the second table shows.
- **Your data's flaws remain.** Survivorship bias and look-ahead affect your factor but not the
  random ones, so no p-value here can reveal them.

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
- Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal
  of Statistics.
- Phipson and Smyth (2010), *Permutation P-values Should Never Be Zero*, Statistical
  Applications in Genetics and Molecular Biology.
- Bailey and López de Prado (2014), *The Deflated Sharpe Ratio*, Journal of Portfolio
  Management.

## Author

Created by [Guo Jiaxing](https://github.com/jiaxing-guo).

## License

Copyright 2026 Guo Jiaxing. Released under the [Apache License 2.0](https://github.com/jiaxing-guo/Dartboard/blob/main/LICENSE). Dartboard is
research software and not investment advice.
