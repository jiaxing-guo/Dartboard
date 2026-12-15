"""Count how often random factors look significant, and redraw the README's chart.

Every factor here is noise, so each significant result is a false positive. A sound test at
the 5% level finds about 5% of them. Two markets are simulated:

- Independent returns, the easiest case for every test.
- Trending sectors: each asset also earns the return of its sector, and sector returns drift
  up or down for weeks. Some factors take part of their score from a random sector score.

Run from the repository root: ``uv run python examples/false_positives.py``
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

import dartboard

NUM_DATES, NUM_ASSETS, NUM_SECTORS = 1260, 300, 10
NUM_MARKETS, FACTORS_PER_MARKET = 20, 100
PERSISTENCE = 0.986  # An asset keeps its score for about 70 dates.
HOLDING_PERIODS = (5, 21, 63)
SECTOR_SHARES = (0.0, 0.3, 0.7)
NUM_RANDOM_FACTORS = 2000
METHODS = ("Plain t-test", "Newey-West", "Dartboard")


class Theme(NamedTuple):
    """Chart colors of one color scheme."""

    surface: str
    text: str
    muted: str
    grid: str
    methods: tuple[str, str, str]


LIGHT = Theme("#ffffff", "#191919", "#666666", "#e6e6e6", ("#257de0", "#f47230", "#00b894"))
DARK = Theme("#191919", "#efefef", "#9c9c9c", "#333333", ("#338ced", "#e76624", "#00a888"))


def simulate_market(
    random: np.random.Generator, *, trending_sectors: bool
) -> tuple[pd.DataFrame, pd.Series]:
    """Return daily returns and the sector of each asset."""
    sectors = pd.Series(random.integers(0, NUM_SECTORS, NUM_ASSETS))
    returns = random.normal(0, 0.02, (NUM_DATES, NUM_ASSETS))
    if trending_sectors:
        shocks = random.normal(0, 0.0015, (NUM_DATES, NUM_SECTORS))
        trends = np.zeros((NUM_DATES, NUM_SECTORS))
        for date in range(1, NUM_DATES):
            trends[date] = 0.98 * trends[date - 1] + shocks[date]
        sector_returns = trends + random.normal(0, 0.008, (NUM_DATES, NUM_SECTORS))
        returns += sector_returns[:, sectors]
    return pd.DataFrame(returns), sectors


def simulate_useless_factor(
    random: np.random.Generator, sectors: pd.Series, sector_share: float
) -> pd.DataFrame:
    """Return noise that takes ``sector_share`` of its variance from the asset's sector."""

    def noise(num_columns: int) -> pd.DataFrame:
        return dartboard.generate_random_factor(
            range(NUM_DATES),
            range(num_columns),
            persistence=PERSISTENCE,
            random_seed=int(random.integers(2**40)),
        )

    asset_scores = noise(NUM_ASSETS) - 0.5
    sector_scores = noise(NUM_SECTORS)[sectors].to_numpy() - 0.5
    factor: pd.DataFrame = (
        np.sqrt(1 - sector_share) * asset_scores + np.sqrt(sector_share) * sector_scores
    )
    return factor


def independent_market_rates(holding_period: int) -> list[float]:
    """Return the share of useless factors that each method calls significant."""
    is_significant = []
    for market in range(NUM_MARKETS):
        random = np.random.default_rng([holding_period, market])
        returns, sectors = simulate_market(random, trending_sectors=False)
        factors = {
            str(number): simulate_useless_factor(random, sectors, 0.0)
            for number in range(FACTORS_PER_MARKET)
        }
        table = dartboard.compare_factors(
            factors,
            returns,
            holding_periods=[holding_period],
            num_random_factors=NUM_RANDOM_FACTORS,
        )
        forward_returns = dartboard.compute_forward_returns(returns, holding_period=holding_period)
        for factor, t_statistic, p_value in zip(
            factors.values(), table["t_statistic"], table["p_value"], strict=True
        ):
            ic = dartboard.compute_rank_ic(factor, forward_returns).dropna()
            plain_p_value = stats.ttest_1samp(ic, 0).pvalue
            is_significant.append(
                (plain_p_value <= 0.05, abs(t_statistic) >= 1.96, p_value <= 0.05)
            )
    return [float(share) for share in np.mean(is_significant, axis=0)]


def trending_market_rates(sector_share: float, holding_period: int = 21) -> list[float]:
    """Return the rates of Newey-West, Dartboard, and Dartboard within sectors."""
    is_significant = []
    for market in range(NUM_MARKETS):
        random = np.random.default_rng([100, market])
        returns, sectors = simulate_market(random, trending_sectors=True)
        factors = {
            str(number): simulate_useless_factor(random, sectors, sector_share)
            for number in range(FACTORS_PER_MARKET)
        }
        across = dartboard.compare_factors(
            factors,
            returns,
            holding_periods=[holding_period],
            num_random_factors=NUM_RANDOM_FACTORS,
        )
        within = dartboard.compare_factors(
            factors,
            returns,
            holding_periods=[holding_period],
            groups=sectors,
            num_random_factors=NUM_RANDOM_FACTORS,
        )
        is_significant.append(
            (
                (across["t_statistic"].abs() >= 1.96).mean(),
                (across["p_value"] <= 0.05).mean(),
                (within["p_value"] <= 0.05).mean(),
            )
        )
    return [float(share) for share in np.mean(is_significant, axis=0)]


def print_table(header: tuple[str, ...], rows: dict[str, list[float]]) -> None:
    """Print rates as a Markdown table."""
    print("| " + " | ".join(header) + " |")
    print("|---|" + "---:|" * (len(header) - 1))
    for label, rates in rows.items():
        print(f"| {label} | " + " | ".join(f"{rate:.1%}" for rate in rates) + " |")


def draw_chart(rates: dict[int, list[float]], theme: Theme) -> str:
    """Return a column chart of the false positive rates as an SVG document."""
    left, right, top, bottom, width, height = 52, 20, 84, 44, 720, 360
    plot_width, plot_height = width - left - right, height - top - bottom

    def y(share: float) -> float:
        return top + plot_height * (1 - share)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" font-size="13" '
        'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        "<title>Share of random factors called significant at the 5% level</title>",
        f'<rect width="{width}" height="{height}" rx="8" fill="{theme.surface}"/>',
        f'<text x="{left - 36}" y="30" font-size="16" font-weight="600" fill="{theme.text}">'
        "Random factors called significant at the 5% level</text>",
    ]
    for k, (method, color) in enumerate(zip(METHODS, theme.methods, strict=True)):
        key = left - 36 + 130 * k
        parts.append(f'<rect x="{key}" y="47" width="12" height="12" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{key + 18}" y="58" fill="{theme.muted}">{method}</text>')
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
            f'stroke="{theme.grid}"/>'
            f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" '
            f'fill="{theme.muted}">{tick:.0%}</text>'
        )
    bar, gap, band = 24, 26, plot_width / len(rates)
    for group, (holding_period, shares) in enumerate(rates.items()):
        centre = left + band * (group + 0.5)
        parts.append(
            f'<text x="{centre:.1f}" y="{height - 16}" text-anchor="middle" '
            f'fill="{theme.muted}">{holding_period}-day holding period</text>'
        )
        for k, (share, color) in enumerate(zip(shares, theme.methods, strict=True)):
            x = centre + (k - 1) * (bar + gap) - bar / 2
            tall = plot_height * share
            r = min(4.0, tall)
            parts.append(
                f'<path d="M{x:.1f} {y(0):.1f}v{r - tall:.1f}q0 {-r} {r} {-r}h{bar - 2 * r}'
                f'q{r} 0 {r} {r}v{tall - r:.1f}z" fill="{color}"/>'
                f'<text x="{x + bar / 2:.1f}" y="{y(share) - 8:.1f}" text-anchor="middle" '
                f'font-weight="600" fill="{theme.text}">{share:.0%}</text>'
            )
    return "\n".join([*parts, "</svg>\n"])


def main() -> None:
    """Print the rates as Markdown tables and write the chart for both color schemes."""
    rates = {period: independent_market_rates(period) for period in HOLDING_PERIODS}
    print_table(
        ("Independent returns", *METHODS),
        {f"{period}-day holding period": shares for period, shares in rates.items()},
    )
    docs = Path(__file__).parents[1] / "docs"
    for name, theme in (("light", LIGHT), ("dark", DARK)):
        (docs / f"false-positives-{name}.svg").write_text(
            draw_chart(rates, theme), encoding="utf-8"
        )
    print()
    print_table(
        ("Trending sectors", "Newey-West", "Dartboard", "Dartboard with `groups`"),
        {
            f"{share:.0%} of the factor is its sector": trending_market_rates(share)
            for share in SECTOR_SHARES
        },
    )


if __name__ == "__main__":
    main()
