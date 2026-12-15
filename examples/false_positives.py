"""Count how often random signals look significant, and redraw the README's chart.

Every signal here is noise, so each significant result is a false positive. A sound test at
the 5% level finds about 5% of them. The returns are independent normal draws, the easiest
case: real returns have structure that makes the uncalibrated tests worse.

Run from the repository root: ``uv run python examples/false_positives.py``
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

import dartboard

SESSIONS, NAMES = range(1260), range(300)
MARKETS, SIGNALS = 10, 200
PERSISTENCE = 0.986  # A name keeps its score for about 70 sessions.
HORIZONS = (5, 21, 63)
METHODS = ("Plain t-test", "Newey-West", "Dartboard")


class Theme(NamedTuple):
    """Chart colours of one colour scheme."""

    surface: str
    text: str
    muted: str
    grid: str
    series: tuple[str, str, str]


LIGHT = Theme("#ffffff", "#191919", "#666666", "#e6e6e6", ("#257de0", "#f47230", "#00b894"))
DARK = Theme("#191919", "#efefef", "#9c9c9c", "#333333", ("#338ced", "#e76624", "#00a888"))


def false_positive_rates(horizon: int) -> list[float]:
    """Return the share of random signals that each method calls significant at 5%."""
    found = []
    for market in range(MARKETS):
        random = np.random.default_rng(market)
        returns = pd.DataFrame(random.normal(0, 0.02, (len(SESSIONS), len(NAMES))))
        null = None
        for draw in range(SIGNALS):
            # Seeds from 1,000 keep these signals apart from the null distribution's own.
            signal = dartboard.persistent_noise(
                SESSIONS, NAMES, persistence=PERSISTENCE, seed=1000 + market, draw=draw
            )
            report = dartboard.evaluate(signal, returns, horizon=horizon)
            if null is None:
                null = dartboard.null_distribution(
                    returns, horizon=horizon, turnover=report.turnover, seed=market
                )
            found.append(
                (
                    stats.ttest_1samp(report.ic.dropna(), 0).pvalue <= 0.05,
                    abs(report.t_stat) >= 1.96,
                    null.p_value(report.t_stat) <= 0.05,
                )
            )
    return [float(share) for share in np.mean(found, axis=0)]


def chart(rates: dict[int, list[float]], theme: Theme) -> str:
    """Return a column chart of the rates as an SVG document."""
    left, right, top, bottom, width, height = 52, 20, 84, 44, 720, 360
    plot_width, plot_height = width - left - right, height - top - bottom

    def y(share: float) -> float:
        return top + plot_height * (1 - share)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" font-size="13" '
        'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        "<title>Share of random signals called significant at the 5% level</title>",
        f'<rect width="{width}" height="{height}" rx="8" fill="{theme.surface}"/>',
        f'<text x="{left - 36}" y="30" font-size="16" font-weight="600" fill="{theme.text}">'
        "Random signals called significant at the 5% level</text>",
    ]
    for k, (method, colour) in enumerate(zip(METHODS, theme.series, strict=True)):
        key = left - 36 + 130 * k
        parts.append(f'<rect x="{key}" y="47" width="12" height="12" rx="3" fill="{colour}"/>')
        parts.append(f'<text x="{key + 18}" y="58" fill="{theme.muted}">{method}</text>')
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
            f'stroke="{theme.grid}"/>'
            f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" '
            f'fill="{theme.muted}">{tick:.0%}</text>'
        )
    bar, gap, band = 24, 26, plot_width / len(rates)
    for group, (horizon, shares) in enumerate(rates.items()):
        centre = left + band * (group + 0.5)
        parts.append(
            f'<text x="{centre:.1f}" y="{height - 16}" text-anchor="middle" '
            f'fill="{theme.muted}">{horizon}-session returns</text>'
        )
        for k, (share, colour) in enumerate(zip(shares, theme.series, strict=True)):
            x = centre + (k - 1) * (bar + gap) - bar / 2
            tall = plot_height * share
            r = min(4.0, tall)
            parts.append(
                f'<path d="M{x:.1f} {y(0):.1f}v{r - tall:.1f}q0 {-r} {r} {-r}h{bar - 2 * r}'
                f'q{r} 0 {r} {r}v{tall - r:.1f}z" fill="{colour}"/>'
                f'<text x="{x + bar / 2:.1f}" y="{y(share) - 8:.1f}" text-anchor="middle" '
                f'font-weight="600" fill="{theme.text}">{share:.0%}</text>'
            )
    return "\n".join([*parts, "</svg>\n"])


def main() -> None:
    """Print the rates as a Markdown table and write the chart for both colour schemes."""
    rates = {horizon: false_positive_rates(horizon) for horizon in HORIZONS}
    print("| Forward return | " + " | ".join(METHODS) + " |")
    print("|---|" + "---:|" * len(METHODS))
    for horizon, shares in rates.items():
        print(f"| {horizon} sessions | " + " | ".join(f"{share:.1%}" for share in shares) + " |")
    docs = Path(__file__).parents[1] / "docs"
    for name, theme in (("light", LIGHT), ("dark", DARK)):
        (docs / f"false-positives-{name}.svg").write_text(chart(rates, theme))


if __name__ == "__main__":
    main()
