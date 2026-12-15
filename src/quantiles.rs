//! Mean returns by factor quantile and the turnover of the top quantile.

use rayon::prelude::*;

use crate::{
    PanelView,
    information_coefficient::{RankValue, collect_known_values, group_lookup, rank_within_groups},
    panel::assert_group_shape,
};

/// What the quantiles of a factor earned and how fast the top one changed.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantileSummary {
    /// Mean forward return of each quantile, lowest factor first. Each date counts once.
    pub mean_returns: Vec<f64>,
    /// Mean number of ranked assets on a date.
    pub average_asset_count: f64,
    /// Turnover of the top quantile, as [`compute_top_quantile_turnover`].
    pub top_quantile_turnover: f64,
}

/// Sorts the assets of each date into quantiles by factor and averages their returns.
///
/// An asset with rank `r` of `n` is in quantile `ceil(num_quantiles * (r - 1/2) / n)`. Tied
/// assets share a quantile, and the lowest and highest quantiles are equally large. With
/// `groups`, assets are ranked within their own group, so every quantile holds its share of
/// each group. Assets without a forward return keep their place in the ranking, but do not
/// count in the mean return.
///
/// # Panics
///
/// Panics if the panels differ in shape.
pub fn summarize_quantiles<V: RankValue>(
    factor: PanelView<V>,
    forward_returns: PanelView<f64>,
    universe: PanelView<bool>,
    groups: Option<PanelView<u32>>,
    num_quantiles: usize,
    holding_period: usize,
) -> QuantileSummary {
    let shape = factor.shape();
    assert_eq!(shape, forward_returns.shape(), "panels differ in shape");
    let dates = map_dates(factor, universe, groups, num_quantiles, |date, assets| {
        let mut sums = vec![(0.0, 0usize); num_quantiles];
        for &(asset, quantile) in assets {
            let forward_return = forward_returns.get(date, asset as usize);
            if !forward_return.is_nan() {
                sums[quantile].0 += forward_return;
                sums[quantile].1 += 1;
            }
        }
        DateSummary {
            mean_returns: sums.iter().map(|&(sum, n)| sum / n as f64).collect(),
            asset_count: assets.len(),
            top_quantile: top_quantile_assets(assets, num_quantiles),
        }
    });
    let top_quantiles: Vec<_> = dates.iter().map(|date| &date.top_quantile[..]).collect();
    QuantileSummary {
        mean_returns: (0..num_quantiles)
            .map(|quantile| mean_of_known(dates.iter().map(|date| date.mean_returns[quantile])))
            .collect(),
        average_asset_count: mean_of_known(dates.iter().map(|date| date.asset_count as f64)),
        top_quantile_turnover: mean_turnover(&top_quantiles, holding_period),
    }
}

/// Returns the mean turnover of the top quantile over a holding period.
///
/// Turnover is the sum of absolute changes in the top quantile's equal weights: 0 if it holds
/// the same assets as one holding period earlier, and 2 if it holds only new ones. Dates
/// without a top quantile are skipped. Returns NaN if no two dates that far apart have one.
///
/// # Panics
///
/// Panics if the panels differ in shape.
pub fn compute_top_quantile_turnover<V: RankValue>(
    factor: PanelView<V>,
    universe: PanelView<bool>,
    groups: Option<PanelView<u32>>,
    num_quantiles: usize,
    holding_period: usize,
) -> f64 {
    let dates = map_dates(factor, universe, groups, num_quantiles, |_, assets| {
        top_quantile_assets(assets, num_quantiles)
    });
    let top_quantiles: Vec<_> = dates.iter().map(|assets| &assets[..]).collect();
    mean_turnover(&top_quantiles, holding_period)
}

/// The quantiles of one date.
struct DateSummary {
    mean_returns: Vec<f64>,
    asset_count: usize,
    top_quantile: Vec<u32>,
}

/// Calls `summarize` for each date with its ranked assets and their quantiles from 0.
fn map_dates<V: RankValue, T: Send>(
    factor: PanelView<V>,
    universe: PanelView<bool>,
    groups: Option<PanelView<u32>>,
    num_quantiles: usize,
    summarize: impl Fn(usize, &[(u32, usize)]) -> T + Sync,
) -> Vec<T> {
    let shape = factor.shape();
    assert_eq!(shape, universe.shape(), "panels differ in shape");
    assert_group_shape(groups, shape);
    (0..shape[0])
        .into_par_iter()
        .map_init(
            || (Vec::new(), Vec::new()),
            |(asset_values, asset_quantiles), date| {
                collect_known_values(asset_values, factor, universe, date);
                asset_quantiles.clear();
                rank_within_groups(
                    asset_values,
                    group_lookup(groups, date),
                    |asset, rank, group_size| {
                        // Multiply first: the division is then exact at each quantile's edge.
                        let position = (rank - 0.5) * num_quantiles as f64 / group_size as f64;
                        asset_quantiles.push((asset, position.ceil() as usize - 1));
                    },
                );
                summarize(date, asset_quantiles)
            },
        )
        .collect()
}

/// Returns the assets of the top quantile in asset order.
fn top_quantile_assets(asset_quantiles: &[(u32, usize)], num_quantiles: usize) -> Vec<u32> {
    let mut assets: Vec<u32> = asset_quantiles
        .iter()
        .filter_map(|&(asset, quantile)| (quantile == num_quantiles - 1).then_some(asset))
        .collect();
    assets.sort_unstable();
    assets
}

/// Averages the turnover between dates one holding period apart that both have a top quantile.
fn mean_turnover(top_quantiles: &[&[u32]], holding_period: usize) -> f64 {
    mean_of_known(
        top_quantiles
            .iter()
            .skip(holding_period)
            .zip(top_quantiles)
            .filter(|(now, before)| !now.is_empty() && !before.is_empty())
            .map(|(now, before)| weight_change(now, before)),
    )
}

/// Returns the sum of absolute weight differences between two equally weighted portfolios.
///
/// Both lists of assets are in asset order and hold at least one asset.
fn weight_change(now: &[u32], before: &[u32]) -> f64 {
    let held_in_both = now
        .iter()
        .filter(|asset| before.binary_search(asset).is_ok())
        .count();
    let (weight_now, weight_before) = (1.0 / now.len() as f64, 1.0 / before.len() as f64);
    (now.len() - held_in_both) as f64 * weight_now
        + (before.len() - held_in_both) as f64 * weight_before
        + held_in_both as f64 * (weight_now - weight_before).abs()
}

/// Returns the mean of the values that are not NaN, or NaN if there are none.
fn mean_of_known(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values
        .filter(|value| !value.is_nan())
        .fold((0.0, 0usize), |(sum, count), value| {
            (sum + value, count + 1)
        });
    sum / count as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    /// Summarizes a single date on which every asset is in the universe.
    fn summary_of_one_date(
        factor: &[f64],
        forward_returns: &[f64],
        groups: Option<&[u32]>,
        num_quantiles: usize,
    ) -> QuantileSummary {
        let shape = [1, factor.len()];
        summarize_quantiles(
            PanelView::row_major(factor, shape),
            PanelView::row_major(forward_returns, shape),
            PanelView::row_major(&vec![true; factor.len()], shape),
            groups.map(|groups| PanelView::row_major(groups, shape)),
            num_quantiles,
            1,
        )
    }

    fn assert_close(found: &[f64], expected: &[f64]) {
        assert_eq!(found.len(), expected.len());
        for (x, y) in found.iter().zip(expected) {
            assert!((x - y).abs() < 1e-15, "{found:?} != {expected:?}");
        }
    }

    #[test]
    fn ten_assets_fall_two_to_each_quintile() {
        let factor: Vec<f64> = (1..=10).map(f64::from).collect();
        let forward_returns: Vec<f64> = factor.iter().map(|value| value / 100.0).collect();
        let summary = summary_of_one_date(&factor, &forward_returns, None, 5);
        assert_close(&summary.mean_returns, &[0.015, 0.035, 0.055, 0.075, 0.095]);
        assert_eq!(summary.average_asset_count, 10.0);
        // One date has nothing to compare with.
        assert!(summary.top_quantile_turnover.is_nan());
    }

    #[test]
    fn the_outer_quantiles_are_equally_large() {
        // Twelve assets do not divide by five.
        let factor: Vec<f64> = (0..12).map(f64::from).collect();
        let sizes = map_dates(
            PanelView::row_major(&factor, [1, 12]),
            PanelView::row_major(&[true; 12], [1, 12]),
            None,
            5,
            |_, assets| {
                let size = |quantile| assets.iter().filter(|asset| asset.1 == quantile).count();
                (size(0), size(4))
            },
        );
        assert_eq!(sizes, [(2, 2)]);
    }

    #[test]
    fn turnover_runs_from_no_change_to_all_new() {
        // The second date reverses the first, and the third repeats the second.
        let rising: Vec<f64> = (1..=10).map(f64::from).collect();
        let falling: Vec<f64> = rising.iter().rev().copied().collect();
        let factor = [rising, falling.clone(), falling].concat();
        let turnover_over = |holding_period| {
            compute_top_quantile_turnover(
                PanelView::row_major(&factor, [3, 10]),
                PanelView::row_major(&[true; 30], [3, 10]),
                None,
                5,
                holding_period,
            )
        };
        assert_eq!(turnover_over(1), 1.0); // The mean of 2 and 0.
        assert_eq!(turnover_over(2), 2.0);
    }

    #[test]
    fn dates_without_a_ranking_do_not_count_as_turnover() {
        // Two dates rank the same assets, with an empty date between them.
        let factor = [1.0, 2.0, NAN, NAN, 1.0, 2.0];
        let turnover_over = |holding_period| {
            compute_top_quantile_turnover(
                PanelView::row_major(&factor, [3, 2]),
                PanelView::row_major(&[true; 6], [3, 2]),
                None,
                2,
                holding_period,
            )
        };
        assert_eq!(turnover_over(2), 0.0);
        assert!(turnover_over(1).is_nan());
    }

    #[test]
    fn assets_outside_the_universe_take_no_part() {
        let summary = summarize_quantiles(
            PanelView::row_major(&[3.0, NAN, 1.0, 2.0], [1, 4]),
            PanelView::row_major(&[0.3, 0.9, 0.9, 0.2], [1, 4]),
            PanelView::row_major(&[true, true, false, true], [1, 4]),
            None,
            5,
            1,
        );
        // Ranks 1 and 2 of 2 are quintiles 2 and 4, equally far from the middle.
        let returns = summary.mean_returns;
        assert_eq!(summary.average_asset_count, 2.0);
        assert_eq!((returns[1], returns[3]), (0.2, 0.3));
        assert!([0, 2, 4].iter().all(|&quantile| returns[quantile].is_nan()));
    }

    #[test]
    fn an_asset_without_a_return_keeps_its_rank() {
        let summary = summary_of_one_date(&[1.0, 2.0, 3.0, 4.0], &[0.1, 0.2, 0.3, NAN], None, 2);
        assert_eq!(summary.average_asset_count, 4.0);
        assert_eq!(summary.mean_returns[1], 0.3);
    }

    #[test]
    fn every_quantile_holds_its_share_of_each_group() {
        // Group 1 scores higher, but the top half takes the best asset of each group.
        let summary = summary_of_one_date(
            &[1.0, 2.0, 8.0, 9.0],
            &[0.1, 0.2, 0.3, 0.4],
            Some(&[0, 0, 1, 1]),
            2,
        );
        assert_close(&summary.mean_returns, &[0.2, 0.3]);
    }

    #[test]
    fn portfolios_of_different_size_change_by_their_weights() {
        assert_eq!(weight_change(&[1, 2], &[1]), 1.0); // |1/2 - 1| + 1/2
    }

    #[test]
    fn means_skip_missing_values() {
        assert_eq!(mean_of_known([1.0, NAN, 2.0].into_iter()), 1.5);
        assert!(mean_of_known([NAN].into_iter()).is_nan());
    }
}
