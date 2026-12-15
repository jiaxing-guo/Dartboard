//! Cross-sectional ranks and the rank information coefficient (IC).
//!
//! Ranks match pandas' `DataFrame.rank(axis=1)` with `method="average"`: tied values share
//! the mean of their positions, positions start at 1, and missing values stay missing.

use rayon::prelude::*;

use crate::{PanelView, panel::assert_group_shape};

/// Dates or assets in one parallel task, enough work to pay for scheduling it.
const TASK_SIZE: usize = 16;

/// Returns a lookup of each asset's group on one date. Without groups, all share group 0.
#[inline]
pub(crate) fn group_lookup(
    groups: Option<PanelView<u32>>,
    date: usize,
) -> impl Fn(u32) -> u32 + Copy {
    move |asset| groups.map_or(0, |groups| groups.get(date, asset as usize))
}

/// Collects the known values of one date's universe, each with its asset.
pub(crate) fn collect_known_values(
    asset_values: &mut Vec<(f64, u32)>,
    values: PanelView<f64>,
    universe: PanelView<bool>,
    date: usize,
) {
    asset_values.clear();
    asset_values.extend((0..values.shape()[1]).filter_map(|asset| {
        let value = values.get(date, asset);
        (universe.get(date, asset) && !value.is_nan()).then_some((value, asset as u32))
    }));
}

/// Ranks assets by value within each group.
///
/// Calls `on_ranked` with each asset, its average rank from 1 and the size of its group.
pub(crate) fn rank_within_groups(
    asset_values: &mut [(f64, u32)],
    group_of: impl Fn(u32) -> u32,
    mut on_ranked: impl FnMut(u32, f64, usize),
) {
    asset_values.sort_unstable_by(|a, b| {
        let by_group = group_of(a.1).cmp(&group_of(b.1));
        by_group.then_with(|| a.0.total_cmp(&b.0))
    });
    for group in asset_values.chunk_by(|a, b| group_of(a.1) == group_of(b.1)) {
        let mut ranked_below = 0;
        // `==` also ties -0.0 with 0.0, which `total_cmp` sorts next to each other.
        for tied in group.chunk_by(|a, b| a.0 == b.0) {
            let average_rank = ranked_below as f64 + (tied.len() + 1) as f64 / 2.0;
            for &(_, asset) in tied {
                on_ranked(asset, average_rank, group.len());
            }
            ranked_below += tied.len();
        }
    }
}

/// Returns the distance of a rank from the middle of its group, as a share of the group.
///
/// The share makes ranks comparable between groups of different size. An asset alone in its
/// group is in the middle.
#[inline]
pub(crate) fn centered_rank(rank: f64, group_size: usize) -> f64 {
    (rank - (group_size + 1) as f64 / 2.0) / group_size as f64
}

/// Returns each asset's average rank on each date.
///
/// Values that are NaN or outside the universe are NaN in the result. With `as_percentile`,
/// each rank is divided by the number of ranked assets on its date. The result is
/// column-major.
///
/// # Panics
///
/// Panics if the panels differ in shape.
///
/// # Examples
///
/// ```
/// use dartboard::{PanelView, information_coefficient::rank_assets};
///
/// let values = PanelView::row_major(&[0.3, 0.1, 0.3], [1, 3]);
/// let universe = PanelView::row_major(&[true; 3], [1, 3]);
/// assert_eq!(rank_assets(values, universe, false), [2.5, 1.0, 2.5]);
/// ```
pub fn rank_assets(
    values: PanelView<f64>,
    universe: PanelView<bool>,
    as_percentile: bool,
) -> Vec<f64> {
    assert_eq!(values.shape(), universe.shape(), "panels differ in shape");
    let [num_dates, num_assets] = values.shape();
    if num_dates * num_assets == 0 {
        return Vec::new();
    }
    let mut ranks_by_date = vec![f64::NAN; num_dates * num_assets];
    ranks_by_date
        .par_chunks_exact_mut(num_assets)
        .with_min_len(TASK_SIZE)
        .enumerate()
        .for_each_init(Vec::new, |asset_values, (date, date_ranks)| {
            collect_known_values(asset_values, values, universe, date);
            let one_group = |_| 0;
            rank_within_groups(asset_values, one_group, |asset, rank, count| {
                let divisor = if as_percentile { count as f64 } else { 1.0 };
                date_ranks[asset as usize] = rank / divisor;
            });
        });
    // Transpose in blocks of assets, so that each task reads the same cache lines once.
    let mut ranks_by_asset = vec![0.0; num_dates * num_assets];
    ranks_by_asset
        .par_chunks_mut(TASK_SIZE * num_dates)
        .enumerate()
        .for_each(|(block, block_ranks)| {
            for (offset, asset_ranks) in block_ranks.chunks_exact_mut(num_dates).enumerate() {
                let asset = block * TASK_SIZE + offset;
                for (date, rank) in asset_ranks.iter_mut().enumerate() {
                    *rank = ranks_by_date[date * num_assets + asset];
                }
            }
        });
    ranks_by_asset
}

/// Returns the rank IC of each date: the Spearman correlation of a factor and the returns
/// that follow it.
///
/// A date uses the assets in the universe with a known factor and forward return. With
/// `groups`, such as sectors, assets are ranked only against their own group, and the
/// correlation pools the groups: it asks whether the factor picks the better assets of each
/// group, not the better groups. An asset alone in its group takes no part.
///
/// A date has no IC (NaN) with fewer than `min_assets` assets that take part, or if all its
/// values are tied.
///
/// # Panics
///
/// Panics if the panels differ in shape.
///
/// # Examples
///
/// ```
/// use dartboard::{PanelView, information_coefficient::compute_rank_ic};
///
/// let factor = PanelView::row_major(&[1.0, 2.0, 3.0, 4.0], [1, 4]);
/// let forward_returns = PanelView::row_major(&[0.02, 0.01, 0.09, 0.08], [1, 4]);
/// let universe = PanelView::row_major(&[true; 4], [1, 4]);
/// let ic = compute_rank_ic(factor, forward_returns, universe, None, 4);
/// assert!((ic[0] - 0.6).abs() < 1e-12);
///
/// // The factor finds the better sector, but the worse asset within each sector.
/// let sectors = PanelView::row_major(&[0, 0, 1, 1], [1, 4]);
/// let ic = compute_rank_ic(factor, forward_returns, universe, Some(sectors), 4);
/// assert!((ic[0] + 1.0).abs() < 1e-12);
/// ```
pub fn compute_rank_ic(
    factor: PanelView<f64>,
    forward_returns: PanelView<f64>,
    universe: PanelView<bool>,
    groups: Option<PanelView<u32>>,
    min_assets: usize,
) -> Vec<f64> {
    let shape = factor.shape();
    assert_eq!(shape, forward_returns.shape(), "panels differ in shape");
    assert_eq!(shape, universe.shape(), "panels differ in shape");
    assert_group_shape(groups, shape);
    let [num_dates, num_assets] = shape;
    (0..num_dates)
        .into_par_iter()
        .with_min_len(TASK_SIZE)
        .map_init(
            || (Vec::new(), Vec::new(), vec![0.0; num_assets]),
            |(scores, outcomes, factor_ranks), date| {
                scores.clear();
                outcomes.clear();
                for asset in 0..num_assets {
                    let score = factor.get(date, asset);
                    let outcome = forward_returns.get(date, asset);
                    if universe.get(date, asset) && !score.is_nan() && !outcome.is_nan() {
                        scores.push((score, asset as u32));
                        outcomes.push((outcome, asset as u32));
                    }
                }
                let group_of = group_lookup(groups, date);
                let mut assets_taking_part = 0;
                let (mut covariance, mut factor_variance, mut return_variance) = (0.0, 0.0, 0.0);
                rank_within_groups(scores, group_of, |asset, rank, group_size| {
                    let factor_rank = centered_rank(rank, group_size);
                    factor_ranks[asset as usize] = factor_rank;
                    factor_variance += factor_rank * factor_rank;
                    assets_taking_part += usize::from(group_size > 1);
                });
                if assets_taking_part < min_assets {
                    return f64::NAN;
                }
                rank_within_groups(outcomes, group_of, |asset, rank, group_size| {
                    let return_rank = centered_rank(rank, group_size);
                    covariance += factor_ranks[asset as usize] * return_rank;
                    return_variance += return_rank * return_rank;
                });
                covariance / (factor_variance * return_variance).sqrt()
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    /// Reorders row-major values to column-major.
    fn by_asset<T: Copy>(values: &[T], [num_dates, num_assets]: [usize; 2]) -> Vec<T> {
        (0..num_assets)
            .flat_map(|asset| (0..num_dates).map(move |date| values[date * num_assets + asset]))
            .collect()
    }

    /// Asserts equality, where every NaN equals every other.
    fn assert_same(found: &[f64], expected: &[f64]) {
        assert_eq!(found.len(), expected.len());
        for (x, y) in found.iter().zip(expected) {
            assert!(x == y || (x.is_nan() && y.is_nan()), "{x} != {y}");
        }
    }

    /// Returns the IC of a single date on which every asset is in the universe.
    fn ic_of_one_date(
        factor: &[f64],
        forward_returns: &[f64],
        groups: Option<&[u32]>,
        min_assets: usize,
    ) -> f64 {
        let shape = [1, factor.len()];
        compute_rank_ic(
            PanelView::row_major(factor, shape),
            PanelView::row_major(forward_returns, shape),
            PanelView::row_major(&vec![true; factor.len()], shape),
            groups.map(|groups| PanelView::row_major(groups, shape)),
            min_assets,
        )[0]
    }

    #[test]
    fn ties_share_a_rank_and_missing_stays_missing() {
        let values = [3.0, 1.0, NAN, 3.0, 2.0, 3.0, -0.0, 0.0];
        let universe = [true, true, true, true, true, true, true, false];
        let values = PanelView::row_major(&values, [1, 8]);
        let universe = PanelView::row_major(&universe, [1, 8]);
        let expected = [5.0, 2.0, NAN, 5.0, 3.0, 5.0, 1.0, NAN];
        assert_same(&rank_assets(values, universe, false), &expected);
        assert_same(
            &rank_assets(values, universe, true),
            &expected.map(|r| r / 6.0),
        );
    }

    #[test]
    fn negative_and_positive_zero_tie() {
        let values = PanelView::row_major(&[0.0, -0.0, 1.0], [1, 3]);
        let universe = PanelView::row_major(&[true; 3], [1, 3]);
        assert_same(&rank_assets(values, universe, false), &[1.5, 1.5, 3.0]);
    }

    #[test]
    fn both_layouts_rank_each_date_on_its_own() {
        // More than two tasks of dates and more than one block of assets.
        let shape = [40, 20];
        let values: Vec<f64> = (0..800).map(|k| ((k * 7919) % 13) as f64).collect();
        let universe: Vec<bool> = (0..800).map(|k| k % 9 != 0).collect();
        // The definition: assets below, plus the mean position among the ties.
        let expected: Vec<f64> = (0..800)
            .map(|k| {
                let first = k / 20 * 20;
                let ranked = (first..first + 20).filter(|&i| universe[i]);
                let below = ranked.clone().filter(|&i| values[i] < values[k]).count();
                let tied = ranked.filter(|&i| values[i] == values[k]).count();
                if universe[k] {
                    below as f64 + (tied as f64 + 1.0) / 2.0
                } else {
                    NAN
                }
            })
            .collect();
        let expected = by_asset(&expected, shape);
        let from_rows = rank_assets(
            PanelView::row_major(&values, shape),
            PanelView::row_major(&universe, shape),
            false,
        );
        assert_same(&from_rows, &expected);
        let from_columns = rank_assets(
            PanelView::column_major(&by_asset(&values, shape), shape),
            PanelView::column_major(&by_asset(&universe, shape), shape),
            false,
        );
        assert_same(&from_columns, &expected);
    }

    #[test]
    fn ic_is_one_with_itself_and_minus_one_with_its_reverse() {
        let rising: Vec<f64> = (0..30).map(f64::from).collect();
        let falling: Vec<f64> = rising.iter().map(|value| -value).collect();
        assert!((ic_of_one_date(&rising, &rising, None, 20) - 1.0).abs() < 1e-15);
        assert!((ic_of_one_date(&rising, &falling, None, 20) + 1.0).abs() < 1e-15);
    }

    #[test]
    fn ic_needs_enough_assets_in_the_universe() {
        let forward_returns: Vec<f64> = (0..25).map(f64::from).collect();
        let mut factor = forward_returns.clone();
        factor[0] = NAN;
        let mut universe = [true; 25];
        universe[1..5].fill(false);
        // 20 assets are left.
        let ic = |min_assets| {
            compute_rank_ic(
                PanelView::row_major(&factor, [1, 25]),
                PanelView::row_major(&forward_returns, [1, 25]),
                PanelView::row_major(&universe, [1, 25]),
                None,
                min_assets,
            )[0]
        };
        assert!((ic(20) - 1.0).abs() < 1e-15);
        assert!(ic(21).is_nan());
    }

    #[test]
    fn a_constant_factor_has_no_ic() {
        let forward_returns: Vec<f64> = (0..20).map(f64::from).collect();
        assert!(ic_of_one_date(&[1.0; 20], &forward_returns, None, 20).is_nan());
    }

    #[test]
    fn groups_of_different_size_count_by_their_assets() {
        // Group 0 holds three assets in order, group 1 two assets in reverse order.
        let ic = ic_of_one_date(
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            &[0.1, 0.2, 0.3, 0.5, 0.4],
            Some(&[0, 0, 0, 1, 1]),
            5,
        );
        // Centered ranks: -1/3, 0, 1/3 and -1/4, 1/4. Their squares sum to 2/9 and 1/8.
        let expected = (2.0 / 9.0 - 1.0 / 8.0) / (2.0 / 9.0 + 1.0 / 8.0);
        assert!((ic - expected).abs() < 1e-15, "{ic} != {expected}");
    }

    #[test]
    fn an_asset_alone_in_its_group_takes_no_part() {
        let ic = |min_assets| {
            let factor = [1.0, 2.0, 3.0, 9.0];
            let forward_returns = [0.1, 0.2, 0.3, -9.0];
            ic_of_one_date(&factor, &forward_returns, Some(&[0, 0, 0, 1]), min_assets)
        };
        assert!((ic(3) - 1.0).abs() < 1e-15);
        assert!(ic(4).is_nan());
    }

    #[test]
    fn groups_may_change_between_dates() {
        let factor = [1.0, 2.0, 3.0, 4.0].repeat(2);
        let forward_returns = [0.02, 0.01, 0.09, 0.08].repeat(2);
        let ic = compute_rank_ic(
            PanelView::row_major(&factor, [2, 4]),
            PanelView::row_major(&forward_returns, [2, 4]),
            PanelView::row_major(&[true; 8], [2, 4]),
            Some(PanelView::row_major(&[0, 0, 1, 1, 7, 7, 7, 7], [2, 4])),
            4,
        );
        assert!((ic[0] + 1.0).abs() < 1e-15 && (ic[1] - 0.6).abs() < 1e-15);
    }
}
