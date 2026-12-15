//! Quantile returns of a signal and the turnover of its top quantile.

use rayon::prelude::*;

use crate::{Table, ranks::average_ranks, stats::mean};

/// What the quantiles of a signal earned and how fast the top one changed.
#[derive(Clone, Debug, PartialEq)]
pub struct Quantiles {
    /// Mean forward return of each quantile, lowest signal first. Each session counts once.
    pub returns: Vec<f64>,
    /// Mean number of ranked names in a session.
    pub names: f64,
    /// Mean change of the top quantile's equal weights over the horizon, as [`turnover`].
    pub turnover: f64,
}

/// Sorts each session's names into `quantiles` groups by signal and averages their returns.
///
/// A name with rank `r` of `n` is in quantile `ceil(quantiles * r / n)`, so tied names share
/// a quantile. Names are ranked where `usable` holds and the signal is known. Those without a
/// forward return keep their place in the ranking but not in the average return.
///
/// # Panics
///
/// Panics if the tables differ in shape.
pub fn quantiles(
    signal: Table<f64>,
    forward: Table<f64>,
    usable: Table<bool>,
    quantiles: usize,
    horizon: usize,
) -> Quantiles {
    assert_eq!(signal.shape(), forward.shape(), "tables differ in shape");
    let (means, (ranked, tops)): (Vec<_>, (Vec<_>, Vec<_>)) =
        each_session(signal, usable, quantiles, |session, buckets| {
            let mut sums = vec![(0.0, 0usize); quantiles];
            for &(name, bucket) in buckets {
                let earned = forward.at(session, name as usize);
                if !earned.is_nan() {
                    sums[bucket].0 += earned;
                    sums[bucket].1 += 1;
                }
            }
            let means: Vec<f64> = sums.iter().map(|&(sum, n)| sum / n as f64).collect();
            (means, (buckets.len() as f64, top(buckets, quantiles)))
        })
        .into_iter()
        .unzip();
    Quantiles {
        returns: (0..quantiles)
            .map(|q| mean(means.iter().map(|session| session[q])))
            .collect(),
        names: mean(ranked.into_iter()),
        turnover: mean_change(&tops, horizon),
    }
}

/// Returns the mean change of the top quantile's equal weights over `horizon` sessions.
///
/// The change is the sum of absolute weight differences: 0 if the top quantile holds the same
/// names as `horizon` sessions earlier, and 2 if it holds only new ones. Returns NaN if the
/// table has no pair of sessions that far apart.
///
/// # Panics
///
/// Panics if the tables differ in shape.
pub fn turnover(signal: Table<f64>, usable: Table<bool>, quantiles: usize, horizon: usize) -> f64 {
    let tops = each_session(signal, usable, quantiles, |_, buckets| {
        top(buckets, quantiles)
    });
    mean_change(&tops, horizon)
}

/// Maps `found` over the sessions, each with its ranked names and their quantile from 0.
fn each_session<T: Send>(
    signal: Table<f64>,
    usable: Table<bool>,
    quantiles: usize,
    found: impl Fn(usize, &[(u32, usize)]) -> T + Sync,
) -> Vec<T> {
    assert_eq!(signal.shape(), usable.shape(), "tables differ in shape");
    let [sessions, names] = signal.shape();
    (0..sessions)
        .into_par_iter()
        .map_init(
            || (Vec::new(), Vec::new()),
            |(cells, buckets), session| {
                cells.clear();
                cells.extend((0..names).filter_map(|name| {
                    let value = signal.at(session, name);
                    (usable.at(session, name) && !value.is_nan()).then_some((value, name as u32))
                }));
                let count = cells.len() as f64;
                buckets.clear();
                average_ranks(cells, |name, rank| {
                    // Multiply first: the division is then exact at each quantile's edge.
                    let bucket = (rank * quantiles as f64 / count).ceil() as usize - 1;
                    buckets.push((name, bucket));
                });
                found(session, buckets)
            },
        )
        .collect()
}

/// Returns the names of the top quantile in name order.
fn top(buckets: &[(u32, usize)], quantiles: usize) -> Vec<u32> {
    let mut names: Vec<u32> = buckets
        .iter()
        .filter_map(|&(name, bucket)| (bucket == quantiles - 1).then_some(name))
        .collect();
    names.sort_unstable();
    names
}

/// Averages the weight change between sessions `horizon` apart.
fn mean_change(tops: &[Vec<u32>], horizon: usize) -> f64 {
    mean(
        tops.iter()
            .skip(horizon)
            .zip(tops)
            .map(|(now, before)| change(now, before)),
    )
}

/// Returns the sum of absolute differences between two equally weighted sets of names.
///
/// Both sets are in name order. An empty set holds no weight.
fn change(now: &[u32], before: &[u32]) -> f64 {
    let weight = |set: &[u32]| {
        if set.is_empty() {
            0.0
        } else {
            1.0 / set.len() as f64
        }
    };
    let shared = now
        .iter()
        .filter(|name| before.binary_search(name).is_ok())
        .count();
    let (a, b) = (weight(now), weight(before));
    (now.len() - shared) as f64 * a
        + (before.len() - shared) as f64 * b
        + shared as f64 * (a - b).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    #[test]
    fn ten_names_fall_two_to_each_quintile() {
        let signal: Vec<f64> = (1..=10).map(f64::from).collect();
        let forward: Vec<f64> = signal.iter().map(|value| value / 100.0).collect();
        let shape = [1, 10];
        let found = quantiles(
            Table::row_major(&signal, shape),
            Table::row_major(&forward, shape),
            Table::row_major(&[true; 10], shape),
            5,
            1,
        );
        for (mean, expected) in found
            .returns
            .iter()
            .zip([0.015, 0.035, 0.055, 0.075, 0.095])
        {
            assert!((mean - expected).abs() < 1e-15, "{mean} != {expected}");
        }
        assert_eq!(found.names, 10.0);
        assert!(found.turnover.is_nan()); // One session has nothing to compare with.
    }

    #[test]
    fn turnover_runs_from_no_change_to_all_new() {
        // The second session reverses the first, and the third repeats the second.
        let up: Vec<f64> = (1..=10).map(f64::from).collect();
        let down: Vec<f64> = up.iter().rev().copied().collect();
        let signal = [up, down.clone(), down].concat();
        let over = |horizon| {
            turnover(
                Table::row_major(&signal, [3, 10]),
                Table::row_major(&[true; 30], [3, 10]),
                5,
                horizon,
            )
        };
        assert_eq!(over(1), 1.0); // The mean of 2 and 0.
        assert_eq!(over(2), 2.0);
    }

    #[test]
    fn unusable_names_take_no_part() {
        let found = quantiles(
            Table::row_major(&[3.0, NAN, 1.0, 2.0], [1, 4]),
            Table::row_major(&[0.3, 0.9, 0.9, 0.2], [1, 4]),
            Table::row_major(&[true, true, false, true], [1, 4]),
            5,
            1,
        );
        // Ranks 1 and 2 of 2 are quintiles 3 and 5.
        assert_eq!(found.names, 2.0);
        assert_eq!((found.returns[2], found.returns[4]), (0.2, 0.3));
        assert!([0, 1, 3].iter().all(|&q| found.returns[q].is_nan()));
    }

    #[test]
    fn a_name_without_a_return_keeps_its_rank() {
        let found = quantiles(
            Table::row_major(&[1.0, 2.0, 3.0, 4.0], [1, 4]),
            Table::row_major(&[0.1, 0.2, 0.3, NAN], [1, 4]),
            Table::row_major(&[true; 4], [1, 4]),
            2,
            1,
        );
        assert_eq!(found.names, 4.0);
        assert_eq!(found.returns[1], 0.3);
    }

    #[test]
    fn sets_of_different_size_change_by_their_weights() {
        assert_eq!(change(&[1, 2], &[1]), 1.0); // |1/2 - 1| + 1/2
        assert_eq!(change(&[], &[3]), 1.0);
        assert_eq!(change(&[], &[]), 0.0);
    }
}
