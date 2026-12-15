//! Cross-sectional ranks and the rank information coefficient.
//!
//! Ranks match pandas' `DataFrame.rank(axis=1)` with `method="average"`: tied values share
//! the mean of their positions, positions start at 1, and missing values stay missing.

use rayon::prelude::*;

use crate::Table;

/// Sessions or names in one parallel task, enough work to pay for scheduling it.
const BLOCK: usize = 16;

/// Sorts `cells` (value and name) and passes each name's average rank to `out`.
pub(crate) fn average_ranks(cells: &mut [(f64, u32)], mut out: impl FnMut(u32, f64)) {
    cells.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut start = 0;
    while start < cells.len() {
        // `==` also ties -0.0 with 0.0, which `total_cmp` sorts next to each other.
        let ties = cells[start..]
            .iter()
            .take_while(|cell| cell.0 == cells[start].0)
            .count();
        // The mean of positions start + 1 to start + ties.
        let rank = start as f64 + (ties + 1) as f64 / 2.0;
        for &(_, name) in &cells[start..start + ties] {
            out(name, rank);
        }
        start += ties;
    }
}

/// Returns the Pearson correlation of two equally long slices.
fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let count = a.len() as f64;
    let mean_a = a.iter().sum::<f64>() / count;
    let mean_b = b.iter().sum::<f64>() / count;
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x - mean_a, y - mean_b);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}

/// Returns each session's average ranks over the names where `usable` holds.
///
/// Cells that are NaN or not usable are NaN in the result. With `pct`, each rank is divided
/// by the number of ranked names in its session. The result is column-major.
///
/// # Panics
///
/// Panics if the tables differ in shape.
///
/// # Examples
///
/// ```
/// use dartboard::{Table, ranks::ranks};
///
/// let values = Table::row_major(&[0.3, 0.1, 0.3], [1, 3]);
/// let usable = Table::row_major(&[true; 3], [1, 3]);
/// assert_eq!(ranks(values, usable, false), [2.5, 1.0, 2.5]);
/// ```
pub fn ranks(values: Table<f64>, usable: Table<bool>, pct: bool) -> Vec<f64> {
    assert_eq!(values.shape(), usable.shape(), "tables differ in shape");
    let [sessions, names] = values.shape();
    if sessions * names == 0 {
        return Vec::new();
    }
    let mut rows = vec![f64::NAN; sessions * names];
    rows.par_chunks_mut(BLOCK * names)
        .enumerate()
        .for_each_init(Vec::new, |cells, (block, out)| {
            for (k, out) in out.chunks_exact_mut(names).enumerate() {
                let session = block * BLOCK + k;
                cells.clear();
                cells.extend((0..names).filter_map(|name| {
                    let value = values.at(session, name);
                    (usable.at(session, name) && !value.is_nan()).then_some((value, name as u32))
                }));
                let scale = if pct { cells.len() as f64 } else { 1.0 };
                average_ranks(cells, |name, rank| out[name as usize] = rank / scale);
            }
        });
    // Transpose in blocks of names, so that each task reads the same cache lines once.
    let mut columns = vec![0.0; sessions * names];
    columns
        .par_chunks_mut(BLOCK * sessions)
        .enumerate()
        .for_each(|(block, out)| {
            for (k, column) in out.chunks_exact_mut(sessions).enumerate() {
                let name = block * BLOCK + k;
                for (session, cell) in column.iter_mut().enumerate() {
                    *cell = rows[session * names + name];
                }
            }
        });
    columns
}

/// Returns each session's rank IC: the Spearman correlation of `signal` and `forward`.
///
/// A session uses the names where `usable` holds and both values are known. It has no IC
/// (NaN) with fewer than `min_names` such names, or if all its values are tied.
///
/// # Panics
///
/// Panics if the tables differ in shape.
///
/// # Examples
///
/// ```
/// use dartboard::{Table, ranks::rank_ic};
///
/// let signal = Table::row_major(&[1.0, 2.0, 3.0], [1, 3]);
/// let forward = Table::row_major(&[0.03, 0.02, 0.01], [1, 3]);
/// let usable = Table::row_major(&[true; 3], [1, 3]);
/// assert_eq!(rank_ic(signal, forward, usable, 3), [-1.0]);
/// ```
pub fn rank_ic(
    signal: Table<f64>,
    forward: Table<f64>,
    usable: Table<bool>,
    min_names: usize,
) -> Vec<f64> {
    assert_eq!(signal.shape(), forward.shape(), "tables differ in shape");
    assert_eq!(signal.shape(), usable.shape(), "tables differ in shape");
    let [sessions, names] = signal.shape();
    (0..sessions)
        .into_par_iter()
        .with_min_len(BLOCK)
        .map_init(
            || (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            |(a, b, ranks_a, ranks_b), session| {
                a.clear();
                b.clear();
                for name in 0..names {
                    let (x, y) = (signal.at(session, name), forward.at(session, name));
                    if usable.at(session, name) && !x.is_nan() && !y.is_nan() {
                        a.push((x, a.len() as u32));
                        b.push((y, b.len() as u32));
                    }
                }
                let count = a.len();
                if count < min_names {
                    return f64::NAN;
                }
                ranks_a.resize(count, 0.0);
                ranks_b.resize(count, 0.0);
                average_ranks(a, |k, rank| ranks_a[k as usize] = rank);
                average_ranks(b, |k, rank| ranks_b[k as usize] = rank);
                correlation(ranks_a, ranks_b)
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    /// Reorders row-major cells to column-major.
    fn by_name<T: Copy>(data: &[T], [sessions, names]: [usize; 2]) -> Vec<T> {
        (0..names)
            .flat_map(|name| (0..sessions).map(move |session| data[session * names + name]))
            .collect()
    }

    /// Asserts bitwise equality, except that every NaN equals every other.
    fn assert_same(found: &[f64], expected: &[f64]) {
        assert_eq!(found.len(), expected.len());
        for (x, y) in found.iter().zip(expected) {
            assert!(x == y || (x.is_nan() && y.is_nan()), "{x} != {y}");
        }
    }

    #[test]
    fn ties_share_a_rank_and_missing_stays_missing() {
        let values = [3.0, 1.0, NAN, 3.0, 2.0, 3.0, -0.0, 0.0];
        let usable = [true, true, true, true, true, true, true, false];
        let (values, usable) = (
            Table::row_major(&values, [1, 8]),
            Table::row_major(&usable, [1, 8]),
        );
        let expected = [5.0, 2.0, NAN, 5.0, 3.0, 5.0, 1.0, NAN];
        assert_same(&ranks(values, usable, false), &expected);
        assert_same(&ranks(values, usable, true), &expected.map(|r| r / 6.0));
    }

    #[test]
    fn negative_and_positive_zero_tie() {
        let values = Table::row_major(&[0.0, -0.0, 1.0], [1, 3]);
        let usable = Table::row_major(&[true; 3], [1, 3]);
        assert_same(&ranks(values, usable, false), &[1.5, 1.5, 3.0]);
    }

    #[test]
    fn both_layouts_rank_each_session_on_its_own() {
        // More than two blocks of sessions and more than one block of names.
        let shape = [40, 20];
        let values: Vec<f64> = (0..800).map(|k| ((k * 7919) % 13) as f64).collect();
        let usable: Vec<bool> = (0..800).map(|k| k % 9 != 0).collect();
        // The definition: names below, plus the mean position among the ties.
        let expected: Vec<f64> = (0..800)
            .map(|k| {
                let row = k / 20 * 20;
                let kept = (row..row + 20).filter(|&i| usable[i]);
                let below = kept.clone().filter(|&i| values[i] < values[k]).count();
                let tied = kept.filter(|&i| values[i] == values[k]).count();
                if usable[k] {
                    below as f64 + (tied as f64 + 1.0) / 2.0
                } else {
                    NAN
                }
            })
            .collect();
        let expected = by_name(&expected, shape);
        let rows = ranks(
            Table::row_major(&values, shape),
            Table::row_major(&usable, shape),
            false,
        );
        assert_same(&rows, &expected);
        let (values, usable) = (by_name(&values, shape), by_name(&usable, shape));
        let columns = ranks(
            Table::column_major(&values, shape),
            Table::column_major(&usable, shape),
            false,
        );
        assert_same(&columns, &expected);
    }

    #[test]
    fn ic_is_one_with_itself_and_minus_one_with_its_reverse() {
        let up: Vec<f64> = (0..30).map(f64::from).collect();
        let down: Vec<f64> = up.iter().map(|value| -value).collect();
        let usable = Table::row_major(&[true; 30], [1, 30]);
        let up = Table::row_major(&up, [1, 30]);
        let down = Table::row_major(&down, [1, 30]);
        assert_eq!(rank_ic(up, up, usable, 20), [1.0]);
        assert_eq!(rank_ic(up, down, usable, 20), [-1.0]);
    }

    #[test]
    fn ic_needs_enough_usable_names() {
        let forward: Vec<f64> = (0..25).map(f64::from).collect();
        let mut signal = forward.clone();
        signal[0] = NAN;
        let mut usable = [true; 25];
        usable[1..5].fill(false);
        // 20 names are left.
        let ic = |min_names| {
            rank_ic(
                Table::row_major(&signal, [1, 25]),
                Table::row_major(&forward, [1, 25]),
                Table::row_major(&usable, [1, 25]),
                min_names,
            )[0]
        };
        assert_eq!(ic(20), 1.0);
        assert!(ic(21).is_nan());
    }

    #[test]
    fn a_constant_signal_has_no_ic() {
        let forward: Vec<f64> = (0..20).map(f64::from).collect();
        let found = rank_ic(
            Table::row_major(&[1.0; 20], [1, 20]),
            Table::row_major(&forward, [1, 20]),
            Table::row_major(&[true; 20], [1, 20]),
            20,
        );
        assert!(found[0].is_nan());
    }
}
