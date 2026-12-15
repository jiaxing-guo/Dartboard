//! Overlapping forward returns.

use rayon::prelude::*;

use crate::Table;

/// Returns the compound return of each name over the `horizon` sessions after `delay`.
///
/// A signal known at the close of session `t` trades at the close of session `t + delay`, and
/// earns the returns of sessions `t + delay + 1` to `t + delay + horizon`. The result is NaN
/// where one of those returns is missing or infinite, or the table ends first. A return of -1,
/// a total loss, gives a forward return of -1 and is never treated as missing. The result is
/// column-major.
///
/// # Examples
///
/// ```
/// use dartboard::{Table, returns::forward_returns};
///
/// let returns = Table::row_major(&[0.0, 0.0, 0.5, 1.0], [4, 1]);
/// let found = forward_returns(returns, 1, 2);
/// assert!((found[0] - 2.0).abs() < 1e-12); // 1.5 * 2.0 - 1
/// assert!(found[1].is_nan());
/// ```
pub fn forward_returns(returns: Table<f64>, delay: usize, horizon: usize) -> Vec<f64> {
    let [sessions, names] = returns.shape();
    let mut found = vec![f64::NAN; sessions * names];
    if sessions == 0 {
        return found;
    }
    found
        .par_chunks_mut(sessions)
        .enumerate()
        .for_each(|(name, column)| {
            // Prefix totals turn each window into one subtraction. Missing returns and total
            // losses are counted apart, because neither has a finite logarithm to add.
            let mut totals = Vec::with_capacity(sessions + 1);
            totals.push(Total::default());
            for session in 0..sessions {
                let total = totals[session];
                totals.push(total.add(returns.at(session, name)));
            }
            for (cell, window) in column
                .iter_mut()
                .zip(totals[1..].windows(horizon + 1).skip(delay))
            {
                *cell = window[horizon].since(window[0]);
            }
        });
    found
}

/// Running totals of one name's returns up to a session.
#[derive(Clone, Copy, Default)]
struct Total {
    log_growth: f64,
    missing: usize,
    losses: usize,
}

impl Total {
    /// Includes one more return.
    fn add(mut self, value: f64) -> Self {
        if !value.is_finite() {
            self.missing += 1;
        } else if value <= -1.0 {
            self.losses += 1;
        } else {
            self.log_growth += value.ln_1p();
        }
        self
    }

    /// Returns the compound return since an earlier total.
    fn since(self, start: Self) -> f64 {
        if self.missing > start.missing {
            f64::NAN
        } else if self.losses > start.losses {
            -1.0
        } else {
            (self.log_growth - start.log_growth).exp_m1()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    fn of_one_name(returns: &[f64], delay: usize, horizon: usize) -> Vec<f64> {
        forward_returns(
            Table::row_major(returns, [returns.len(), 1]),
            delay,
            horizon,
        )
    }

    fn assert_close(found: &[f64], expected: &[f64]) {
        assert_eq!(found.len(), expected.len());
        for (x, y) in found.iter().zip(expected) {
            assert!(
                (x - y).abs() < 1e-14 || (x.is_nan() && y.is_nan()),
                "{found:?} != {expected:?}"
            );
        }
    }

    #[test]
    fn returns_compound_after_the_delay() {
        let found = of_one_name(&[0.9, 0.9, 0.1, 0.2, 0.0, 0.5], 1, 2);
        assert_close(&found, &[0.32, 0.2, 0.5, NAN, NAN, NAN]);
    }

    #[test]
    fn a_missing_return_hides_only_its_windows() {
        let found = of_one_name(&[0.0, 0.1, NAN, 0.1, 0.1, 0.1], 0, 2);
        assert_close(&found, &[NAN, NAN, 0.21, 0.21, NAN, NAN]);
    }

    #[test]
    fn a_total_loss_is_a_return_of_minus_one() {
        let found = of_one_name(&[0.0, 0.1, -1.0, 0.1, 0.1], 0, 2);
        assert_close(&found, &[-1.0, -1.0, 0.21, NAN, NAN]);
    }

    #[test]
    fn an_infinite_return_counts_as_missing() {
        // A price of zero in the data gives one. It must not spoil later windows.
        let found = of_one_name(&[0.0, f64::INFINITY, 0.1, 0.1, 0.1], 0, 2);
        assert_close(&found, &[NAN, 0.21, 0.21, NAN, NAN]);
    }

    #[test]
    fn a_horizon_beyond_the_table_has_no_returns() {
        assert_close(&of_one_name(&[0.1, 0.1], 1, 5), &[NAN, NAN]);
    }
}
