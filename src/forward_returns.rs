//! Overlapping forward returns.

use rayon::prelude::*;

use crate::PanelView;

/// Returns each asset's compound return over the holding period after a trade.
///
/// A factor known at the close of date `t` trades at the close of date `t + trading_delay`,
/// and earns the returns of dates `t + trading_delay + 1` to `t + trading_delay +
/// holding_period`. The result is NaN where one of those returns is missing or infinite, or
/// the panel ends first. A return of -1, a total loss, gives a forward return of -1 and is
/// never treated as missing. The result is column-major.
///
/// # Examples
///
/// ```
/// use dartboard::{PanelView, forward_returns::compute_forward_returns};
///
/// let returns = PanelView::row_major(&[0.0, 0.0, 0.5, 1.0], [4, 1]);
/// let forward_returns = compute_forward_returns(returns, 1, 2);
/// assert!((forward_returns[0] - 2.0).abs() < 1e-12); // 1.5 * 2.0 - 1
/// assert!(forward_returns[1].is_nan());
/// ```
pub fn compute_forward_returns(
    returns: PanelView<f64>,
    trading_delay: usize,
    holding_period: usize,
) -> Vec<f64> {
    let [num_dates, num_assets] = returns.shape();
    let mut forward_returns = vec![f64::NAN; num_dates * num_assets];
    if num_dates == 0 {
        return forward_returns;
    }
    forward_returns
        .par_chunks_mut(num_dates)
        .enumerate()
        .for_each(|(asset, asset_forward_returns)| {
            // Running totals turn each holding period into one subtraction. Missing returns
            // and total losses are counted apart, because neither has a finite logarithm.
            let mut running_totals = Vec::with_capacity(num_dates + 1);
            running_totals.push(RunningTotal::default());
            for date in 0..num_dates {
                let total = running_totals[date];
                running_totals.push(total.include(returns.get(date, asset)));
            }
            let holding_windows = running_totals[1..]
                .windows(holding_period + 1)
                .skip(trading_delay);
            for (forward_return, window) in asset_forward_returns.iter_mut().zip(holding_windows) {
                *forward_return = window[holding_period].return_since(window[0]);
            }
        });
    forward_returns
}

/// Running totals of one asset's returns up to a date.
#[derive(Clone, Copy, Default)]
struct RunningTotal {
    log_growth: f64,
    missing_returns: usize,
    total_losses: usize,
}

impl RunningTotal {
    /// Includes one more daily return.
    fn include(mut self, daily_return: f64) -> Self {
        if !daily_return.is_finite() {
            self.missing_returns += 1;
        } else if daily_return <= -1.0 {
            self.total_losses += 1;
        } else {
            self.log_growth += daily_return.ln_1p();
        }
        self
    }

    /// Returns the compound return since an earlier date.
    fn return_since(self, earlier: Self) -> f64 {
        if self.missing_returns > earlier.missing_returns {
            f64::NAN
        } else if self.total_losses > earlier.total_losses {
            -1.0
        } else {
            (self.log_growth - earlier.log_growth).exp_m1()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    fn of_one_asset(returns: &[f64], trading_delay: usize, holding_period: usize) -> Vec<f64> {
        let returns = PanelView::row_major(returns, [returns.len(), 1]);
        compute_forward_returns(returns, trading_delay, holding_period)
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
        let found = of_one_asset(&[0.9, 0.9, 0.1, 0.2, 0.0, 0.5], 1, 2);
        assert_close(&found, &[0.32, 0.2, 0.5, NAN, NAN, NAN]);
    }

    #[test]
    fn a_missing_return_hides_only_its_holding_periods() {
        let found = of_one_asset(&[0.0, 0.1, NAN, 0.1, 0.1, 0.1], 0, 2);
        assert_close(&found, &[NAN, NAN, 0.21, 0.21, NAN, NAN]);
    }

    #[test]
    fn a_total_loss_is_a_return_of_minus_one() {
        let found = of_one_asset(&[0.0, 0.1, -1.0, 0.1, 0.1], 0, 2);
        assert_close(&found, &[-1.0, -1.0, 0.21, NAN, NAN]);
    }

    #[test]
    fn an_infinite_return_counts_as_missing() {
        // A price of zero in the data gives one. It must not spoil later holding periods.
        let found = of_one_asset(&[0.0, f64::INFINITY, 0.1, 0.1, 0.1], 0, 2);
        assert_close(&found, &[NAN, 0.21, 0.21, NAN, NAN]);
    }

    #[test]
    fn a_holding_period_beyond_the_panel_has_no_returns() {
        assert_close(&of_one_asset(&[0.1, 0.1], 1, 5), &[NAN, NAN]);
    }
}
