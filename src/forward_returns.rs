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
/// # Panics
///
/// Panics if `holding_period` is 0.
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
    assert!(holding_period > 0, "holding_period must be at least 1");
    let [num_dates, num_assets] = returns.shape();
    let mut forward_returns = vec![f64::NAN; num_dates * num_assets];
    if num_dates == 0 {
        return forward_returns;
    }
    forward_returns
        .par_chunks_mut(num_dates)
        .enumerate()
        .for_each(|(asset, asset_forward_returns)| {
            // Each return enters and leaves the window, but its logarithm is taken once.
            let daily_returns: Vec<_> = (0..num_dates)
                .map(|date| classify(returns.get(date, asset)))
                .collect();
            let mut window = HoldingWindow::default();
            for date in 0..num_dates {
                if holding_period == 1 {
                    // Windows that share no date start afresh, without rounding residue.
                    window = HoldingWindow::default();
                } else if date >= holding_period {
                    window.remove(daily_returns[date - holding_period]);
                }
                window.add(daily_returns[date]);
                // The window ends on this date, one holding period after the trade.
                let Some(factor_date) = date.checked_sub(trading_delay + holding_period) else {
                    continue;
                };
                asset_forward_returns[factor_date] = window.compound_return(holding_period);
            }
        });
    forward_returns
}

/// The returns of one asset over a holding period that moves forward date by date.
///
/// Log returns are added and removed with Kahan compensation, one for additions and one for
/// removals, and a window of equal log returns sums to their exact multiple. These are the
/// steps of pandas' `rolling(holding_period).sum()`, so both give the same sums.
#[derive(Default)]
struct HoldingWindow {
    log_growth: f64,
    added_residue: f64,
    removed_residue: f64,
    /// Returns in the window that are neither missing nor a total loss.
    known_returns: usize,
    total_losses: usize,
    /// The newest log return and how many in a row were equal to it.
    newest: f64,
    equal_run: usize,
}

impl HoldingWindow {
    /// Includes the return of the newest date.
    fn add(&mut self, daily_return: DailyReturn) {
        match daily_return {
            DailyReturn::Missing => {}
            DailyReturn::TotalLoss => self.total_losses += 1,
            DailyReturn::LogGrowth(value) => {
                self.known_returns += 1;
                let corrected = value - self.added_residue;
                let total = self.log_growth + corrected;
                self.added_residue = total - self.log_growth - corrected;
                self.log_growth = total;
                let repeats = self.equal_run > 0 && value == self.newest;
                self.equal_run = if repeats { self.equal_run + 1 } else { 1 };
                self.newest = value;
            }
        }
    }

    /// Drops the return of the oldest date.
    fn remove(&mut self, daily_return: DailyReturn) {
        match daily_return {
            DailyReturn::Missing => {}
            DailyReturn::TotalLoss => self.total_losses -= 1,
            DailyReturn::LogGrowth(value) => {
                self.known_returns -= 1;
                let corrected = -value - self.removed_residue;
                let total = self.log_growth + corrected;
                self.removed_residue = total - self.log_growth - corrected;
                self.log_growth = total;
            }
        }
    }

    /// Returns the compound return of the window, NaN if one of its returns is missing.
    fn compound_return(&self, holding_period: usize) -> f64 {
        if self.known_returns + self.total_losses < holding_period {
            f64::NAN
        } else if self.total_losses > 0 {
            -1.0
        } else if self.equal_run >= self.known_returns {
            (self.newest * self.known_returns as f64).exp_m1()
        } else {
            self.log_growth.exp_m1()
        }
    }
}

/// What a daily return adds to a holding period.
#[derive(Clone, Copy)]
enum DailyReturn {
    Missing,
    TotalLoss,
    LogGrowth(f64),
}

/// Separates missing returns and total losses, which have no finite logarithm.
fn classify(daily_return: f64) -> DailyReturn {
    if !daily_return.is_finite() {
        DailyReturn::Missing
    } else if daily_return <= -1.0 {
        DailyReturn::TotalLoss
    } else {
        DailyReturn::LogGrowth(daily_return.ln_1p())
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

    #[test]
    fn equal_returns_leave_no_rounding_residue() {
        // Adding and removing 30% and 10% leaves a residue that the idle dates must not show.
        let found = of_one_asset(&[0.3, 0.1, 0.0, 0.0, 0.0, 0.0], 0, 2);
        assert_eq!(found[1..4], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_holding_period_of_one_date_is_that_dates_return() {
        let found = of_one_asset(&[0.5, NAN, 0.25, -0.1], 0, 1);
        assert!(found[0].is_nan() && found[3].is_nan());
        assert!((found[1] - 0.25).abs() < 1e-15 && (found[2] + 0.1).abs() < 1e-15);
    }
}
