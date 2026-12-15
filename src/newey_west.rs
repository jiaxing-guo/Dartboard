//! The t-statistic of a mean with a Newey–West variance.

/// Returns the t-statistic of the mean of `values` with a Newey–West variance.
///
/// The variance adds the autocovariances up to `lags` with Bartlett weights, which fall
/// linearly to zero. Overlapping returns make daily ICs autocorrelated, and a plain t-test
/// that ignores this reports far too much significance.
///
/// Every sum adds its terms from the first date to the last, and the autocovariances are added
/// from the shortest lag to the longest, so the result is reproducible to the last bit.
///
/// Returns NaN for fewer than two values. A constant nonzero series has no variance and
/// returns an infinity.
///
/// # Examples
///
/// ```
/// use dartboard::newey_west::newey_west_t_statistic;
///
/// // Without lags, this is the mean over its standard error with divisor n.
/// assert_eq!(newey_west_t_statistic(&[1.0, 3.0], 0), 2.0 / 0.5_f64.sqrt());
/// ```
pub fn newey_west_t_statistic(values: &[f64], lags: usize) -> f64 {
    let count = values.len();
    if count < 2 {
        return f64::NAN;
    }
    let n = count as f64;
    let mean = values.iter().sum::<f64>() / n;
    let deviations: Vec<f64> = values.iter().map(|value| value - mean).collect();
    let autocovariance = |lag: usize| {
        let products = deviations[lag..].iter().zip(&deviations);
        products
            .map(|(later, earlier)| later * earlier)
            .sum::<f64>()
            / n
    };
    let long_run_variance = (1..=lags.min(count - 1)).fold(autocovariance(0), |variance, lag| {
        let bartlett_weight = 1.0 - lag as f64 / (lags + 1) as f64;
        variance + 2.0 * bartlett_weight * autocovariance(lag)
    });
    mean / (long_run_variance / n).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_lag_adds_half_weighted_autocovariance() {
        // Deviations: -1, -1, 1, 1. Autocovariances: 1 at lag 0 and 1/4 at lag 1.
        let expected = 2.0 / ((1.0 + 2.0 * 0.5 * 0.25) / 4.0_f64).sqrt();
        let found = newey_west_t_statistic(&[1.0, 1.0, 3.0, 3.0], 1);
        assert!((found - expected).abs() < 1e-15);
    }

    #[test]
    fn lags_beyond_the_series_are_ignored() {
        assert!(newey_west_t_statistic(&[1.0, 2.0, 4.0], 50).is_finite());
    }

    #[test]
    fn degenerate_series_have_no_finite_statistic() {
        assert!(newey_west_t_statistic(&[1.0], 0).is_nan());
        assert!(newey_west_t_statistic(&[0.0, 0.0], 0).is_nan());
        assert_eq!(newey_west_t_statistic(&[1.0, 1.0], 0), f64::INFINITY);
    }
}
