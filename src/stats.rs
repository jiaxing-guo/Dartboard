//! Statistics of a daily series.

/// Returns the mean of the values that are not NaN, or NaN if there are none.
pub(crate) fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values
        .filter(|value| !value.is_nan())
        .fold((0.0, 0usize), |(sum, count), value| {
            (sum + value, count + 1)
        });
    sum / count as f64
}

/// Returns the t-statistic of the mean of `values` with a Newey–West variance.
///
/// The variance adds the autocovariances up to `lags` with Bartlett weights, which fall
/// linearly to zero. Overlapping returns make daily ICs autocorrelated, and a plain t-test
/// that ignores this reports far too much significance.
///
/// Returns NaN for fewer than two values. A constant nonzero series has no variance and
/// returns an infinity.
///
/// # Examples
///
/// ```
/// use dartboard::stats::newey_west_t;
///
/// // Without lags, this is the mean over its standard error with divisor n.
/// assert_eq!(newey_west_t(&[1.0, 3.0], 0), 2.0 / 0.5_f64.sqrt());
/// ```
pub fn newey_west_t(values: &[f64], lags: usize) -> f64 {
    let count = values.len();
    if count < 2 {
        return f64::NAN;
    }
    let n = count as f64;
    let mean = values.iter().sum::<f64>() / n;
    let centred: Vec<f64> = values.iter().map(|value| value - mean).collect();
    let autocovariance = |lag: usize| {
        let products = centred[lag..].iter().zip(&centred);
        products.map(|(now, before)| now * before).sum::<f64>() / n
    };
    let variance = (1..=lags.min(count - 1)).fold(autocovariance(0), |variance, lag| {
        let weight = 1.0 - lag as f64 / (lags + 1) as f64;
        variance + 2.0 * weight * autocovariance(lag)
    });
    mean / (variance / n).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_skips_nan_and_is_nan_without_a_value() {
        assert_eq!(mean([1.0, f64::NAN, 2.0].into_iter()), 1.5);
        assert!(mean([f64::NAN].into_iter()).is_nan());
    }

    #[test]
    fn one_lag_adds_half_weighted_autocovariance() {
        // Centred: -1, -1, 1, 1. Autocovariances: 1 at lag 0 and 1/4 at lag 1.
        let expected = 2.0 / ((1.0 + 2.0 * 0.5 * 0.25) / 4.0_f64).sqrt();
        assert!((newey_west_t(&[1.0, 1.0, 3.0, 3.0], 1) - expected).abs() < 1e-15);
    }

    #[test]
    fn lags_beyond_the_series_are_ignored() {
        assert!(newey_west_t(&[1.0, 2.0, 4.0], 50).is_finite());
    }

    #[test]
    fn degenerate_series_have_no_finite_statistic() {
        assert!(newey_west_t(&[1.0], 0).is_nan());
        assert!(newey_west_t(&[0.0, 0.0], 0).is_nan());
        assert_eq!(newey_west_t(&[1.0, 1.0], 0), f64::INFINITY);
    }
}
