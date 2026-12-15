//! Alpha factor significance testing, calibrated against random factors.
//!
//! An *alpha factor* scores every asset on every date, and a test asks whether high scores
//! come before high returns. This crate holds the kernels of that test:
//!
//! - [`forward_returns`]: overlapping forward returns.
//! - [`information_coefficient`]: cross-sectional ranks and the rank information coefficient
//!   (IC), optionally within sectors or other groups.
//! - [`quantiles`]: mean returns by quantile and the turnover of the top quantile.
//! - [`newey_west`]: the t-statistic of a mean with a Newey–West variance.
//! - [`random_factors`]: the same test on random factors, which shows what luck alone earns.
//!
//! Every input is a panel of dates by assets, borrowed through [`PanelView`], so a caller can
//! pass row-major or column-major memory without a copy. Missing values are NaN. Kernels run
//! in parallel on the global Rayon pool, and their results do not depend on the thread count.
//!
//! The Python package of the same name wraps these kernels for pandas.

pub mod forward_returns;
pub mod information_coefficient;
pub mod newey_west;
mod panel;
pub mod quantiles;
pub mod random_factors;

pub use panel::PanelView;

#[cfg(feature = "python")]
mod python_bindings;
