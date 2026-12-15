//! Fast cross-sectional signal tests, calibrated against random signals.
//!
//! A *signal* scores every name on every session, and a test asks whether high scores come
//! before high returns. This crate holds the kernels of that test:
//!
//! - [`ranks`]: cross-sectional ranks and the rank information coefficient (IC).
//! - [`returns`]: overlapping forward returns.
//! - [`quantiles`]: quantile returns and the turnover of the top quantile.
//! - [`stats`]: the Newey–West t-statistic of a mean.
//! - [`null`]: the same test on random signals, which shows what chance alone produces.
//!
//! Every table is sessions by names and is borrowed through [`Table`], so a caller can pass
//! row-major or column-major memory without a copy. Missing values are NaN. Kernels run in
//! parallel on the global Rayon pool, and their results do not depend on the thread count.
//!
//! The Python package of the same name wraps these kernels for pandas.

pub mod null;
pub mod quantiles;
pub mod ranks;
pub mod returns;
pub mod stats;
mod table;

pub use table::Table;

#[cfg(feature = "python")]
mod python;
