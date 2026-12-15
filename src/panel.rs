//! A borrowed panel of dates by assets in either memory layout.

/// A borrowed panel of dates by assets, row-major or column-major.
///
/// # Examples
///
/// ```
/// use dartboard::PanelView;
///
/// let by_date = PanelView::row_major(&[1, 2, 3, 4, 5, 6], [2, 3]);
/// let by_asset = PanelView::column_major(&[1, 4, 2, 5, 3, 6], [2, 3]);
/// assert_eq!(by_date.get(1, 0), 4);
/// assert_eq!(by_asset.get(1, 0), 4);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct PanelView<'a, T> {
    values: &'a [T],
    shape: [usize; 2],
    /// Elements from one date to the next, and from one asset to the next.
    strides: [usize; 2],
}

impl<'a, T: Copy> PanelView<'a, T> {
    /// Wraps values stored one date after another.
    ///
    /// # Panics
    ///
    /// Panics if `values` does not hold exactly one element for each date and asset.
    pub fn row_major(values: &'a [T], shape: [usize; 2]) -> Self {
        assert_eq!(
            values.len(),
            shape[0] * shape[1],
            "values do not fill shape"
        );
        Self {
            values,
            shape,
            strides: [shape[1], 1],
        }
    }

    /// Wraps values stored one asset after another, as pandas stores a frame of one type.
    ///
    /// # Panics
    ///
    /// Panics if `values` does not hold exactly one element for each date and asset.
    pub fn column_major(values: &'a [T], shape: [usize; 2]) -> Self {
        assert_eq!(
            values.len(),
            shape[0] * shape[1],
            "values do not fill shape"
        );
        Self {
            values,
            shape,
            strides: [1, shape[0]],
        }
    }

    /// Returns the number of dates and the number of assets.
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Returns the value of one asset on one date.
    #[inline]
    pub fn get(&self, date: usize, asset: usize) -> T {
        self.values[date * self.strides[0] + asset * self.strides[1]]
    }
}

/// Panics unless the optional group labels have the shape of the other panels.
pub(crate) fn assert_group_shape(groups: Option<PanelView<u32>>, shape: [usize; 2]) {
    assert!(
        groups.is_none_or(|groups| groups.shape() == shape),
        "panels differ in shape"
    );
}
