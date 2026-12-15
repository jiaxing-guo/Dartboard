//! A borrowed two-dimensional table in either memory layout.

/// A borrowed table of sessions by names, row-major or column-major.
///
/// # Examples
///
/// ```
/// use dartboard::Table;
///
/// let rows = Table::row_major(&[1, 2, 3, 4, 5, 6], [2, 3]);
/// let columns = Table::column_major(&[1, 4, 2, 5, 3, 6], [2, 3]);
/// assert_eq!(rows.at(1, 0), 4);
/// assert_eq!(columns.at(1, 0), 4);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Table<'a, T> {
    data: &'a [T],
    shape: [usize; 2],
    /// Cells from one session to the next, and from one name to the next.
    strides: [usize; 2],
}

impl<'a, T: Copy> Table<'a, T> {
    /// Wraps cells stored one session after another.
    ///
    /// # Panics
    ///
    /// Panics if `data` does not hold exactly one cell for each session and name.
    pub fn row_major(data: &'a [T], shape: [usize; 2]) -> Self {
        assert_eq!(data.len(), shape[0] * shape[1], "data does not fill shape");
        Self {
            data,
            shape,
            strides: [shape[1], 1],
        }
    }

    /// Wraps cells stored one name after another, as pandas stores a frame of one type.
    ///
    /// # Panics
    ///
    /// Panics if `data` does not hold exactly one cell for each session and name.
    pub fn column_major(data: &'a [T], shape: [usize; 2]) -> Self {
        assert_eq!(data.len(), shape[0] * shape[1], "data does not fill shape");
        Self {
            data,
            shape,
            strides: [1, shape[0]],
        }
    }

    /// Returns the number of sessions and the number of names.
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Returns the cell of one session and name.
    #[inline]
    pub fn at(&self, session: usize, name: usize) -> T {
        self.data[session * self.strides[0] + name * self.strides[1]]
    }
}
