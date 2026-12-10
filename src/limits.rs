/// Caps on one call. Zero is a real cap (nothing passes), not "use the default".
///
/// ```
/// use yuvscale::Limits;
/// // A caller with 64 MiB to spare for scaling.
/// let limits = Limits { max_alloc: 64 << 20, ..Limits::default() };
/// assert_eq!(limits.max_pixels, 1 << 26);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Luma pixels of the source (the target is never larger). Default `1 << 26`.
    pub max_pixels: u64,
    /// Bytes of working memory: the tap tables and the intermediate plane, which a
    /// [`Scaler`](crate::Scaler) keeps (counted at their capacity), and the weight row used
    /// while the taps are built. The need is computed from the sizes before anything is
    /// allocated. Default `1 << 28`.
    pub max_alloc: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_pixels: 1 << 26,
            max_alloc: 1 << 28,
        }
    }
}
