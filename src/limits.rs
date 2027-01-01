use crate::parallel::{ThreadPool, available_parallelism};

/// Caps on one call. Zero is a real cap (nothing passes), not "use the default", except
/// `max_threads`, where 0 is 1.
///
/// ```
/// use yuvscale::Limits;
/// // A caller in a 2-CPU pod with 64 MiB to spare for scaling.
/// let limits = Limits { max_threads: 2, max_alloc: 64 << 20, ..Limits::default() };
/// assert_eq!(limits.max_pixels, 1 << 26);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Luma pixels of the source (the target is never larger). Default `1 << 26`.
    pub max_pixels: u64,
    /// Bytes of working memory: the tap tables and the intermediate plane, which a
    /// [`Scaler`](crate::Scaler) keeps (counted at their capacity), and the weight row used
    /// while the taps are built. The need is computed from the sizes before anything is
    /// allocated. Threads add no working memory. Default `1 << 28`.
    pub max_alloc: usize,
    /// The most OS threads one call uses, the calling thread included. Default
    /// `std::thread::available_parallelism()`, or 1 if that is unknown. 1 (and 0, which is
    /// treated as 1) runs everything on the calling thread: no thread is spawned and no pool is
    /// touched. A call made on a rayon worker thread does the same whatever the value. The output
    /// of an `Ok` call does not depend on it.
    pub max_threads: usize,
    /// The worker threads the call runs its bands on, taking at most `max_threads - 1` of them
    /// besides the calling thread. Default `None`: a call with `max_threads` above 1 then uses the
    /// crate's shared pool, built on the first such call that has work for a second thread, with
    /// `available_parallelism` threads. A pool given here always wins and the shared one is not
    /// built for the call. A call made on a rayon worker thread uses no pool and runs on that
    /// thread. Create one with [`ThreadPool::new`] and keep it.
    pub pool: Option<ThreadPool>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_pixels: 1 << 26,
            max_alloc: 1 << 28,
            max_threads: available_parallelism(),
            pool: None,
        }
    }
}
