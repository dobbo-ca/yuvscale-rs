use std::fmt;

/// Every way a call fails. No call writes to the target after an argument or limit error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A bad frame, stride, buffer length, depth or sample type, a zero size, a frame that does
    /// not match the [`Spec`](crate::Spec), or a size that overflows.
    Invalid(&'static str),
    /// A target dimension above the source's.
    Upscale,
    /// The source's luma pixels passed `Limits::max_pixels`.
    PixelLimit { got: u64, max: u64 },
    /// The working memory passed `Limits::max_alloc`; `got` is the need.
    AllocLimit { got: u64, max: u64 },
    /// The allocator refused a size that is within the limits.
    OutOfMemory,
    /// The cancel flag was set. The target can be partly written.
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(why) => write!(f, "yuvscale: invalid argument: {why}"),
            Self::Upscale => {
                f.write_str("yuvscale: upscale: a target dimension is above the source's")
            }
            Self::PixelLimit { got, max } => {
                write!(f, "yuvscale: pixels {got} exceeds limit {max}")
            }
            Self::AllocLimit { got, max } => {
                write!(f, "yuvscale: working bytes {got} exceeds limit {max}")
            }
            Self::OutOfMemory => f.write_str("yuvscale: out of memory"),
            Self::Cancelled => f.write_str("yuvscale: cancelled"),
        }
    }
}

impl std::error::Error for Error {}
