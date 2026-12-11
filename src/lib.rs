//! Downscaler for planar Y'CbCr 4:2:0 frames, 8-bit (`u8` or `u16`) and 10-bit (`u16`), held to
//! ffmpeg's `zscale` filter (the zimg library) by a CI gate.
//!
//! Lanczos-3 or spline36 with zimg's definitions, zimg's sample positions and chroma offsets, and
//! zimg's integer arithmetic (Q14 `i16` taps with error diffusion, `i32` sums, a `u16`
//! intermediate at the working depth), aiming at bit-exact output against `zscale`. Downscale
//! only: a larger target is [`Error::Upscale`]. No range, matrix or transfer change; the only
//! clamp is to `[0, 2^depth - 1]`.
//!
//! Build a [`Scaler`] once per size pair and call [`Scaler::scale`] per frame, or call
//! [`scale()`] once. Every call takes [`Limits`] and a cancel flag; `docs/limits.md` has the
//! details.
//!
//! ```
//! use std::sync::atomic::AtomicBool;
//! use yuvscale::{ChromaLoc, Filter, Frame420, Frame420Mut, Limits};
//!
//! # fn main() -> Result<(), yuvscale::Error> {
//! let (y, c) = (vec![100u8; 64 * 36], vec![128u8; 32 * 18]);
//! let src = Frame420 { planes: [&y[..], &c[..], &c[..]], strides: [64, 32, 32], w: 64, h: 36 };
//! let (mut oy, mut ocb, mut ocr) = (vec![0u8; 32 * 18], vec![0u8; 16 * 9], vec![0u8; 16 * 9]);
//! let mut dst = Frame420Mut {
//!     planes: [&mut oy[..], &mut ocb[..], &mut ocr[..]],
//!     strides: [32, 16, 16],
//!     w: 32,
//!     h: 18,
//! };
//! let cancel = AtomicBool::new(false);
//! yuvscale::scale(&mut dst, &src, 8, Filter::Lanczos3, ChromaLoc::Left, &Limits::default(), &cancel)?;
//! // The taps of every output sum to exactly 2^14, so a flat plane stays flat.
//! assert!(oy.iter().all(|&v| v == 100));
//! # Ok(())
//! # }
//! ```
#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented
    )
)]

mod error;
mod limits;
#[cfg(any(test, feature = "reference"))]
mod model;
mod parallel;
mod scaler;
mod simd;
mod sin;
mod taps;

pub use error::Error;
pub use limits::Limits;
pub use parallel::{ThreadPool, shared_pool_started};
#[cfg(fuzzing)]
pub use scaler::fuzz_taps;
#[cfg(feature = "reference")]
pub use scaler::reference;
pub use scaler::{Scaler, scale};
#[cfg(fuzzing)]
pub use simd::force_scalar;
pub use simd::tier;

use std::sync::atomic::{AtomicBool, Ordering};

/// A sample type: `u8` (depth 8) or `u16` (depth 8 or 10).
pub trait Sample: Copy + sealed::Sealed {}
impl Sample for u8 {}
impl Sample for u16 {}

mod sealed {
    pub trait Sealed: Copy + Send + Sync {
        /// The deepest `Spec::depth` the type holds.
        const MAX_DEPTH: u32;
        /// The sample as fed to the first pass: `v << 8` at depth 8 (`min(v, 255) << 8` for
        /// `u16`), `v` at depth 10.
        fn load(self, depth: u32) -> i32;
        /// A result at the working depth back to a sample: round half to even and clamp to 255
        /// at depth 8, as it is at depth 10.
        fn store(y: u16, depth: u32) -> Self;
        /// A run of samples by its real type, for the SIMD loaders.
        fn view<const N: usize>(c: &[Self; N]) -> View<'_, N>;
    }

    /// A run of `u8` or `u16` samples.
    pub enum View<'a, const N: usize> {
        U8(&'a [u8; N]),
        U16(&'a [u16; N]),
    }

    impl Sealed for u8 {
        const MAX_DEPTH: u32 = 8;
        fn load(self, _: u32) -> i32 {
            i32::from(self) << 8
        }
        fn store(y: u16, _: u32) -> u8 {
            super::narrow(y)
        }
        fn view<const N: usize>(c: &[u8; N]) -> View<'_, N> {
            View::U8(c)
        }
    }

    impl Sealed for u16 {
        const MAX_DEPTH: u32 = 10;
        fn view<const N: usize>(c: &[u16; N]) -> View<'_, N> {
            View::U16(c)
        }
        fn load(self, depth: u32) -> i32 {
            if depth == 8 {
                i32::from(self.min(255)) << 8
            } else {
                i32::from(self)
            }
        }
        fn store(y: u16, depth: u32) -> u16 {
            if depth == 8 {
                u16::from(super::narrow(y))
            } else {
                y
            }
        }
    }
}

/// zimg's 16-bit to 8-bit narrowing with dither "none": `min(255, round_ties_even(y / 256))`.
fn narrow(y: u16) -> u8 {
    let (q, r) = (y >> 8, y & 0xff);
    let up = r > 128 || (r == 128 && (q & 1) == 1);
    u8::try_from(q + u16::from(up)).unwrap_or(u8::MAX)
}

/// The resampling filter, with zimg's definition. Both have support 3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Filter {
    /// `sinc(x) sinc(x / 3)` for `|x| < 3`. The default: every Lanczos-3 case passes the gate
    /// (design.md section 10).
    #[default]
    Lanczos3,
    /// The spline36 piecewise cubic.
    Spline36,
}

/// Chroma siting (H.273 `chroma_sample_loc_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChromaLoc {
    /// Type 0: horizontally co-sited with the left luma sample, vertically centred. Also the
    /// right choice when the siting is unknown.
    #[default]
    Left,
    /// Type 1: centred both ways.
    Center,
    /// Type 2: co-sited with the top-left luma sample.
    TopLeft,
    /// Type 3: horizontally centred, vertically co-sited with the top luma row.
    Top,
    /// Type 4: horizontally co-sited with the left luma sample, vertically with the bottom row.
    BottomLeft,
    /// Type 5: horizontally centred, vertically co-sited with the bottom luma row.
    Bottom,
}

impl ChromaLoc {
    /// The siting of H.273 `chroma_sample_loc_type` `code` (0 to 5); `None` for any other
    /// code. ffmpeg's `AVChromaLocation` is this code plus 1.
    ///
    /// ```
    /// use yuvscale::ChromaLoc;
    /// assert_eq!(ChromaLoc::from_h273(3), Some(ChromaLoc::Top));
    /// assert_eq!(ChromaLoc::from_h273(6), None);
    /// ```
    pub fn from_h273(code: u8) -> Option<ChromaLoc> {
        match code {
            0 => Some(ChromaLoc::Left),
            1 => Some(ChromaLoc::Center),
            2 => Some(ChromaLoc::TopLeft),
            3 => Some(ChromaLoc::Top),
            4 => Some(ChromaLoc::BottomLeft),
            5 => Some(ChromaLoc::Bottom),
            _ => None,
        }
    }

    /// The active origin of a chroma plane, horizontal and vertical, in chroma samples: zimg's
    /// offset (`-0.5 + 0.5 * 0.5` for left and top, `0.5 - 0.5 * 0.5` for bottom, 0 for
    /// centre) subtracted from 0.
    fn origin(self) -> (f64, f64) {
        let h = match self {
            ChromaLoc::Left | ChromaLoc::TopLeft | ChromaLoc::BottomLeft => 0.25,
            ChromaLoc::Center | ChromaLoc::Top | ChromaLoc::Bottom => 0.0,
        };
        let v = match self {
            ChromaLoc::TopLeft | ChromaLoc::Top => 0.25,
            ChromaLoc::BottomLeft | ChromaLoc::Bottom => -0.25,
            ChromaLoc::Left | ChromaLoc::Center => 0.0,
        };
        (h, v)
    }
}

/// A borrowed 4:2:0 frame. `w`, `h` are luma; chroma is `ceil(w / 2) x ceil(h / 2)`. Strides are
/// in samples, per plane (Y, Cb, Cr).
#[derive(Debug, Clone, Copy)]
pub struct Frame420<'a, S: Sample> {
    pub planes: [&'a [S]; 3],
    pub strides: [usize; 3],
    pub w: usize,
    pub h: usize,
}

/// A 4:2:0 target frame, laid out as [`Frame420`].
#[derive(Debug)]
pub struct Frame420Mut<'a, S: Sample> {
    pub planes: [&'a mut [S]; 3],
    pub strides: [usize; 3],
    pub w: usize,
    pub h: usize,
}

/// What a [`Scaler`] does: luma sizes `(w, h)`, depth 8 or 10, filter and siting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spec {
    pub src: (usize, usize),
    pub dst: (usize, usize),
    pub depth: u32,
    pub filter: Filter,
    /// Source chroma siting.
    pub chroma: ChromaLoc,
    /// Target chroma siting (may differ from `chroma`; the luma plane is not affected).
    pub dst_chroma: ChromaLoc,
}

// Test hook: the Nth `cancelled` call on this thread fails (0 = off).
#[cfg(test)]
thread_local! {
    static CANCEL_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `Err(Cancelled)` once the flag is set.
fn cancelled(cancel: &AtomicBool) -> Result<(), Error> {
    #[cfg(test)]
    if CANCEL_AT.with(|c| {
        let n = c.get();
        c.set(n.saturating_sub(1));
        n == 1
    }) {
        return Err(Error::Cancelled);
    }
    if cancel.load(Ordering::Relaxed) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

/// `vec![v; n]`, with an allocator refusal as [`Error::OutOfMemory`].
fn try_vec<T: Clone>(n: usize, v: T) -> Result<Vec<T>, Error> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| Error::OutOfMemory)?;
    out.resize(n, v);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{ChromaLoc, narrow};

    #[test]
    fn from_h273_maps_every_code() {
        let all = [
            ChromaLoc::Left,
            ChromaLoc::Center,
            ChromaLoc::TopLeft,
            ChromaLoc::Top,
            ChromaLoc::BottomLeft,
            ChromaLoc::Bottom,
        ];
        for (code, loc) in (0u8..).zip(all) {
            assert_eq!(ChromaLoc::from_h273(code), Some(loc));
        }
        assert!((6..=u8::MAX).all(|c| ChromaLoc::from_h273(c).is_none()));
        assert_eq!(ChromaLoc::Left.origin(), (0.25, 0.0));
        assert_eq!(ChromaLoc::Center.origin(), (0.0, 0.0));
        assert_eq!(ChromaLoc::TopLeft.origin(), (0.25, 0.25));
        assert_eq!(ChromaLoc::Top.origin(), (0.0, 0.25));
        assert_eq!(ChromaLoc::BottomLeft.origin(), (0.25, -0.25));
        assert_eq!(ChromaLoc::Bottom.origin(), (0.0, -0.25));
    }

    #[test]
    fn narrow_rounds_half_to_even() {
        assert_eq!(narrow(0), 0);
        assert_eq!(narrow(127), 0);
        assert_eq!(narrow(128), 0);
        assert_eq!(narrow(129), 1);
        assert_eq!(narrow(256 + 128), 2);
        assert_eq!(narrow(100 << 8), 100);
        assert_eq!(narrow(255 << 8), 255);
        assert_eq!(narrow((255 << 8) + 128), 255);
        assert_eq!(narrow(u16::MAX), 255);
    }
}
