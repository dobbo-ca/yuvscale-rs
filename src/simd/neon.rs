//! NEON passes: the vertical pass 8 columns per step (SMLAL and SMLAL2 by each tap into two `i32`
//! accumulators), the horizontal pass one output at a time in 8-tap steps.
//!
//! The kernels are safe `target_feature` fns with no `unsafe` in them. `unsafe` is only in the
//! dispatch fns (`v_row`, `h_row`), which take a `Token` that only `detect` builds after checking
//! NEON, and in the load/store helpers, whose array-reference parameters prove the length.

use crate::sealed::{Sealed, View};
use crate::taps::Taps;
use std::arch::aarch64::*;

/// Proof that the CPU has NEON: its field is private, so only `detect` builds one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Token(());

pub(super) fn detect() -> Option<Token> {
    std::arch::is_aarch64_feature_detected!("neon").then_some(Token(()))
}

#[inline]
fn ldb(s: &[u8; 8]) -> uint8x8_t {
    // SAFETY: the array type proves `s` is 8 bytes. NEON is baseline on aarch64, so calling the
    // intrinsic without `target_feature` is sound.
    unsafe { vld1_u8(s.as_ptr()) }
}

#[inline]
fn ldw(s: &[u16; 8]) -> uint16x8_t {
    // SAFETY: the array type proves `s` is 16 bytes. NEON is baseline on aarch64.
    unsafe { vld1q_u16(s.as_ptr()) }
}

#[inline]
fn ldc(s: &[i16; 8]) -> int16x8_t {
    // SAFETY: the array type proves `s` is 16 bytes. NEON is baseline on aarch64.
    unsafe { vld1q_s16(s.as_ptr()) }
}

#[inline]
fn st(d: &mut [i32; 4], v: int32x4_t) {
    // SAFETY: the array type proves `d` is 16 bytes. NEON is baseline on aarch64.
    unsafe { vst1q_s32(d.as_mut_ptr(), v) }
}

/// 8 samples as biased `i16` lanes, the scalar load minus 32768: `u8` as `v << 8` (USHLL #8),
/// `u16` as `min(v, 255) << 8` with `shift`, else as it is; then the top bit flipped.
#[target_feature(enable = "neon")]
fn load<A: Sealed>(x: &[A; 8], shift: bool) -> int16x8_t {
    let v = match A::view(x) {
        View::U8(b) => vshll_n_u8::<8>(ldb(b)),
        View::U16(w) if shift => vshlq_n_u16::<8>(vminq_u16(ldw(w), vdupq_n_u16(255))),
        View::U16(w) => ldw(w),
    };
    vreinterpretq_s16_u16(veorq_u16(v, vdupq_n_u16(0x8000)))
}

/// See `simd::v_row`.
// NEON is baseline on aarch64, so a newer rustc may allow the kernel call without `unsafe`.
#[allow(unused_unsafe)]
pub(super) fn v_row<A: Sealed, B>(
    _: Token,
    d: &mut [B],
    cols: usize,
    src: (&[A], usize),
    c: &[i16],
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    // SAFETY: a `Token` exists only once `detect` has seen NEON on this CPU.
    unsafe { v_kernel(d, cols, src, c, shift, fin) }
}

/// Per 8 columns: SMLAL (low half) and SMLAL2 (high half) of each row by its tap.
#[target_feature(enable = "neon")]
fn v_kernel<A: Sealed, B>(
    d: &mut [B],
    cols: usize,
    (top, ss): (&[A], usize),
    c: &[i16],
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    let n = cols.min(d.len()) & !7;
    let Some(d) = d.get_mut(..n) else {
        return 0;
    };
    for (i, out) in d.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let j = 8 * i;
        let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
        for (k, &ck) in c.iter().enumerate() {
            let Some(x) = top.get(k * ss + j..).and_then(<[A]>::first_chunk::<8>) else {
                return j;
            };
            let x = load(x, shift);
            lo = vmlal_s16(lo, vget_low_s16(x), vdup_n_s16(ck));
            hi = vmlal_high_s16(hi, x, vdupq_n_s16(ck));
        }
        let (mut first, mut second) = ([0i32; 4], [0i32; 4]);
        st(&mut first, lo);
        st(&mut second, hi);
        for (o, &a) in out.iter_mut().zip(first.iter().chain(&second)) {
            *o = fin(a);
        }
    }
    n
}

/// See `simd::h_row`.
// See `v_row` on the `allow`.
#[allow(unused_unsafe)]
pub(super) fn h_row<A: Sealed, B>(
    _: Token,
    d: &mut [B],
    s: &[A],
    t: &Taps,
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    // SAFETY: a `Token` exists only once `detect` has seen NEON on this CPU.
    unsafe { h_kernel(d, s, t, shift, fin) }
}

const IDX: [u16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Per output: SMLAL and SMLAL2 of 8 taps and 8 samples per step into one `i32` accumulator, the
/// last step's taps past the row width masked to 0, then ADDV.
#[target_feature(enable = "neon")]
fn h_kernel<A: Sealed, B>(
    d: &mut [B],
    s: &[A],
    t: &Taps,
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    let w = t.width;
    let steps = w.div_ceil(8);
    let rem = (w + 8 - 8 * steps) as u16;
    let mask = vreinterpretq_s16_u16(vcltq_u16(ldw(&IDX), vdupq_n_u16(rem)));
    for (i, (o, &l)) in d.iter_mut().zip(&t.left).enumerate() {
        let mut acc = vdupq_n_s32(0);
        for q in 0..steps {
            let c = t
                .coef
                .get(i * w + 8 * q..)
                .and_then(<[i16]>::first_chunk::<8>);
            let x = s.get(l + 8 * q..).and_then(<[A]>::first_chunk::<8>);
            let (Some(c), Some(x)) = (c, x) else {
                return i;
            };
            let c = if q + 1 == steps {
                vandq_s16(ldc(c), mask)
            } else {
                ldc(c)
            };
            let x = load(x, shift);
            acc = vmlal_s16(acc, vget_low_s16(c), vget_low_s16(x));
            acc = vmlal_high_s16(acc, c, x);
        }
        *o = fin(vaddvq_s32(acc));
    }
    d.len().min(t.left.len())
}
