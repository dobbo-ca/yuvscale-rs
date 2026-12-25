//! AVX2 passes: the vertical pass 16 columns per step (two source rows interleaved, VPMADDWD
//! with a tap pair, `i32` sums), the horizontal pass one output at a time in 16-tap steps.
//!
//! The kernels are safe `target_feature` fns with no `unsafe` in them. `unsafe` is only in the
//! dispatch fns (`v_row`, `h_row`), which take a `Token` that only `detect` builds after checking
//! AVX2, and in the load/store helpers, whose array-reference parameters prove the length.

use crate::sealed::{Sealed, View};
use crate::taps::Taps;
use std::arch::x86_64::*;

/// Proof that the CPU has AVX2: its field is private, so only `detect` builds one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Token(());

pub(super) fn detect() -> Option<Token> {
    is_x86_feature_detected!("avx2").then_some(Token(()))
}

#[inline]
fn ld128(s: &[u8; 16]) -> __m128i {
    // SAFETY: the array type proves `s` is 16 bytes; the load is unaligned. SSE2 is baseline on
    // x86_64, so calling the intrinsic without `target_feature` is sound.
    unsafe { _mm_loadu_si128(s.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ldw(s: &[u16; 16]) -> __m256i {
    // SAFETY: the array type proves `s` is 32 bytes; the load is unaligned.
    unsafe { _mm256_loadu_si256(s.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ldc(s: &[i16; 16]) -> __m256i {
    // SAFETY: the array type proves `s` is 32 bytes; the load is unaligned.
    unsafe { _mm256_loadu_si256(s.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn st(d: &mut [i32; 8], v: __m256i) {
    // SAFETY: the array type proves `d` is 32 bytes; the store is unaligned.
    unsafe { _mm256_storeu_si256(d.as_mut_ptr().cast(), v) }
}

/// 16 samples as biased `i16` lanes, the scalar load minus 32768: `u8` as `v << 8`, `u16` as
/// `min(v, 255) << 8` with `shift`, else as it is; then the top bit flipped.
#[target_feature(enable = "avx2")]
fn load<A: Sealed>(x: &[A; 16], shift: bool) -> __m256i {
    let v = match A::view(x) {
        View::U8(b) => _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(ld128(b))),
        View::U16(w) if shift => {
            _mm256_slli_epi16::<8>(_mm256_min_epu16(ldw(w), _mm256_set1_epi16(255)))
        }
        View::U16(w) => ldw(w),
    };
    _mm256_xor_si256(v, _mm256_set1_epi16(i16::MIN))
}

/// The wrapping sum of the 8 `i32` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn hsum(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4E>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
    _mm_cvtsi128_si32(s)
}

/// See `simd::v_row`.
pub(super) fn v_row<A: Sealed, B>(
    _: Token,
    d: &mut [B],
    cols: usize,
    src: (&[A], usize),
    c: &[i16],
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    // SAFETY: a `Token` exists only once `detect` has seen AVX2 on this CPU.
    unsafe { v_kernel(d, cols, src, c, shift, fin) }
}

/// Per 16 columns: each tap pair's two rows interleaved by VPUNPCKLWD/HWD and VPMADDWD with
/// `(c[k], c[k + 1])` into two `i32` accumulators (an odd last tap pairs with a zero row).
#[target_feature(enable = "avx2")]
fn v_kernel<A: Sealed, B>(
    d: &mut [B],
    cols: usize,
    (top, ss): (&[A], usize),
    c: &[i16],
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    let n = cols.min(d.len()) & !15;
    let Some(d) = d.get_mut(..n) else {
        return 0;
    };
    let row = |k: usize, j: usize| top.get(k * ss + j..).and_then(<[A]>::first_chunk::<16>);
    let (pairs, odd) = c.as_chunks::<2>();
    for (i, out) in d.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let j = 16 * i;
        let (mut lo, mut hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for (p, &[c0, c1]) in pairs.iter().enumerate() {
            let (Some(a), Some(b)) = (row(2 * p, j), row(2 * p + 1, j)) else {
                return j;
            };
            let (a, b) = (load(a, shift), load(b, shift));
            let w = _mm256_set1_epi32(i32::from(c0 as u16) | (i32::from(c1) << 16));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), w));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), w));
        }
        if let [c0] = *odd {
            let Some(a) = row(2 * pairs.len(), j) else {
                return j;
            };
            let (a, b) = (load(a, shift), _mm256_setzero_si256());
            let w = _mm256_set1_epi32(i32::from(c0 as u16));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), w));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), w));
        }
        // lo holds columns 0-3 and 8-11, hi 4-7 and 12-15.
        let (mut first, mut second) = ([0i32; 8], [0i32; 8]);
        st(&mut first, _mm256_permute2x128_si256::<0x20>(lo, hi));
        st(&mut second, _mm256_permute2x128_si256::<0x31>(lo, hi));
        for (o, &a) in out.iter_mut().zip(first.iter().chain(&second)) {
            *o = fin(a);
        }
    }
    n
}

/// See `simd::h_row`.
pub(super) fn h_row<A: Sealed, B>(
    _: Token,
    d: &mut [B],
    s: &[A],
    t: &Taps,
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    // SAFETY: a `Token` exists only once `detect` has seen AVX2 on this CPU.
    unsafe { h_kernel(d, s, t, shift, fin) }
}

/// Per output: VPMADDWD of 16 taps and 16 samples per step into one `i32` accumulator, the last
/// step's taps past the row width masked to 0, then a horizontal sum.
#[target_feature(enable = "avx2")]
fn h_kernel<A: Sealed, B>(
    d: &mut [B],
    s: &[A],
    t: &Taps,
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    let w = t.width;
    let steps = w.div_ceil(16);
    let rem = (w + 16 - 16 * steps) as i16;
    let idx = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let mask = _mm256_cmpgt_epi16(_mm256_set1_epi16(rem), idx);
    for (i, (o, &l)) in d.iter_mut().zip(&t.left).enumerate() {
        let mut acc = _mm256_setzero_si256();
        for q in 0..steps {
            let c = t
                .coef
                .get(i * w + 16 * q..)
                .and_then(<[i16]>::first_chunk::<16>);
            let x = s.get(l + 16 * q..).and_then(<[A]>::first_chunk::<16>);
            let (Some(c), Some(x)) = (c, x) else {
                return i;
            };
            let c = if q + 1 == steps {
                _mm256_and_si256(ldc(c), mask)
            } else {
                ldc(c)
            };
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(c, load(x, shift)));
        }
        *o = fin(hsum(acc));
    }
    d.len().min(t.left.len())
}
