//! SIMD tiers: AVX2 on x86_64, NEON on aarch64, each beside the scalar passes in `scaler.rs`.
//! A tier does the tap sums of whole lane steps from the start of a row and returns how many
//! outputs it finished; the scalar code finishes the rest. The sums are wrapping `i32` sums of
//! `i16` products, so their order does not matter and every tier equals scalar bit for bit; each
//! output goes through the same `finish` and store as the scalar code.
//!
//! The tier is detected once, best first. `YUVSCALE_SIMD=scalar` forces scalar; `avx2` caps
//! x86_64 at AVX2 (the best tier there today); `avx512` asks for AVX-512, which no tier has yet.
//! A tier the CPU lacks is not a panic: the best tier it has runs, and the test
//! `simd_tier_in_use` fails when the asked tier is not the one in use.

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2;
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon;

use crate::sealed::Sealed;
use crate::taps::Taps;
use std::sync::OnceLock;

/// A tier. A SIMD variant holds its module's token, which only that module's `detect` builds
/// after the CPU check, so holding one proves the CPU has the tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tier {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2(avx2::Token),
    #[cfg(target_arch = "aarch64")]
    Neon(neon::Token),
}

/// The best tier this CPU has.
fn best() -> Tier {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = avx2::detect() {
        return Tier::Avx2(t);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = neon::detect() {
        return Tier::Neon(t);
    }
    Tier::Scalar
}

/// Fuzz hook (`--cfg fuzzing` only): while set, every pass is scalar, so a target can compare
/// the tier with scalar in one process.
#[cfg(fuzzing)]
static FORCE_SCALAR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Fuzz hook: forces the scalar passes while `on`. Not for callers.
#[cfg(fuzzing)]
#[doc(hidden)]
pub fn force_scalar(on: bool) {
    FORCE_SCALAR.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The tier in use: detected once, `YUVSCALE_SIMD=scalar` forces scalar.
pub(crate) fn active() -> Tier {
    #[cfg(fuzzing)]
    if FORCE_SCALAR.load(std::sync::atomic::Ordering::Relaxed) {
        return Tier::Scalar;
    }
    static T: OnceLock<Tier> = OnceLock::new();
    *T.get_or_init(|| match std::env::var_os("YUVSCALE_SIMD") {
        Some(v) if v == "scalar" => Tier::Scalar,
        _ => best(),
    })
}

/// The SIMD tier the passes run on this host: `"avx2"`, `"neon"` or `"generic"` (scalar).
/// `YUVSCALE_SIMD=scalar` lowers it to `"generic"`. It spawns no thread and allocates only once,
/// on the first call, to read `YUVSCALE_SIMD`, so it takes no `Limits`.
pub fn tier() -> &'static str {
    match active() {
        Tier::Scalar => "generic",
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2(_) => "avx2",
        #[cfg(target_arch = "aarch64")]
        Tier::Neon(_) => "neon",
    }
}

/// One output row of the vertical pass: `d[j] = fin(sum_k c[k] * x(top[k * ss + j]))` for `j`
/// from 0 in whole lane steps below `min(cols, d.len())`, where `x` is the biased load (`shift`:
/// `u16` at depth 8, `min(v, 255) << 8`; `u8` is always shifted). Returns how many it did.
pub(crate) fn v_row<A: Sealed, B>(
    tier: Tier,
    d: &mut [B],
    cols: usize,
    src: (&[A], usize),
    c: &[i16],
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    match tier {
        Tier::Scalar => 0,
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2(t) => avx2::v_row(t, d, cols, src, c, shift, fin),
        #[cfg(target_arch = "aarch64")]
        Tier::Neon(t) => neon::v_row(t, d, cols, src, c, shift, fin),
    }
}

/// One output row of the horizontal pass: `d[i] = fin(sum_k coef[i][k] * x(s[left[i] + k]))`
/// for `i` from 0, as long as the lane steps of output `i` (taps past `t.width` masked to 0) fit
/// in `t.coef` and `s`. `s` runs from the row start to the end of the plane, so a step may read
/// the next row's samples, each times a zero tap. Returns how many outputs it did.
pub(crate) fn h_row<A: Sealed, B>(
    tier: Tier,
    d: &mut [B],
    s: &[A],
    t: &Taps,
    shift: bool,
    fin: &impl Fn(i32) -> B,
) -> usize {
    match tier {
        Tier::Scalar => 0,
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2(k) => avx2::h_row(k, d, s, t, shift, fin),
        #[cfg(target_arch = "aarch64")]
        Tier::Neon(k) => neon::h_row(k, d, s, t, shift, fin),
    }
}

/// Every SIMD tier this host has, best first. The CI hosts must have AVX2 (x86_64) or NEON
/// (aarch64).
#[cfg(test)]
pub(crate) fn tiers() -> Vec<Tier> {
    #[allow(unused_mut)]
    let mut v = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        assert!(is_x86_feature_detected!("avx2"), "AVX2 expected on x86_64");
        v.extend(avx2::detect().map(Tier::Avx2));
    }
    #[cfg(target_arch = "aarch64")]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("neon"),
            "NEON expected on aarch64"
        );
        v.extend(neon::detect().map(Tier::Neon));
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(!v.is_empty());
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Logs the tier in use (`--nocapture`), so a CI log shows what the run tested, and fails
    /// when `YUVSCALE_SIMD` asked for a tier that is not the one in use.
    #[test]
    fn simd_tier_in_use() {
        eprintln!("SIMD tier: {}", tier());
        match std::env::var_os("YUVSCALE_SIMD") {
            Some(v) if v == "scalar" => assert_eq!(tier(), "generic"),
            Some(v) if v == "avx2" && cfg!(target_arch = "x86_64") => assert_eq!(tier(), "avx2"),
            Some(v) if v == "avx512" => assert_eq!(tier(), "avx512"),
            _ => assert_eq!(tier() == "generic", tiers().is_empty()),
        }
    }

    struct Rng(u64);

    impl Rng {
        fn step(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.step() % n as u64) as usize
        }
    }

    /// Lanes per step of the vertical pass and taps per step of the horizontal pass.
    fn lanes(t: Tier) -> usize {
        match t {
            Tier::Scalar => 1,
            #[cfg(target_arch = "x86_64")]
            Tier::Avx2(_) => 16,
            #[cfg(target_arch = "aarch64")]
            Tier::Neon(_) => 8,
        }
    }

    /// The scalar code's biased load: `u8` always `<< 8`, `u16` `min(v, 255) << 8` with `shift`.
    fn x<A: Sealed>(v: A, shift: bool) -> i32 {
        v.load(if shift { 8 } else { 10 }) - 32768
    }

    /// Samples of one case: random, all 0, all the type's maximum, or the extremes mixed in.
    fn samples<A>(r: &mut Rng, n: usize, make: impl Fn(u64) -> A, max: A, zero: A) -> Vec<A>
    where
        A: Copy,
    {
        let mode = r.below(4);
        (0..n)
            .map(|_| {
                let v = r.step();
                match (mode, v % 4) {
                    (1, _) | (3, 0) => zero,
                    (2, _) | (3, 1) => max,
                    _ => make(v >> 8),
                }
            })
            .collect()
    }

    /// Taps over the whole `i16` range, the extremes included, so wrapping is exercised.
    fn coefs(r: &mut Rng, n: usize) -> Vec<i16> {
        (0..n)
            .map(|_| match r.step() % 8 {
                0 => i16::MIN,
                1 => i16::MAX,
                v => (r.step() >> (v * 2)) as i16,
            })
            .collect()
    }

    fn v_case<A: Sealed>(r: &mut Rng, t: Tier, src: &[A], shift: bool) {
        let cols = 1 + r.below(70);
        let ss = cols + r.below(20);
        let taps = 1 + r.below(16);
        let off = r.below(4);
        let len = off + ss * (taps - 1) + cols;
        let Some(top) = src.get(off..len) else {
            return;
        };
        let c = coefs(r, taps);
        let mut got = vec![None; cols + r.below(4)];
        let done = v_row(t, &mut got, cols, (top, ss), &c, shift, &Some);
        let l = lanes(t);
        assert_eq!(done, cols - cols % l, "{t:?} cols {cols}");
        for (j, g) in got.iter().enumerate() {
            let want = (j < done).then(|| {
                c.iter().enumerate().fold(0i32, |a, (k, &c)| {
                    a.wrapping_add(i32::from(c).wrapping_mul(x(top[k * ss + j], shift)))
                })
            });
            assert_eq!(*g, want, "{t:?} cols {cols} ss {ss} taps {taps} column {j}");
        }
    }

    fn h_case<A: Sealed>(r: &mut Rng, t: Tier, src: &[A], shift: bool) {
        let w = 1 + r.below(40);
        let n = 1 + r.below(40);
        let len = w + r.below(60);
        let off = r.below(4);
        let Some(s) = src.get(off..off + len) else {
            return;
        };
        let mut left: Vec<usize> = (0..n).map(|_| r.below(len - w + 1)).collect();
        left.sort_unstable();
        let taps = Taps {
            width: w,
            left,
            coef: coefs(r, n * w),
        };
        let mut got = vec![None; n + r.below(3)];
        let done = h_row(t, &mut got, s, &taps, shift, &Some);
        let step = w.next_multiple_of(lanes(t));
        let fits = |i: usize| i * w + step <= taps.coef.len() && taps.left[i] + step <= len;
        assert_eq!(done, (0..n).find(|&i| !fits(i)).unwrap_or(n), "{t:?} w {w}");
        for (i, g) in got.iter().enumerate() {
            let want = (i < done).then(|| {
                let c = &taps.coef[i * w..(i + 1) * w];
                c.iter().enumerate().fold(0i32, |a, (k, &c)| {
                    a.wrapping_add(i32::from(c).wrapping_mul(x(s[taps.left[i] + k], shift)))
                })
            });
            assert_eq!(*g, want, "{t:?} w {w} n {n} output {i}");
        }
    }

    /// Every pass of every tier the host has equals the scalar sum, bit for bit, over random
    /// widths 1 to 70, tap counts 1 to 40, strides, unaligned starts and tap positions, with
    /// random, all-0, all-max and mixed-extreme samples and taps over the whole `i16` range:
    /// `u8`, `u16` with the depth-8 load (values above 255 included) and `u16` as it is (depth
    /// 10 and the intermediate, every value). Outputs past the count returned are untouched.
    #[test]
    fn passes_match_scalar() {
        let mut r = Rng(0x9E37_79B9_7F4A_7C15);
        for t in tiers() {
            for _ in 0..3000 {
                let n = 2000;
                let b = samples(&mut r, n, |v| v as u8, u8::MAX, 0);
                let w = samples(&mut r, n, |v| v as u16, u16::MAX, 0);
                let ten = samples(&mut r, n, |v| (v % 1024) as u16, 1023, 0);
                v_case(&mut r, t, &b, true);
                h_case(&mut r, t, &b, true);
                for shift in [true, false] {
                    v_case(&mut r, t, &w, shift);
                    h_case(&mut r, t, &w, shift);
                }
                v_case(&mut r, t, &ten, false);
                h_case(&mut r, t, &ten, false);
            }
        }
    }
}
