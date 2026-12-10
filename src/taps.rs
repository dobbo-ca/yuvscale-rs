//! Tap tables: zimg 3.0.5's `compute_filter` and `matrix_to_filter` (`resize/filter.cpp`), with
//! the sample-position maths of its `graphbuilder.cpp`. All in f64 with `+ - * /`, `floor`,
//! `ceil`, `round_ties_even` and the crate's `sin`, so the tables are the same on every target.

use crate::sin::sin;
use crate::{Error, Filter, cancelled, try_vec};
use std::f64::consts::PI;
use std::sync::atomic::AtomicBool;

/// Radius of both filters in source samples at a 1:1 scale.
const SUPPORT: f64 = 3.0;

impl Filter {
    /// The kernel `f(x)`, as zimg defines it.
    pub(crate) fn eval(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Filter::Lanczos3 => {
                if x < 3.0 {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
            Filter::Spline36 => {
                if x < 1.0 {
                    poly3(x, 1.0, -3.0 / 209.0, -453.0 / 209.0, 13.0 / 11.0)
                } else if x < 2.0 {
                    poly3(x - 1.0, 0.0, -156.0 / 209.0, 270.0 / 209.0, -6.0 / 11.0)
                } else if x < 3.0 {
                    poly3(x - 2.0, 0.0, 26.0 / 209.0, -45.0 / 209.0, 1.0 / 11.0)
                } else {
                    0.0
                }
            }
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        sin(x * PI) / (x * PI)
    }
}

/// `c0 + x (c1 + x (c2 + x c3))`, in that order.
fn poly3(x: f64, c0: f64, c1: f64, c2: f64, c3: f64) -> f64 {
    c0 + x * (c1 + x * (c2 + x * c3))
}

/// zimg's `round_halfup`: keeps `round(x - 1) == round(x) - 1`.
fn round_halfup(x: f64) -> f64 {
    if x < 0.0 {
        (x + 0.5).floor()
    } else {
        // 0.49999999999999994, the largest double below 0.5.
        (x + f64::from_bits(0x3FDF_FFFF_FFFF_FFFF)).floor()
    }
}

/// One axis of one plane: `n_s` source and `n_d` target samples, zimg's `shift` and `width`
/// (`subwidth`), and whether the axis is copied.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geom {
    pub n_s: usize,
    pub n_d: usize,
    pub shift: f64,
    pub width: f64,
    pub skip: bool,
}

impl Geom {
    /// From the active extents `a_s`, `a_d` and the active origins `o_s` (source siting) and
    /// `o_d` (target siting): zimg's `shift = o_s - o_d / r`. The axis is copied when the size,
    /// the extent and the position are all unchanged (`shift == 0`), as zimg's `resize.cpp` does.
    pub(crate) fn new(n_s: usize, n_d: usize, a_s: f64, a_d: f64, o_s: f64, o_d: f64) -> Geom {
        let r = a_d / a_s;
        let shift = o_s - o_d / r;
        Geom {
            n_s,
            n_d,
            shift,
            width: a_s * (n_d as f64 / a_d),
            skip: n_s == n_d && a_s == a_d && shift == 0.0,
        }
    }

    /// `n_d / width`, zimg's scale (also the pass-order input).
    pub(crate) fn scale(&self) -> f64 {
        self.n_d as f64 / self.width
    }

    /// `(scale, step, taps)`.
    fn params(&self) -> (f64, f64, usize) {
        let scale = self.scale();
        let step = scale.min(1.0);
        let taps = ((SUPPORT / step).ceil() as usize).saturating_mul(2).max(1);
        (scale, step, taps)
    }

    /// Output `i`'s position on the source grid and its first tap position.
    fn pos(&self, i: usize, scale: f64, taps: usize) -> (f64, f64) {
        let pos = (i as f64 + 0.5) / scale + self.shift;
        (pos, round_halfup(pos - taps as f64 / 2.0) + 0.5)
    }

    /// The source sample a tap at `x` reads: mirrored once, then clamped.
    fn index(&self, x: f64) -> usize {
        let n = self.n_s as f64;
        let r = if x < 0.0 {
            -x
        } else if x >= n {
            2.0 * n - x
        } else {
            x
        };
        // zimg's max-then-min; `clamp` would panic on a NaN bound.
        #[allow(clippy::manual_clamp)]
        let r = r.max(0.0).min(n.next_down());
        r.floor() as usize
    }

    /// The table width: the most source samples one output reads (at most `taps + 1` and `n_s`).
    pub(crate) fn span(&self) -> usize {
        let (scale, _, taps) = self.params();
        (0..self.n_d)
            .map(|i| {
                let (_, begin) = self.pos(i, scale, taps);
                let (lo, hi) = (0..taps).fold((usize::MAX, 0), |(lo, hi), j| {
                    let k = self.index(begin + j as f64);
                    (lo.min(k), hi.max(k))
                });
                hi.saturating_sub(lo) + 1
            })
            .max()
            .unwrap_or(1)
    }

    /// The f64 weights of output `i` over `out.len()` (the table width) source samples, as zimg
    /// computes them: normalised by the sum before mirroring, mirrored samples added in tap order.
    /// Returns the first source sample, moved left so the row fits the source.
    pub(crate) fn row(&self, f: Filter, i: usize, out: &mut [f64]) -> usize {
        let (scale, step, taps) = self.params();
        let (pos, begin) = self.pos(i, scale, taps);
        let mut total = 0.0;
        for j in 0..taps {
            total += f.eval((begin + j as f64 - pos) * step);
        }
        let lo = (0..taps)
            .map(|j| self.index(begin + j as f64))
            .min()
            .unwrap_or(0);
        let left = lo.min(self.n_s.saturating_sub(out.len()));
        out.fill(0.0);
        for j in 0..taps {
            let x = begin + j as f64;
            if let Some(w) = out.get_mut(self.index(x).wrapping_sub(left)) {
                *w += f.eval((x - pos) * step) / total;
            }
        }
        left
    }
}

/// Q14 taps of one axis: `n_d` rows of `width` taps, row `i` starting at source sample `left[i]`.
#[derive(Debug)]
pub(crate) struct Taps {
    pub width: usize,
    pub left: Vec<usize>,
    pub coef: Vec<i16>,
}

impl Taps {
    /// Bytes of a table of `n_d` rows of `width` taps.
    pub(crate) fn bytes(n_d: usize, width: usize) -> u64 {
        let row = (width as u64).saturating_mul(2).saturating_add(8);
        (n_d as u64).saturating_mul(row)
    }

    /// The table of `g` at width `width` (`g.span()`). Checks `cancel` before every row.
    pub(crate) fn new(
        f: Filter,
        g: &Geom,
        width: usize,
        cancel: &AtomicBool,
    ) -> Result<Taps, Error> {
        let len = g
            .n_d
            .checked_mul(width)
            .ok_or(Error::Invalid("size overflows"))?;
        let mut left = try_vec(g.n_d, 0usize)?;
        let mut coef = try_vec(len, 0i16)?;
        let mut w = try_vec(width, 0.0f64)?;
        for ((i, l), c) in left
            .iter_mut()
            .enumerate()
            .zip(coef.chunks_mut(width.max(1)))
        {
            cancelled(cancel)?;
            *l = g.row(f, i, &mut w);
            quantise(&w, c);
        }
        Ok(Taps { width, left, coef })
    }
}

/// zimg's error diffusion to Q14 `i16`, left to right, then `2^14 - sum` added to the first tap
/// whose `|c|` beats the running greatest (zimg 3.0.5 compares `|c|` with the signed value).
fn quantise(w: &[f64], out: &mut [i16]) {
    let mut err = 0.0;
    let mut sum = 0i32;
    let mut greatest = 0i32;
    let mut at = 0;
    for (j, (&w, c)) in w.iter().zip(out.iter_mut()).enumerate() {
        let t = w * 16384.0 - err;
        let q = t.round_ties_even() as i16;
        err = f64::from(q) - t;
        if i32::from(q).abs() > greatest {
            greatest = i32::from(q);
            at = j;
        }
        sum += i32::from(q);
        *c = q;
    }
    if let Some(c) = out.get_mut(at) {
        *c = c.wrapping_add((16384 - sum) as i16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom(n_s: usize, n_d: usize, shift: f64) -> Geom {
        Geom {
            n_s,
            n_d,
            shift,
            width: n_s as f64,
            skip: false,
        }
    }

    fn row(t: &Taps, i: usize) -> (usize, &[i16]) {
        (t.left[i], &t.coef[i * t.width..(i + 1) * t.width])
    }

    /// Kernel values worked out by hand from the definitions.
    #[test]
    fn kernel_values() {
        let l = Filter::Lanczos3;
        let s = Filter::Spline36;
        assert_eq!(l.eval(0.0), 1.0);
        assert_eq!(s.eval(0.0), 1.0);
        // sinc(1/2) sinc(1/6) = (2 / pi) (3 / pi)
        assert!((l.eval(0.5) - 6.0 / (PI * PI)).abs() < 1e-15);
        assert!((l.eval(-1.5) + 4.0 / (3.0 * PI * PI)).abs() < 1e-15);
        assert!((l.eval(2.5) - 6.0 / (25.0 * PI * PI)).abs() < 1e-15);
        assert!(l.eval(1.0).abs() < 1e-16 && l.eval(2.0).abs() < 1e-16);
        assert_eq!(l.eval(3.0), 0.0);
        assert!((s.eval(0.5) - 91.0 / 152.0).abs() < 1e-15);
        assert!((s.eval(1.5) + 9.0 / 76.0).abs() < 1e-15);
        assert!((s.eval(-2.5) - 3.0 / 152.0).abs() < 1e-15);
        assert_eq!(s.eval(1.0), 0.0);
        assert_eq!(s.eval(2.0), 0.0);
        assert_eq!(s.eval(3.0), 0.0);
    }

    /// A 1:1 scale with a half-sample shift puts the taps at +-0.5, +-1.5, +-2.5. The normalised
    /// weights are then spline36 (3, -18, 91, 91, -18, 3) / 152 and Lanczos-3
    /// (9, -50, 225, 225, -50, 9) / 368; the diffusion of `w * 16384` is worked out by hand
    /// (no step lands near a tie). Row 0 mirrors -1.5 and -0.5 onto samples 1 and 0.
    #[test]
    fn hand_computed_rows() {
        let flag = AtomicBool::new(false);
        let g = geom(32, 32, 0.5);
        assert_eq!(g.span(), 6);
        let s = Taps::new(Filter::Spline36, &g, 6, &flag).unwrap();
        assert_eq!(row(&s, 10), (8, &[323, -1940, 9809, 9809, -1940, 323][..]));
        assert_eq!(row(&s, 0), (0, &[7869, 10132, -1940, 323, 0, 0][..]));
        let l = Taps::new(Filter::Lanczos3, &g, 6, &flag).unwrap();
        assert_eq!(
            row(&l, 10),
            (8, &[401, -2226, 10017, 10017, -2226, 401][..])
        );
        assert_eq!(row(&l, 0), (0, &[7791, 10418, -2226, 401, 0, 0][..]));
        // The last row reads samples 29 to 31 (32.5 and up mirror back), moved left to fit.
        assert_eq!(row(&l, 31).0, 26);
    }

    /// Luma and chroma geometry of a luma size pair: chroma kept at left (0.25 to 0.25), centre
    /// to left (0 to 0.25) and bottom to centre (-0.25 to 0, a vertical conversion to left).
    fn geoms(s: usize, d: usize) -> [Geom; 4] {
        let chroma = |o_s: f64, o_d: f64| {
            Geom::new(
                s.div_ceil(2),
                d.div_ceil(2),
                s as f64 * 0.5,
                d as f64 * 0.5,
                o_s,
                o_d,
            )
        };
        [
            Geom::new(s, d, s as f64, d as f64, 0.0, 0.0),
            chroma(0.25, 0.25),
            chroma(0.0, 0.25),
            chroma(-0.25, 0.0),
        ]
    }

    /// Every row sums to `2^14`, reads inside the source, has its largest `|c|` positive (ratios up
    /// to 32:1), and `sum |c| <= 2^15`, so `|acc| <= 2^30` for biased 16-bit samples. All pairs up to 64, and a
    /// spread of pairs up to 65536, kept and converted sitings. Prints the largest `sum |c|` seen.
    #[test]
    fn rows_sum_fit_and_bound() {
        let flag = AtomicBool::new(false);
        let mut pairs: Vec<(usize, usize)> = (1..=64)
            .flat_map(|s| (1..=s).map(move |d| (s, d)))
            .collect();
        let mut x = 0x2545_f491u32;
        for _ in 0..16 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let s = 65 + (x as usize % 65472);
            let d = 1 + (x as usize / 65536) % s;
            pairs.push((s, d));
        }
        pairs.extend([(65536, 1), (65536, 65535), (3840, 1920), (1081, 720)]);
        let mut most = 0i32;
        for (s, d) in pairs {
            for g in geoms(s, d) {
                if g.skip {
                    continue;
                }
                for f in [Filter::Lanczos3, Filter::Spline36] {
                    let w = g.span();
                    assert!(w <= g.n_s, "{s}->{d} {f:?}: width {w}");
                    let t = Taps::new(f, &g, w, &flag).unwrap();
                    for (&l, c) in t.left.iter().zip(t.coef.chunks(w)) {
                        assert!(l + w <= g.n_s, "{s}->{d} {f:?}");
                        let sum: i32 = c.iter().map(|&c| i32::from(c)).sum();
                        assert_eq!(sum, 16384, "{s}->{d} {f:?}");
                        let abs: i32 = c.iter().map(|&c| i32::from(c).abs()).sum();
                        assert!(abs <= 1 << 15, "{s}->{d} {f:?}: {abs}");
                        most = most.max(abs);
                        // Above 32:1 the clamped kernel tail can make an edge tap the largest
                        // and negative (about -285 per edge against a centre of 2^14 / ratio).
                        if g.n_s > 32 * g.n_d {
                            continue;
                        }
                        let big = c.iter().map(|&c| i32::from(c).abs()).max().unwrap_or(0);
                        let first = c.iter().find(|&&c| i32::from(c).abs() == big);
                        assert!(first.is_some_and(|&c| c > 0), "{s}->{d} {f:?}");
                    }
                }
            }
        }
        println!(
            "largest sum |c|: {most} ({:.3} x 2^14)",
            f64::from(most) / 16384.0
        );
    }
}
