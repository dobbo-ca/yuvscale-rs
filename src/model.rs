//! The f64 model (tests, and the gate's odd-size chroma leg through the `reference` feature): the
//! same geometry, f64 weights and pass order as the integer kernel, with no tap quantisation and
//! no rounding; each pass clamps to `[0, max]` as the kernel does. Alongside it, the bound the
//! integer result must stay within, computed from the actual taps: per pass
//! `gain * e_in + quant * x_max + 0.5`, where `gain` is the largest `sum |c| / 2^14` of a row,
//! `quant` the largest `sum |c / 2^14 - w|` of a row, and `0.5` the pass's rounding. Clamping is
//! 1-Lipschitz, so it never widens the gap.

use crate::taps::{Geom, Taps};
use crate::{Error, Filter, try_vec};
use std::sync::atomic::AtomicBool;

/// One axis: f64 weight rows at the table width, and the two bound terms.
struct Axis {
    width: usize,
    left: Vec<usize>,
    w: Vec<f64>,
    gain: f64,
    quant: f64,
}

fn axis(f: Filter, g: &Geom) -> Result<Axis, Error> {
    let width = g.span();
    let taps = Taps::new(f, g, width, &AtomicBool::new(false))?;
    let mut w = try_vec(taps.coef.len(), 0.0)?;
    for (i, row) in w.chunks_mut(width).enumerate() {
        // The same row, and so the same `left`, as the taps.
        g.row(f, i, row);
    }
    let (mut gain, mut quant) = (0.0f64, 0.0f64);
    for (c, w) in taps.coef.chunks(width).zip(w.chunks(width)) {
        let c = c.iter().map(|&c| f64::from(c) / 16384.0);
        gain = gain.max(c.clone().map(f64::abs).sum());
        quant = quant.max(c.zip(w).map(|(c, &w)| (c - w).abs()).sum());
    }
    Ok(Axis {
        width,
        left: taps.left,
        w,
        gain,
        quant,
    })
}

/// Weighted sum of `x` at `x[k * step]` for the taps of row `i`, clamped.
fn tap(a: &Axis, i: usize, x: &[f64], step: usize, max: f64) -> f64 {
    let w = a.w.chunks(a.width).nth(i).unwrap_or_default();
    let l = a.left.get(i).copied().unwrap_or(0);
    let s: f64 = w
        .iter()
        .zip(x.iter().skip(l.saturating_mul(step)).step_by(step))
        .map(|(&w, &x)| w * x)
        .sum();
    s.clamp(0.0, max)
}

/// The model of one plane, `src` (`sw x sh`, the loaded samples at the working scale) to
/// `dw x dh`, and the bound on `|integer - model|` at the working scale.
pub(crate) fn plane(
    f: Filter,
    [gx, gy]: [&Geom; 2],
    h_first: bool,
    src: &[f64],
    max: f64,
) -> Result<(Vec<f64>, f64), Error> {
    let (sw, sh, dw, dh) = (gx.n_s, gy.n_s, gx.n_d, gy.n_d);
    let mut x = src.to_vec();
    let mut e = 0.0;
    let mut x_max = src.iter().fold(0.0f64, |m, &v| m.max(v));
    let mut cols = sw;
    let mut rows = sh;
    let order = if h_first {
        [true, false]
    } else {
        [false, true]
    };
    for horizontal in order {
        let g = if horizontal { gx } else { gy };
        if g.skip {
            continue;
        }
        let a = axis(f, g)?;
        let (n, per) = if horizontal { (rows, dw) } else { (dh, cols) };
        let len = n.checked_mul(per).ok_or(Error::Invalid("size overflows"))?;
        let y: Vec<f64> = if horizontal {
            (0..len)
                .map(|n| {
                    let row = x.get((n / dw) * cols..).unwrap_or_default();
                    tap(&a, n % dw, row, 1, max)
                })
                .collect()
        } else {
            (0..len)
                .map(|n| {
                    tap(
                        &a,
                        n / cols,
                        x.get(n % cols..).unwrap_or_default(),
                        cols,
                        max,
                    )
                })
                .collect()
        };
        if horizontal {
            cols = dw;
        } else {
            rows = dh;
        }
        e = a.gain * e + a.quant * x_max + 0.5;
        x_max = max;
        x = y;
    }
    Ok((x, e))
}
