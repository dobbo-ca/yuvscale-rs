//! The scalar two-pass kernel and the [`Scaler`] that holds its tap tables and intermediate plane.
//! The arithmetic is zimg 3.0.5's `resize_impl.cpp` C path; the pass order its `resize.cpp`.

use crate::parallel::{ThreadPool, pool_for};
use crate::sealed::Sealed;
use crate::simd::{self, Tier};
use crate::taps::{Geom, Taps};
use crate::{
    ChromaLoc, Error, Filter, Frame420, Frame420Mut, Limits, Sample, Spec, cancelled, try_vec,
};
use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, PoisonError};

/// zimg's `resize_h_first`, with `xs`, `ys` the per-axis scales (`n_d / width`).
fn h_first(xs: f64, ys: f64) -> bool {
    let h = xs.max(1.0) * 2.0 + xs * ys.max(1.0);
    let v = ys.max(1.0) + ys * xs.max(1.0) * 2.0;
    h < v
}

/// Horizontal and vertical geometry of the luma plane (`chroma` false) or the chroma planes.
fn geoms(spec: &Spec, chroma: bool) -> [Geom; 2] {
    let ((sw, sh), (dw, dh)) = (spec.src, spec.dst);
    if chroma {
        let (sx, sy) = spec.chroma.origin();
        let (dx, dy) = spec.dst_chroma.origin();
        let axis = |s: usize, d: usize, o_s: f64, o_d: f64| {
            Geom::new(
                s.div_ceil(2),
                d.div_ceil(2),
                s as f64 * 0.5,
                d as f64 * 0.5,
                o_s,
                o_d,
            )
        };
        [axis(sw, dw, sx, dx), axis(sh, dh, sy, dy)]
    } else {
        let axis = |s: usize, d: usize| Geom::new(s, d, s as f64, d as f64, 0.0, 0.0);
        [axis(sw, dw), axis(sh, dh)]
    }
}

/// Samples of the intermediate plane of a plane whose axes both change, else 0.
fn tmp_len([gx, gy]: &[Geom; 2]) -> usize {
    if gx.skip || gy.skip {
        0
    } else if h_first(gx.scale(), gy.scale()) {
        gx.n_d.saturating_mul(gy.n_s)
    } else {
        gx.n_s.saturating_mul(gy.n_d)
    }
}

/// One plane: the geometry and taps of each axis (`None`: copied) and the pass order.
#[derive(Debug)]
struct Plane {
    gx: Geom,
    gy: Geom,
    h: Option<Taps>,
    v: Option<Taps>,
    h_first: bool,
}

/// How a pass reads and writes: the load (biased by `-32768`), the store of a result already
/// clamped to `[0, max]`, the working maximum, the SIMD tier, and whether a `u16` load is the
/// depth-8 one (`min(v, 255) << 8`; the tier's loaders need it, the scalar `load` has it).
struct Io<L, W> {
    load: L,
    store: W,
    max: i32,
    tier: Tier,
    shift: bool,
}

/// `((acc + 8192) >> 14) + 32768`, clamped to `[0, max]`.
// `#[inline]` here and on the SIMD helpers: the passes are built in the caller's crate, and
// without LTO these small fns are otherwise real calls, once per output sample.
#[inline]
fn finish(acc: i32, max: i32) -> u16 {
    ((acc.wrapping_add(8192) >> 14) + 32768).clamp(0, max) as u16
}

/// The cancel flag, the thread cap (at least 1) and the caller's pool of one call.
#[derive(Clone, Copy)]
struct Ctx<'a> {
    cancel: &'a AtomicBool,
    threads: usize,
    pool: &'a Option<ThreadPool>,
}

/// A band of a pass has at least this many multiply-adds: about 260 us scalar and 40 us on AVX2,
/// above the cost of handing a band to a pool worker. Tests and fuzzing use 64, so small frames
/// split too.
const MIN_BAND_WORK: usize = if cfg!(any(test, fuzzing)) {
    64
} else {
    1 << 18
};

// Pool tasks started by calls made on this thread, for the tests.
#[cfg(test)]
thread_local! {
    static SPAWNED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Runs `f(first, n, band)` over the `rows` rows of `dst` (stride `ds`), each band `n` whole
/// rows from row `first`, on up to `ctx.threads` threads: the calling one and workers of the
/// pool (the caller's, else the shared one), each taking the next band until none is left. A
/// row's bytes never depend on the band or thread that wrote it. One thread, or too little work
/// (`row_work` multiply-adds a row) for two bands, runs `f` once on the calling thread and
/// touches no pool. The error is the calling thread's, else the first worker's.
fn bands<B: Send>(
    (dst, ds): (&mut [B], usize),
    rows: usize,
    row_work: usize,
    ctx: Ctx<'_>,
    f: impl Fn(usize, usize, &mut [B]) -> Result<(), Error> + Sync,
) -> Result<(), Error> {
    let most = (rows.saturating_mul(row_work) / MIN_BAND_WORK).min(rows);
    let threads = ctx.threads.min(most);
    if threads <= 1 {
        return f(0, rows, dst);
    }
    let Some(pool) = pool_for(ctx.pool, threads) else {
        return f(0, rows, dst);
    };
    let threads = threads.min(pool.threads().saturating_add(1));
    // About four bands a thread, so a thread that starts late does not hold the pass up.
    let per = rows.div_ceil(most.min(threads.saturating_mul(4)));
    let next = Mutex::new((0, dst));
    let work = || -> Result<(), Error> {
        loop {
            let (first, n, band) = {
                let mut g = next.lock().unwrap_or_else(PoisonError::into_inner);
                let (y, rest) = &mut *g;
                if *y >= rows {
                    return Ok(());
                }
                let n = per.min(rows - *y);
                let all = std::mem::take(rest);
                let (band, tail) = all.split_at_mut(n.saturating_mul(ds).min(all.len()));
                *rest = tail;
                let first = *y;
                *y += n;
                (first, n, band)
            };
            f(first, n, band)?;
        }
    };
    let work = &work;
    let mut res: Vec<Result<(), Error>> = vec![Ok(()); threads];
    pool.run(&mut res, work);
    #[cfg(test)]
    SPAWNED.with(|c| c.set(c.get() + threads - 1));
    res.into_iter().collect()
}

/// The horizontal pass over `rows` rows, in bands. Checks `cancel` before every row. The SIMD
/// tier does the outputs it can; the scalar code does the rest.
fn h_pass<A: Sealed, B: Send>(
    t: &Taps,
    (src, ss): (&[A], usize),
    (dst, ds): (&mut [B], usize),
    rows: usize,
    io: &Io<impl Fn(A) -> i32 + Sync, impl Fn(u16) -> B + Sync>,
    ctx: Ctx<'_>,
) -> Result<(), Error> {
    let fin = |acc| (io.store)(finish(acc, io.max));
    let work = t.left.len().saturating_mul(t.width);
    bands((dst, ds), rows, work, ctx, |first, n, dst| {
        let src = src.get(first.saturating_mul(ss)..).unwrap_or_default();
        for (y, (s, d)) in src.chunks(ss).zip(dst.chunks_mut(ds)).take(n).enumerate() {
            cancelled(ctx.cancel)?;
            let rest = src.get(y * ss..).unwrap_or_default();
            let done = simd::h_row(io.tier, d, rest, t, io.shift, &fin);
            let outs = d.iter_mut().zip(&t.left).zip(t.coef.chunks(t.width));
            for ((o, &l), c) in outs.skip(done) {
                let acc = c.iter().zip(s.iter().skip(l)).fold(0i32, |a, (&c, &x)| {
                    a.wrapping_add(i32::from(c).wrapping_mul((io.load)(x)))
                });
                *o = fin(acc);
            }
        }
        Ok(())
    })
}

/// The vertical pass over `cols` columns, in bands of output rows. Checks `cancel` before every
/// output row. The SIMD tier does the columns it can; the scalar code does the rest.
fn v_pass<A: Sealed, B: Send>(
    t: &Taps,
    (src, ss): (&[A], usize),
    (dst, ds): (&mut [B], usize),
    cols: usize,
    io: &Io<impl Fn(A) -> i32 + Sync, impl Fn(u16) -> B + Sync>,
    ctx: Ctx<'_>,
) -> Result<(), Error> {
    let fin = |acc| (io.store)(finish(acc, io.max));
    let work = cols.saturating_mul(t.width);
    bands((dst, ds), t.left.len(), work, ctx, |first, _, dst| {
        let left = t.left.get(first..).unwrap_or_default();
        let coef = t
            .coef
            .get(first.saturating_mul(t.width)..)
            .unwrap_or_default();
        for ((d, &l), c) in dst.chunks_mut(ds).zip(left).zip(coef.chunks(t.width)) {
            cancelled(ctx.cancel)?;
            let top = src.get(l.saturating_mul(ss)..).unwrap_or_default();
            let done = simd::v_row(io.tier, d, cols, (top, ss), c, io.shift, &fin);
            // The columns left, 16 at a time, one source row per tap, so the loop vectorizes. The
            // sums wrap, so the order of their terms does not matter.
            let end = cols.min(d.len());
            let (blocks, tail) = d
                .get_mut(done..end)
                .unwrap_or_default()
                .as_chunks_mut::<16>();
            let mut j = done;
            for block in blocks {
                let mut acc = [0i32; 16];
                for (&c, row) in c.iter().zip(top.get(j..).unwrap_or_default().chunks(ss)) {
                    for (a, &x) in acc.iter_mut().zip(row) {
                        *a = a.wrapping_add(i32::from(c).wrapping_mul((io.load)(x)));
                    }
                }
                for (o, a) in block.iter_mut().zip(acc) {
                    *o = fin(a);
                }
                j += 16;
            }
            for (j, o) in (j..).zip(tail) {
                let acc = c
                    .iter()
                    .zip(top.iter().skip(j).step_by(ss))
                    .fold(0i32, |a, (&c, &x)| {
                        a.wrapping_add(i32::from(c).wrapping_mul((io.load)(x)))
                    });
                *o = fin(acc);
            }
        }
        Ok(())
    })
}

/// Copies a `w x h` plane. Checks `cancel` before every row.
fn copy<S: Copy>(
    (src, ss): (&[S], usize),
    (dst, ds): (&mut [S], usize),
    (w, h): (usize, usize),
    cancel: &AtomicBool,
) -> Result<(), Error> {
    for (s, d) in src.chunks(ss).zip(dst.chunks_mut(ds)).take(h) {
        cancelled(cancel)?;
        for (o, &i) in d.iter_mut().zip(s).take(w) {
            *o = i;
        }
    }
    Ok(())
}

impl Plane {
    fn new(f: Filter, g: [Geom; 2], w: [usize; 2], cancel: &AtomicBool) -> Result<Plane, Error> {
        let taps = |i: usize| {
            if g[i].skip {
                Ok(None)
            } else {
                Taps::new(f, &g[i], w[i], cancel).map(Some)
            }
        };
        Ok(Plane {
            gx: g[0],
            gy: g[1],
            h: taps(0)?,
            v: taps(1)?,
            h_first: h_first(g[0].scale(), g[1].scale()),
        })
    }

    fn held(&self) -> u64 {
        [&self.h, &self.v]
            .into_iter()
            .flatten()
            .map(|t| t.left.capacity() as u64 * 8 + t.coef.capacity() as u64 * 2)
            .sum()
    }

    /// Scales one plane (validated by the caller) through `tmp` when both axes change.
    fn run<S: Sample>(
        &self,
        src: (&[S], usize),
        dst: (&mut [S], usize),
        depth: u32,
        tmp: &mut [u16],
        ctx: Ctx<'_>,
        tier: Tier,
    ) -> Result<(), Error> {
        let max = if depth == 8 { 65535 } else { 1023 };
        let load = |v: S| v.load(depth) - 32768;
        let store = |y: u16| S::store(y, depth);
        let shift = depth == 8;
        let first = Io {
            load,
            store: |y: u16| y,
            max,
            tier,
            shift,
        };
        let last = Io {
            load: |v: u16| i32::from(v) - 32768,
            store,
            max,
            tier,
            shift: false,
        };
        let only = Io {
            load,
            store,
            max,
            tier,
            shift,
        };
        let (sw, sh, dw, dh) = (self.gx.n_s, self.gy.n_s, self.gx.n_d, self.gy.n_d);
        match (&self.h, &self.v) {
            (None, None) => copy(src, dst, (sw, sh), ctx.cancel),
            (Some(h), None) => h_pass(h, src, dst, sh, &only, ctx),
            (None, Some(v)) => v_pass(v, src, dst, sw, &only, ctx),
            (Some(h), Some(v)) if self.h_first => {
                h_pass(h, src, (&mut *tmp, dw), sh, &first, ctx)?;
                v_pass(v, (&*tmp, dw), dst, dw, &last, ctx)
            }
            (Some(h), Some(v)) => {
                v_pass(v, src, (&mut *tmp, sw), sw, &first, ctx)?;
                h_pass(h, (&*tmp, sw), dst, dh, &last, ctx)
            }
        }
    }
}

/// Sizes, depth, downscale and the pixel limit.
fn check(spec: &Spec, limits: &Limits) -> Result<(), Error> {
    let ((sw, sh), (dw, dh)) = (spec.src, spec.dst);
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Err(Error::Invalid("zero size"));
    }
    if !matches!(spec.depth, 8 | 10) {
        return Err(Error::Invalid("depth must be 8 or 10"));
    }
    if dw > sw || dh > sh {
        return Err(Error::Upscale);
    }
    let got = (sw as u64)
        .checked_mul(sh as u64)
        .ok_or(Error::Invalid("size overflows"))?;
    if got > limits.max_pixels {
        return Err(Error::PixelLimit {
            got,
            max: limits.max_pixels,
        });
    }
    Ok(())
}

/// Each plane's stride and buffer length for a `w x h` frame.
fn check_planes(strides: [usize; 3], lens: [usize; 3], w: usize, h: usize) -> Result<(), Error> {
    for (i, (&stride, &len)) in strides.iter().zip(&lens).enumerate() {
        let (pw, ph) = if i == 0 {
            (w, h)
        } else {
            (w.div_ceil(2), h.div_ceil(2))
        };
        if stride < pw {
            return Err(Error::Invalid("stride below the plane width"));
        }
        let need = stride
            .checked_mul(ph.saturating_sub(1))
            .and_then(|n| n.checked_add(pw))
            .ok_or(Error::Invalid("size overflows"))?;
        if len < need {
            return Err(Error::Invalid("plane buffer too short"));
        }
    }
    Ok(())
}

/// A downscaler for one [`Spec`]: the tap tables of every plane and axis, the pass order and the
/// intermediate plane, built once and reused for every frame. Per frame at one thread it
/// allocates nothing (the first frame of the process reads `YUVSCALE_SIMD` once); more threads
/// allocate only the tasks handed to the pool (and the shared pool, on its first use).
#[derive(Debug)]
pub struct Scaler {
    spec: Spec,
    luma: Plane,
    chroma: Plane,
    tmp: Vec<u16>,
}

impl Scaler {
    /// Builds the taps of `spec`. Checks the sizes and depth, then the limits, and refuses a need
    /// over `max_alloc` before allocating anything; checks `cancel` before every tap row.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a zero size or a depth other than 8 or 10, [`Error::Upscale`],
    /// [`Error::PixelLimit`], [`Error::AllocLimit`], [`Error::OutOfMemory`],
    /// [`Error::Cancelled`].
    pub fn new(spec: &Spec, limits: &Limits, cancel: &AtomicBool) -> Result<Scaler, Error> {
        check(spec, limits)?;
        let gs = [geoms(spec, false), geoms(spec, true)];
        let ws = gs.map(|g| g.map(|g| if g.skip { 0 } else { g.span() }));
        let mut need = 0u64;
        let mut row = 0;
        for (g, w) in gs.iter().zip(&ws) {
            for (g, &w) in g.iter().zip(w) {
                if !g.skip {
                    need = need.saturating_add(Taps::bytes(g.n_d, w));
                    row = row.max(w);
                }
            }
        }
        let tmp = tmp_len(&gs[0]).max(tmp_len(&gs[1]));
        need = need
            .saturating_add((tmp as u64).saturating_mul(2))
            .saturating_add((row as u64).saturating_mul(8));
        let max = limits.max_alloc as u64;
        if need > max {
            return Err(Error::AllocLimit { got: need, max });
        }
        let [lg, cg] = gs;
        let [lw, cw] = ws;
        let luma = Plane::new(spec.filter, lg, lw, cancel)?;
        let chroma = Plane::new(spec.filter, cg, cw, cancel)?;
        Ok(Scaler {
            spec: *spec,
            luma,
            chroma,
            tmp: try_vec(tmp, 0)?,
        })
    }

    /// Bytes this scaler keeps: the tap tables and the intermediate plane, at their capacity.
    fn held(&self) -> u64 {
        self.luma.held() + self.chroma.held() + self.tmp.capacity() as u64 * 2
    }

    /// Scales `src` into `dst`. Checks the frames against the spec (sizes, `u8` only at depth 8,
    /// strides, buffer lengths) and the limits (`max_pixels`, and `max_alloc` against what the
    /// scaler keeps) before writing anything; checks `cancel` before every output row of every
    /// pass, on every thread. Each pass splits its output rows into bands on up to
    /// `limits.max_threads` threads (`docs/threading.md`); the bytes do not depend on it. Only
    /// the plane samples of `dst` are written, never its row padding.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`], [`Error::PixelLimit`], [`Error::AllocLimit`], [`Error::Cancelled`]
    /// (`dst` may then be partly written).
    pub fn scale<S: Sample>(
        &mut self,
        dst: &mut Frame420Mut<'_, S>,
        src: &Frame420<'_, S>,
        limits: &Limits,
        cancel: &AtomicBool,
    ) -> Result<(), Error> {
        let spec = self.spec;
        if spec.depth > S::MAX_DEPTH {
            return Err(Error::Invalid("u8 samples need depth 8"));
        }
        if (src.w, src.h) != spec.src || (dst.w, dst.h) != spec.dst {
            return Err(Error::Invalid("frame size does not match the spec"));
        }
        check_planes(src.strides, src.planes.map(<[S]>::len), src.w, src.h)?;
        check_planes(
            dst.strides,
            dst.planes.each_ref().map(|p| p.len()),
            dst.w,
            dst.h,
        )?;
        check(&spec, limits)?;
        let held = self.held();
        let max = limits.max_alloc as u64;
        if held > max {
            return Err(Error::AllocLimit { got: held, max });
        }
        let Scaler {
            luma, chroma, tmp, ..
        } = self;
        let tier = simd::active();
        // The cancel test hook counts checks on the calling thread, so an armed call runs there.
        #[cfg(test)]
        let threads = if crate::CANCEL_AT.with(std::cell::Cell::get) != 0 {
            1
        } else {
            limits.max_threads
        };
        #[cfg(not(test))]
        let threads = limits.max_threads;
        let ctx = Ctx {
            cancel,
            threads: threads.max(1),
            pool: &limits.pool,
        };
        let planes = src.planes.iter().zip(src.strides);
        let targets = dst.planes.iter_mut().zip(dst.strides);
        for (i, ((s, ss), (d, ds))) in planes.zip(targets).enumerate() {
            let p = if i == 0 { &*luma } else { &*chroma };
            p.run(
                (*s, ss),
                (&mut **d, ds),
                spec.depth,
                tmp.as_mut_slice(),
                ctx,
                tier,
            )?;
        }
        Ok(())
    }
}

/// Scales `src` into `dst` once: [`Scaler::new`] for their sizes, then [`Scaler::scale`].
///
/// # Errors
///
/// As [`Scaler::new`] and [`Scaler::scale`].
pub fn scale<S: Sample>(
    dst: &mut Frame420Mut<'_, S>,
    src: &Frame420<'_, S>,
    depth: u32,
    filter: Filter,
    chroma: ChromaLoc,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    let spec = Spec {
        src: (src.w, src.h),
        dst: (dst.w, dst.h),
        depth,
        filter,
        chroma,
        dst_chroma: chroma,
    };
    Scaler::new(&spec, limits, cancel)?.scale(dst, src, limits, cancel)
}

/// The f64 model of `spec` (feature `reference`; for the gate's odd-size chroma leg, not a
/// stable API): the geometry and pass order of [`Scaler`], f64 weights, no rounding between
/// passes, each output rounded once (half to even) at the working depth and stored as a sample.
/// Checks the spec and the frames as [`Scaler::new`] and [`Scaler::scale`] do, with the default
/// [`Limits`], and allocates freely.
///
/// # Errors
///
/// As [`Scaler::new`] and [`Scaler::scale`], without `Cancelled`.
#[cfg(feature = "reference")]
#[doc(hidden)]
pub fn reference<S: Sample>(
    spec: &Spec,
    dst: &mut Frame420Mut<'_, S>,
    src: &Frame420<'_, S>,
) -> Result<(), Error> {
    if spec.depth > S::MAX_DEPTH {
        return Err(Error::Invalid("u8 samples need depth 8"));
    }
    check(spec, &Limits::default())?;
    if (src.w, src.h) != spec.src || (dst.w, dst.h) != spec.dst {
        return Err(Error::Invalid("frame size does not match the spec"));
    }
    check_planes(src.strides, src.planes.map(<[S]>::len), src.w, src.h)?;
    check_planes(
        dst.strides,
        dst.planes.each_ref().map(|p| p.len()),
        dst.w,
        dst.h,
    )?;
    let max = if spec.depth == 8 { 65535.0 } else { 1023.0 };
    let planes = src.planes.iter().zip(src.strides);
    let targets = dst.planes.iter_mut().zip(dst.strides);
    for (i, ((s, ss), (d, ds))) in planes.zip(targets).enumerate() {
        let [gx, gy] = geoms(spec, i > 0);
        let x: Vec<f64> = s
            .chunks(ss)
            .take(gy.n_s)
            .flat_map(|r| r.iter().take(gx.n_s))
            .map(|&v| f64::from(v.load(spec.depth)))
            .collect();
        let order = h_first(gx.scale(), gy.scale());
        let (m, _) = crate::model::plane(spec.filter, [&gx, &gy], order, &x, max)?;
        for (row, m) in d.chunks_mut(ds).zip(m.chunks(gx.n_d)) {
            for (o, &v) in row.iter_mut().zip(m) {
                *o = S::store(v.round_ties_even().clamp(0.0, max) as u16, spec.depth);
            }
        }
    }
    Ok(())
}

/// Fuzz hook (`--cfg fuzzing` only): builds the taps of every axis of `spec` (luma, and chroma
/// with its source and target sitings) that is not copied, and checks each row: its width fits
/// the source, it reads inside the source, it sums to `2^14`, and `sum |c| <= 2^15`. Not for
/// callers.
///
/// # Errors
///
/// The first row that breaks a rule, described.
#[cfg(fuzzing)]
#[doc(hidden)]
pub fn fuzz_taps(spec: &Spec) -> Result<(), String> {
    let off = AtomicBool::new(false);
    for g in geoms(spec, false).into_iter().chain(geoms(spec, true)) {
        if g.skip {
            continue;
        }
        let w = g.span();
        if w > g.n_s {
            return Err(format!("{g:?}: width {w}"));
        }
        let t = Taps::new(spec.filter, &g, w, &off).map_err(|e| format!("{g:?}: {e}"))?;
        for (i, (&l, c)) in t.left.iter().zip(t.coef.chunks(w)).enumerate() {
            let sum: i32 = c.iter().map(|&c| i32::from(c)).sum();
            let abs: i32 = c.iter().map(|&c| i32::from(c).abs()).sum();
            if l + w > g.n_s || sum != 16384 || abs > 1 << 15 {
                return Err(format!("{g:?} row {i}: left {l}, sum {sum}, sum |c| {abs}"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CANCEL_AT;

    const FILTERS: [Filter; 2] = [Filter::Lanczos3, Filter::Spline36];

    struct Rng(u32);

    impl Rng {
        fn step(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
    }

    /// Owned planes with `pad` samples of padding per row.
    struct Img<S> {
        p: [Vec<S>; 3],
        strides: [usize; 3],
        w: usize,
        h: usize,
    }

    fn dims(w: usize, h: usize, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (w, h)
        } else {
            (w.div_ceil(2), h.div_ceil(2))
        }
    }

    impl<S: Sample + PartialEq + std::fmt::Debug> Img<S> {
        /// `f(plane, x, y)` for every sample, padding included.
        fn new(
            w: usize,
            h: usize,
            pad: usize,
            mut f: impl FnMut(usize, usize, usize) -> S,
        ) -> Self {
            let mut strides = [0; 3];
            let p = std::array::from_fn(|i| {
                let (pw, ph) = dims(w, h, i);
                strides[i] = pw + pad;
                (0..ph)
                    .flat_map(|y| (0..pw + pad).map(move |x| (x, y)))
                    .map(|(x, y)| f(i, x, y))
                    .collect()
            });
            Img { p, strides, w, h }
        }

        fn at(&self, plane: usize, x: usize, y: usize) -> S {
            self.p[plane][y * self.strides[plane] + x]
        }

        fn frame(&self) -> Frame420<'_, S> {
            Frame420 {
                planes: [&self.p[0][..], &self.p[1][..], &self.p[2][..]],
                strides: self.strides,
                w: self.w,
                h: self.h,
            }
        }

        fn frame_mut(&mut self) -> Frame420Mut<'_, S> {
            let [a, b, c] = &mut self.p;
            Frame420Mut {
                planes: [&mut a[..], &mut b[..], &mut c[..]],
                strides: self.strides,
                w: self.w,
                h: self.h,
            }
        }

        /// Every plane sample (not the padding) of the given plane.
        fn samples(&self, plane: usize) -> Vec<S> {
            let (pw, ph) = dims(self.w, self.h, plane);
            (0..ph)
                .flat_map(|y| (0..pw).map(move |x| (x, y)))
                .map(|(x, y)| self.at(plane, x, y))
                .collect()
        }
    }

    fn spec(src: (usize, usize), dst: (usize, usize), depth: u32, filter: Filter) -> Spec {
        Spec {
            src,
            dst,
            depth,
            filter,
            chroma: ChromaLoc::Left,
            dst_chroma: ChromaLoc::Left,
        }
    }

    fn run<S>(dst: &mut Img<S>, src: &Img<S>, depth: u32, f: Filter) -> Result<(), Error>
    where
        S: Sample + PartialEq + std::fmt::Debug,
    {
        scale(
            &mut dst.frame_mut(),
            &src.frame(),
            depth,
            f,
            ChromaLoc::Left,
            &Limits::default(),
            &AtomicBool::new(false),
        )
    }

    const SIZES: [((usize, usize), (usize, usize)); 7] = [
        ((64, 36), (32, 18)),
        ((64, 36), (43, 25)),
        ((33, 17), (32, 16)),
        ((50, 50), (50, 7)),
        ((50, 50), (9, 50)),
        ((9, 31), (1, 1)),
        ((7, 5), (6, 5)),
    ];

    /// The taps of every output sum to `2^14`, so a constant plane stays exactly constant (at
    /// depth 8 `u16` above 255 loads as 255, at depth 10 a value above 1023 clamps to 1023).
    #[test]
    fn constant_planes_stay_constant() {
        for (s, d) in SIZES {
            for f in FILTERS {
                for v in [0u8, 1, 100, 254, 255] {
                    let src = Img::new(s.0, s.1, 3, |_, _, _| v);
                    let mut dst = Img::new(d.0, d.1, 1, |_, _, _| 7u8);
                    run(&mut dst, &src, 8, f).unwrap();
                    for p in 0..3 {
                        assert!(
                            dst.samples(p).iter().all(|&o| o == v),
                            "{s:?}->{d:?} {f:?} {v}"
                        );
                    }
                }
                for (depth, v, want) in [
                    (8, 0u16, 0u16),
                    (8, 200, 200),
                    (8, 255, 255),
                    (8, 300, 255),
                    (8, u16::MAX, 255),
                    (10, 0, 0),
                    (10, 1, 1),
                    (10, 512, 512),
                    (10, 1023, 1023),
                    (10, 2000, 1023),
                ] {
                    let src = Img::new(s.0, s.1, 0, |_, _, _| v);
                    let mut dst = Img::new(d.0, d.1, 2, |_, _, _| 7u16);
                    run(&mut dst, &src, depth, f).unwrap();
                    for p in 0..3 {
                        assert!(
                            dst.samples(p).iter().all(|&o| o == want),
                            "{s:?}->{d:?} {f:?} depth {depth} {v}"
                        );
                    }
                }
            }
        }
    }

    /// Target = source copies every plane sample byte for byte, out-of-range `u16` included, and
    /// leaves the target's padding alone.
    #[test]
    fn identity_is_exact() {
        let mut r = Rng(12345);
        for (w, h) in [(1, 1), (7, 5), (64, 36), (33, 18)] {
            let src = Img::new(w, h, 3, |_, _, _| r.step() as u8);
            let mut dst = Img::new(w, h, 2, |_, _, _| 7u8);
            run(&mut dst, &src, 8, Filter::Lanczos3).unwrap();
            for (p, plane) in dst.p.iter().enumerate() {
                assert_eq!(dst.samples(p), src.samples(p), "{w}x{h}");
                let (pw, _) = dims(w, h, p);
                let pad_ok = |(i, &v): (usize, &u8)| i % (pw + 2) < pw || v == 7;
                assert!(plane.iter().enumerate().all(pad_ok), "{w}x{h} padding");
            }
            for depth in [8, 10] {
                let src = Img::new(w, h, 1, |_, _, _| r.step() as u16);
                let mut dst = Img::new(w, h, 0, |_, _, _| 7u16);
                run(&mut dst, &src, depth, Filter::Spline36).unwrap();
                for p in 0..3 {
                    assert_eq!(dst.samples(p), src.samples(p), "{w}x{h} depth {depth}");
                }
            }
        }
    }

    /// With one dimension equal, that axis is copied: each output row (column) equals the same
    /// row (column) scaled alone as a one-row (one-column) frame, where only the other axis runs.
    fn one_axis_equal<S: Sample + PartialEq + std::fmt::Debug>(
        depth: u32,
        mut sample: impl FnMut() -> S,
    ) {
        let (w, h) = (37, 21);
        let (cw, ch) = dims(w, h, 1);
        let src = Img::new(w, h, 0, |_, _, _| sample());
        for f in FILTERS {
            // Horizontal only.
            let dw = 20;
            let mut full = Img::new(dw, h, 0, |_, _, _| sample());
            run(&mut full, &src, depth, f).unwrap();
            for y in 0..h {
                let one = Img::new(w, 1, 0, |p, x, _| {
                    src.at(p, x, if p == 0 { y } else { y.min(ch - 1) })
                });
                let mut out = Img::new(dw, 1, 0, |_, _, _| sample());
                run(&mut out, &one, depth, f).unwrap();
                for p in 0..3 {
                    let (pw, ph) = dims(dw, h, p);
                    if p == 0 || y < ph {
                        let row: Vec<S> = (0..pw).map(|x| full.at(p, x, y)).collect();
                        assert_eq!(row, out.samples(p), "{f:?} row {y} plane {p}");
                    }
                }
            }
            // Vertical only.
            let dh = 9;
            let mut full = Img::new(w, dh, 0, |_, _, _| sample());
            run(&mut full, &src, depth, f).unwrap();
            for x in 0..w {
                let one = Img::new(1, h, 0, |p, _, y| {
                    src.at(p, if p == 0 { x } else { x.min(cw - 1) }, y)
                });
                let mut out = Img::new(1, dh, 0, |_, _, _| sample());
                run(&mut out, &one, depth, f).unwrap();
                for p in 0..3 {
                    let (pw, ph) = dims(w, dh, p);
                    if p == 0 || x < pw {
                        let col: Vec<S> = (0..ph).map(|y| full.at(p, x, y)).collect();
                        assert_eq!(col, out.samples(p), "{f:?} column {x} plane {p}");
                    }
                }
            }
        }
    }

    #[test]
    fn one_axis_equal_is_one_pass() {
        let mut r = Rng(777);
        one_axis_equal(8, || r.step() as u8);
        let mut r = Rng(778);
        one_axis_equal(10, || (r.step() % 1024) as u16);
    }

    const SITINGS: [ChromaLoc; 6] = [
        ChromaLoc::Left,
        ChromaLoc::Center,
        ChromaLoc::TopLeft,
        ChromaLoc::Top,
        ChromaLoc::BottomLeft,
        ChromaLoc::Bottom,
    ];

    /// Scales random `u16` samples (the extremes mixed in) from `s` to `d` with the sitings
    /// `cin` to `cout`, checks every output against the f64 model's bound and returns the
    /// scaler, the source and the target.
    fn check_model(
        r: &mut Rng,
        (s, d): ((usize, usize), (usize, usize)),
        f: Filter,
        depth: u32,
        (cin, cout): (ChromaLoc, ChromaLoc),
    ) -> (Scaler, Img<u16>, Img<u16>) {
        let top = if depth == 8 { 255 } else { 1023 };
        let src = Img::new(s.0, s.1, 1, |_, _, _| match r.step() % 8 {
            0 => 0u16,
            1 => top,
            _ => (r.step() % (top as u32 + 1)) as u16,
        });
        let mut dst = Img::new(d.0, d.1, 0, |_, _, _| 0u16);
        let sp = Spec {
            chroma: cin,
            dst_chroma: cout,
            ..spec(s, d, depth, f)
        };
        let off = AtomicBool::new(false);
        let mut sc = Scaler::new(&sp, &Limits::default(), &off).unwrap();
        sc.scale(&mut dst.frame_mut(), &src.frame(), &Limits::default(), &off)
            .unwrap();
        let max = if depth == 8 { 65535.0 } else { 1023.0 };
        for p in 0..3 {
            let pl = if p == 0 { &sc.luma } else { &sc.chroma };
            let x: Vec<f64> = src
                .samples(p)
                .iter()
                .map(|&v| f64::from(v.load(depth)))
                .collect();
            let (m, e) = crate::model::plane(f, [&pl.gx, &pl.gy], pl.h_first, &x, max).unwrap();
            let (div, e) = if depth == 8 {
                (256.0, e / 256.0 + 0.5)
            } else {
                (1.0, e)
            };
            let out = dst.samples(p);
            assert_eq!(out.len(), m.len());
            let mut worst = 0.0f64;
            for (&o, &m) in out.iter().zip(&m) {
                let m = (m / div).clamp(0.0, top.into());
                worst = worst.max((f64::from(o) - m).abs());
            }
            let case = format!("{s:?}->{d:?} {f:?} depth {depth} {cin:?}->{cout:?} plane {p}");
            assert!(worst <= e + 1e-9, "{case}: {worst} > {e}");
            println!("{case}: {worst:.3} <= {e:.3}");
        }
        (sc, src, dst)
    }

    /// Every output is within the bound of the f64 model (`model.rs`), for both filters, both
    /// depths, two-pass, one-pass and odd sizes, on random samples with the extremes mixed in.
    #[test]
    fn within_f64_model_bound() {
        let cases = [
            ((64, 48), (32, 24)),
            ((96, 54), (64, 36)),
            ((50, 40), (37, 13)),
            ((33, 17), (32, 16)),
            ((40, 30), (40, 12)),
            ((31, 31), (7, 30)),
            ((37, 21), (20, 21)),
        ];
        let mut r = Rng(99);
        for c in cases {
            for f in FILTERS {
                for depth in [8u32, 10] {
                    check_model(&mut r, c, f, depth, (ChromaLoc::Left, ChromaLoc::Left));
                }
            }
        }
    }

    /// Every source and target siting pair, kept or converted, on even, odd and one-axis-equal
    /// sizes, is within the f64 model's bound.
    #[test]
    fn every_siting_pair_within_f64_model_bound() {
        let cases = [
            ((64, 48), (40, 30)),
            ((33, 17), (32, 16)),
            ((40, 30), (40, 12)),
        ];
        let mut r = Rng(4242);
        for c in cases {
            for f in FILTERS {
                for depth in [8u32, 10] {
                    for cin in SITINGS {
                        for cout in SITINGS {
                            check_model(&mut r, c, f, depth, (cin, cout));
                        }
                    }
                }
            }
        }
    }

    /// At the same size, a kept siting copies every plane byte for byte. A changed siting copies
    /// luma byte for byte and resamples each chroma axis whose origin changes (`shift != 0`); an
    /// axis whose origin is unchanged is skipped. Chroma stays within the f64 model's bound.
    #[test]
    fn siting_change_at_identity() {
        let mut r = Rng(31337);
        for size in [(64, 36), (33, 17)] {
            for f in FILTERS {
                for depth in [8u32, 10] {
                    for cin in SITINGS {
                        for cout in SITINGS {
                            let (sc, src, dst) =
                                check_model(&mut r, (size, size), f, depth, (cin, cout));
                            assert!(sc.luma.h.is_none() && sc.luma.v.is_none());
                            assert_eq!(dst.samples(0), src.samples(0));
                            let ((ix, iy), (ox, oy)) = (cin.origin(), cout.origin());
                            assert_eq!(sc.chroma.h.is_none(), ix == ox, "{cin:?}->{cout:?}");
                            assert_eq!(sc.chroma.v.is_none(), iy == oy, "{cin:?}->{cout:?}");
                            if cin == cout {
                                for p in 1..3 {
                                    assert_eq!(dst.samples(p), src.samples(p));
                                }
                            }
                        }
                    }
                }
            }
        }
        // Centre to left at the same size: shift -0.25 horizontally, none vertically.
        let sp = Spec {
            chroma: ChromaLoc::Center,
            ..spec((64, 36), (64, 36), 10, Filter::Lanczos3)
        };
        let sc = Scaler::new(&sp, &Limits::default(), &AtomicBool::new(false)).unwrap();
        assert_eq!(sc.chroma.gx.shift, -0.25);
        assert!(sc.chroma.gy.skip);
    }

    /// A constant plane stays exactly constant for every source and target siting pair.
    #[test]
    fn constant_planes_every_siting_pair() {
        for (s, d) in [
            ((64, 36), (40, 24)),
            ((33, 17), (33, 17)),
            ((9, 31), (1, 1)),
        ] {
            for f in FILTERS {
                for cin in SITINGS {
                    for cout in SITINGS {
                        let src = Img::new(s.0, s.1, 0, |p, _, _| [700u16, 3, 1023][p]);
                        let mut dst = Img::new(d.0, d.1, 0, |_, _, _| 7u16);
                        let sp = Spec {
                            chroma: cin,
                            dst_chroma: cout,
                            ..spec(s, d, 10, f)
                        };
                        let (l, off) = (Limits::default(), AtomicBool::new(false));
                        let mut sc = Scaler::new(&sp, &l, &off).unwrap();
                        sc.scale(&mut dst.frame_mut(), &src.frame(), &l, &off)
                            .unwrap();
                        for (p, v) in [700u16, 3, 1023].into_iter().enumerate() {
                            assert!(
                                dst.samples(p).iter().all(|&o| o == v),
                                "{s:?}->{d:?} {f:?} {cin:?}->{cout:?} plane {p}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn spec_errors() {
        let off = AtomicBool::new(false);
        let l = Limits::default();
        let f = Filter::Lanczos3;
        let err = |s: Spec| Scaler::new(&s, &l, &off).err();
        assert_eq!(err(spec((64, 36), (65, 36), 8, f)), Some(Error::Upscale));
        assert_eq!(err(spec((64, 36), (64, 37), 10, f)), Some(Error::Upscale));
        assert_eq!(
            err(spec((64, 36), (0, 18), 8, f)),
            Some(Error::Invalid("zero size"))
        );
        assert_eq!(
            err(spec((0, 36), (0, 18), 8, f)),
            Some(Error::Invalid("zero size"))
        );
        assert_eq!(
            err(spec((64, 36), (32, 18), 9, f)),
            Some(Error::Invalid("depth must be 8 or 10"))
        );
        assert!(err(spec((64, 36), (64, 36), 10, f)).is_none());
        assert!(err(spec((1, 1), (1, 1), 8, f)).is_none());
    }

    /// Bad frames are `Invalid` and leave the target untouched.
    #[test]
    fn frame_errors_leave_dst_untouched() {
        let off = AtomicBool::new(false);
        let l = Limits::default();
        let src8 = Img::new(64, 36, 0, |_, x, _| x as u8);
        let mut dst8 = Img::new(32, 18, 0, |_, _, _| 7u8);
        let r = scale(
            &mut dst8.frame_mut(),
            &src8.frame(),
            10,
            Filter::Lanczos3,
            ChromaLoc::Left,
            &l,
            &off,
        );
        assert_eq!(r, Err(Error::Invalid("u8 samples need depth 8")));

        let src = Img::new(64, 36, 0, |_, x, _| x as u16);
        let fresh = || Img::new(32, 18, 0, |_, _, _| 7u16);
        let call = |dst: &mut Img<u16>, src: Frame420<'_, u16>| {
            scale(
                &mut dst.frame_mut(),
                &src,
                10,
                Filter::Lanczos3,
                ChromaLoc::Left,
                &l,
                &off,
            )
        };
        let mut dst = fresh();
        let mut bad = src.frame();
        bad.strides[1] = 31;
        assert_eq!(
            call(&mut dst, bad),
            Err(Error::Invalid("stride below the plane width"))
        );
        let mut bad = src.frame();
        bad.planes[2] = &src.p[2][1..];
        assert_eq!(
            call(&mut dst, bad),
            Err(Error::Invalid("plane buffer too short"))
        );
        let mut bad = src.frame();
        bad.strides[0] = usize::MAX;
        assert_eq!(call(&mut dst, bad), Err(Error::Invalid("size overflows")));
        let mut short = fresh();
        short.p[0].pop();
        assert_eq!(
            call(&mut short, src.frame()),
            Err(Error::Invalid("plane buffer too short"))
        );
        assert!(dst.p.iter().all(|p| p.iter().all(|&v| v == 7)));

        // A frame that does not match the scaler's spec.
        let mut sc =
            Scaler::new(&spec((64, 36), (32, 18), 10, Filter::Lanczos3), &l, &off).unwrap();
        let mut other = Img::new(30, 18, 0, |_, _, _| 7u16);
        let r = sc.scale(&mut other.frame_mut(), &src.frame(), &l, &off);
        assert_eq!(r, Err(Error::Invalid("frame size does not match the spec")));
        assert!(other.p.iter().all(|p| p.iter().all(|&v| v == 7)));
    }

    /// `max_pixels` and `max_alloc` at the boundary; a refused call leaves the target untouched.
    #[test]
    fn limits_at_the_boundary() {
        let off = AtomicBool::new(false);
        let sp = spec((64, 36), (40, 24), 10, Filter::Lanczos3);
        let px = |max_pixels| Limits {
            max_pixels,
            ..Limits::default()
        };
        assert!(Scaler::new(&sp, &px(2304), &off).is_ok());
        assert_eq!(
            Scaler::new(&sp, &px(2303), &off).err(),
            Some(Error::PixelLimit {
                got: 2304,
                max: 2303
            })
        );
        let mem = |max_alloc| Limits {
            max_alloc,
            ..Limits::default()
        };
        let Some(Error::AllocLimit { got: need, max: 0 }) = Scaler::new(&sp, &mem(0), &off).err()
        else {
            panic!("no AllocLimit at max_alloc 0");
        };
        let at = usize::try_from(need).unwrap();
        let mut sc = Scaler::new(&sp, &mem(at), &off).unwrap();
        assert!(sc.held() <= need);
        assert_eq!(
            Scaler::new(&sp, &mem(at - 1), &off).err(),
            Some(Error::AllocLimit {
                got: need,
                max: need - 1
            })
        );

        let src = Img::new(64, 36, 0, |_, x, y| (x * y) as u16);
        let mut dst = Img::new(40, 24, 0, |_, _, _| 7u16);
        let untouched = |d: &Img<u16>| d.p.iter().all(|p| p.iter().all(|&v| v == 7));
        for l in [px(2303), mem(at - 1)] {
            let r = scale(
                &mut dst.frame_mut(),
                &src.frame(),
                10,
                Filter::Lanczos3,
                ChromaLoc::Left,
                &l,
                &off,
            );
            assert!(r.is_err());
            assert!(untouched(&dst));
        }
        // A kept scaler is held to the limits of each call.
        let held = sc.held();
        let r = sc.scale(
            &mut dst.frame_mut(),
            &src.frame(),
            &mem(usize::try_from(held).unwrap() - 1),
            &off,
        );
        assert_eq!(
            r,
            Err(Error::AllocLimit {
                got: held,
                max: held - 1
            })
        );
        assert_eq!(
            sc.scale(&mut dst.frame_mut(), &src.frame(), &px(2303), &off)
                .err(),
            Some(Error::PixelLimit {
                got: 2304,
                max: 2303
            })
        );
        assert!(untouched(&dst));
        sc.scale(&mut dst.frame_mut(), &src.frame(), &mem(at), &off)
            .unwrap();
        assert!(!untouched(&dst));
    }

    /// A pre-set flag returns `Cancelled` with the target untouched; a cancel at any check of a
    /// call returns `Cancelled`, and one past the last check does not.
    #[test]
    fn cancel() {
        let off = AtomicBool::new(false);
        let on = AtomicBool::new(true);
        let l = Limits::default();
        let src = Img::new(64, 36, 0, |_, x, y| (x + y) as u8);
        let mut dst = Img::new(40, 24, 0, |_, _, _| 7u8);
        let r = scale(
            &mut dst.frame_mut(),
            &src.frame(),
            8,
            Filter::Spline36,
            ChromaLoc::Left,
            &l,
            &on,
        );
        assert_eq!(r, Err(Error::Cancelled));
        let sp = spec((64, 36), (40, 24), 8, Filter::Spline36);
        assert_eq!(Scaler::new(&sp, &l, &on).err(), Some(Error::Cancelled));
        let mut sc = Scaler::new(&sp, &l, &off).unwrap();
        assert_eq!(
            sc.scale(&mut dst.frame_mut(), &src.frame(), &l, &on),
            Err(Error::Cancelled)
        );
        assert!(dst.p.iter().all(|p| p.iter().all(|&v| v == 7)));

        let at = |n: usize| CANCEL_AT.with(|c| c.set(n));
        at(1 << 20);
        sc.scale(&mut dst.frame_mut(), &src.frame(), &l, &off)
            .unwrap();
        let checks = (1 << 20) - CANCEL_AT.with(std::cell::Cell::get);
        // Every output row of every pass: luma 2 x 24, each chroma plane 2 x 12.
        assert_eq!(checks, 96);
        for k in [1, checks / 2, checks] {
            at(k);
            let r = sc.scale(&mut dst.frame_mut(), &src.frame(), &l, &off);
            at(0);
            assert_eq!(r, Err(Error::Cancelled), "check {k}");
        }
        at(checks + 1);
        let r = sc.scale(&mut dst.frame_mut(), &src.frame(), &l, &off);
        at(0);
        assert_eq!(r, Ok(()));
    }

    /// Scales `src` into `dst` with `sp` on `tier` and on scalar; both give the same bytes,
    /// padding included.
    fn tier_case<S: Sample + PartialEq + std::fmt::Debug>(
        r: &mut Rng,
        sp: &Spec,
        tier: Tier,
        mut sample: impl FnMut(&mut Rng) -> S,
        fill: S,
    ) {
        let (pin, pout) = ((r.step() % 20) as usize, (r.step() % 20) as usize);
        let src = Img::new(sp.src.0, sp.src.1, pin, |_, _, _| sample(r));
        let off = AtomicBool::new(false);
        let mut sc = Scaler::new(sp, &Limits::default(), &off).unwrap();
        let out = [tier, Tier::Scalar].map(|t| {
            let mut dst = Img::new(sp.dst.0, sp.dst.1, pout, |_, _, _| fill);
            let Scaler {
                luma, chroma, tmp, ..
            } = &mut sc;
            for (i, (s, d)) in src.p.iter().zip(dst.p.iter_mut()).enumerate() {
                let p = if i == 0 { &*luma } else { &*chroma };
                let (ss, ds) = (src.strides[i], dst.strides[i]);
                p.run(
                    (s.as_slice(), ss),
                    (d.as_mut_slice(), ds),
                    sp.depth,
                    tmp.as_mut_slice(),
                    Ctx {
                        cancel: &off,
                        threads: 1,
                        pool: &None,
                    },
                    t,
                )
                .unwrap();
            }
            dst
        });
        let [got, want] = out;
        assert_eq!(got.p, want.p, "{tier:?} {sp:?}");
    }

    /// Every SIMD tier the host has gives the scalar bytes, padding included: random sizes 1 to
    /// 70 (both, one or no axis changed, either pass order), both filters, random siting pairs,
    /// `u8` and `u16` at depth 8 (values above 255 included) and `u16` at depth 10 (values above
    /// 1023 included), random samples with 0 and the maximum mixed in, row padding 0 to 19.
    #[test]
    fn tiers_match_scalar() {
        let mut r = Rng(2024);
        for tier in simd::tiers() {
            for case in 0..400 {
                let (sw, sh) = (1 + r.step() % 70, 1 + r.step() % 70);
                let (dw, dh) = (1 + r.step() % sw, 1 + r.step() % sh);
                let size = |w: u32, h: u32| (w as usize, h as usize);
                let sp = Spec {
                    chroma: SITINGS[(r.step() % 6) as usize],
                    dst_chroma: SITINGS[(r.step() % 6) as usize],
                    ..spec(size(sw, sh), size(dw, dh), 8, FILTERS[case % 2])
                };
                let edge = |r: &mut Rng, top: u16| match r.step() % 8 {
                    0 => 0,
                    1 => top,
                    2 => r.step() as u16,
                    _ => (r.step() % (u32::from(top) + 1)) as u16,
                };
                tier_case(&mut r, &sp, tier, |r| edge(r, 255) as u8, 7u8);
                tier_case(&mut r, &sp, tier, |r| edge(r, 255), 7u16);
                let sp = Spec { depth: 10, ..sp };
                tier_case(&mut r, &sp, tier, |r| edge(r, 1023), 7u16);
            }
        }
    }

    /// Scales a random source with `sp` at 1, 0, 2, 3, 4 and 7 threads on one `Scaler`, and at 4
    /// threads on the caller's `pool`; every run gives the bytes of one thread, padding included,
    /// and 1 and 0 spawn no task.
    fn threads_case<S: Sample + PartialEq + std::fmt::Debug>(
        r: &mut Rng,
        sp: &Spec,
        pool: &ThreadPool,
        mut sample: impl FnMut(&mut Rng) -> S,
        fill: S,
    ) {
        let off = AtomicBool::new(false);
        let src = Img::new(sp.src.0, sp.src.1, 3, |_, _, _| sample(r));
        let mut sc = Scaler::new(sp, &Limits::default(), &off).unwrap();
        let mut out = |threads, pool: Option<&ThreadPool>| {
            let mut dst = Img::new(sp.dst.0, sp.dst.1, 2, |_, _, _| fill);
            let l = Limits {
                max_threads: threads,
                pool: pool.cloned(),
                ..Limits::default()
            };
            sc.scale(&mut dst.frame_mut(), &src.frame(), &l, &off)
                .unwrap();
            dst.p
        };
        let spawned = || SPAWNED.with(std::cell::Cell::get);
        let before = spawned();
        let want = out(1, None);
        assert_eq!(out(0, None), want, "0 threads {sp:?}");
        assert_eq!(spawned(), before, "1 or 0 threads spawned a task");
        for threads in [2, 3, 4, 7] {
            assert_eq!(out(threads, None), want, "{threads} threads {sp:?}");
        }
        assert_eq!(out(4, Some(pool)), want, "caller pool {sp:?}");
    }

    /// Every thread count, and a caller's pool, gives the same bytes (bands are 64 multiply-adds
    /// in tests, so these small frames split into many): random sizes, both filters, random
    /// siting pairs, `u8` and `u16` at depth 8, `u16` at depth 10. A frame with work hands at
    /// most `threads - 1` tasks a pass to the pool.
    #[test]
    fn thread_counts_give_the_same_bytes() {
        let mut r = Rng(5150);
        let pool = ThreadPool::new(2).unwrap();
        for case in 0..60 {
            let (sw, sh) = (1 + r.step() as usize % 90, 1 + r.step() as usize % 90);
            let (dw, dh) = (1 + r.step() as usize % sw, 1 + r.step() as usize % sh);
            let sp = Spec {
                chroma: SITINGS[(r.step() % 6) as usize],
                dst_chroma: SITINGS[(r.step() % 6) as usize],
                ..spec((sw, sh), (dw, dh), 8, FILTERS[case % 2])
            };
            threads_case(&mut r, &sp, &pool, |r| r.step() as u8, 7u8);
            threads_case(&mut r, &sp, &pool, |r| r.step() as u16, 7u16);
            let sp = Spec { depth: 10, ..sp };
            threads_case(&mut r, &sp, &pool, |r| (r.step() % 1100) as u16, 7u16);
        }
        let spawned = || SPAWNED.with(std::cell::Cell::get);
        let src = Img::new(64, 48, 0, |_, x, y| (x * y) as u8);
        let mut dst = Img::new(40, 30, 0, |_, _, _| 0u8);
        let l = Limits {
            max_threads: 4,
            ..Limits::default()
        };
        let before = spawned();
        scale(
            &mut dst.frame_mut(),
            &src.frame(),
            8,
            Filter::Lanczos3,
            ChromaLoc::Left,
            &l,
            &AtomicBool::new(false),
        )
        .unwrap();
        let n = spawned() - before;
        // Two passes on each of three planes.
        // Without the `rayon` feature no call has a pool.
        if cfg!(feature = "rayon") {
            assert!(n > 0 && n <= 3 * 6, "{n} pool tasks");
        }
    }

    /// A cancel flag set before the threaded scale stops every thread before it writes a row:
    /// pool tasks start, each returns `Cancelled`, and the target is untouched.
    #[test]
    fn cancel_with_threads() {
        let src = Img::new(64, 48, 0, |_, x, y| (x + y) as u16);
        let mut dst = Img::new(40, 30, 0, |_, _, _| 7u16);
        let l = Limits {
            max_threads: 4,
            ..Limits::default()
        };
        let sp = spec((64, 48), (40, 30), 10, Filter::Lanczos3);
        let mut sc = Scaler::new(&sp, &l, &AtomicBool::new(false)).unwrap();
        let spawned = || SPAWNED.with(std::cell::Cell::get);
        let before = spawned();
        let r = sc.scale(
            &mut dst.frame_mut(),
            &src.frame(),
            &l,
            &AtomicBool::new(true),
        );
        assert_eq!(r, Err(Error::Cancelled));
        assert_eq!(spawned() > before, cfg!(feature = "rayon"), "pool task");
        assert!(dst.p.iter().all(|p| p.iter().all(|&v| v == 7)));
    }

    #[test]
    fn pass_order() {
        // Equal ratios: vertical first. A much stronger horizontal shrink: horizontal first.
        assert!(!h_first(2.0 / 3.0, 2.0 / 3.0));
        assert!(!h_first(0.5, 0.5));
        assert!(h_first(0.1, 0.9));
        assert!(!h_first(0.9, 0.1));
    }
}
