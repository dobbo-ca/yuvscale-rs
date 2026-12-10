//! yuvscale's side of the scaler gate (`tests/gate/gate.sh`, `docs/gate.md`). Raw planar frames:
//! `u8` at depth 8, little-endian `u16` at depth 10; 4:2:0 unless a LAYOUT of `444` is given.
//!
//! ```text
//! gate scale SRC DST WxH wxh DEPTH FILTER IN OUT [--reference]
//!                                     scales every 4:2:0 frame of SRC (WxH, siting IN) into DST
//!                                     (wxh, siting OUT); --reference runs the f64 model instead
//! gate y444 SRC DST WxH DEPTH         rewrites each 4:2:0 frame as 4:4:4: the same Y plane and
//!                                     neutral chroma (128 or 512)
//! gate cmp A B wxh DEPTH [LAYOUT]     per plane (Y, Cb, Cr) over all frames: the share of
//!                                     identical samples in percent, then the largest
//!                                     difference: "same Y Cb Cr max Y Cb Cr"
//! gate window A B wxh DEPTH LAYOUT N  the crop window of frame N: "x y w h", at most 256x256,
//!                                     centred on the first largest luma difference, even x and y
//! ```
//!
//! FILTER is `lanczos` (Lanczos-3) or `spline36`. IN and OUT are zscale's siting names: `left`,
//! `center`, `topleft`, `top`, `bottomleft`, `bottom`. A target larger than the source fails
//! with yuvscale's `Upscale` error before any file is read.

use std::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::atomic::AtomicBool;
use yuvscale::{ChromaLoc, Filter, Frame420, Frame420Mut, Limits, Sample, Scaler, Spec};

type Res<T> = Result<T, Box<dyn Error>>;

/// A sample type as stored in a raw file.
trait Raw: Sample + Default + Into<i64> {
    const BYTES: usize;
    /// Neutral chroma.
    const NEUTRAL: Self;
    fn get(b: &[u8]) -> Vec<Self>;
    fn put(s: &[Self], out: &mut Vec<u8>);
}

impl Raw for u8 {
    const BYTES: usize = 1;
    const NEUTRAL: u8 = 128;
    fn get(b: &[u8]) -> Vec<u8> {
        b.to_vec()
    }
    fn put(s: &[u8], out: &mut Vec<u8>) {
        out.extend_from_slice(s);
    }
}

impl Raw for u16 {
    const BYTES: usize = 2;
    const NEUTRAL: u16 = 512;
    fn get(b: &[u8]) -> Vec<u16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&p| u16::from_le_bytes(p))
            .collect()
    }
    fn put(s: &[u16], out: &mut Vec<u8>) {
        out.extend(s.iter().flat_map(|v| v.to_le_bytes()));
    }
}

fn size(s: &str) -> Res<(usize, usize)> {
    let (w, h) = s.split_once('x').ok_or("a size is WxH")?;
    Ok((w.parse()?, h.parse()?))
}

/// Samples of each plane of a `w x h` frame, 4:2:0 or 4:4:4 (`y444`).
fn planes((w, h): (usize, usize), y444: bool) -> [usize; 3] {
    let c = if y444 {
        w * h
    } else {
        w.div_ceil(2) * h.div_ceil(2)
    };
    [w * h, c, c]
}

fn strides((w, _): (usize, usize)) -> [usize; 3] {
    [w, w.div_ceil(2), w.div_ceil(2)]
}

fn siting(s: &str) -> Res<ChromaLoc> {
    Ok(match s {
        "left" => ChromaLoc::Left,
        "center" => ChromaLoc::Center,
        "topleft" => ChromaLoc::TopLeft,
        "top" => ChromaLoc::Top,
        "bottomleft" => ChromaLoc::BottomLeft,
        "bottom" => ChromaLoc::Bottom,
        _ => return Err(format!("unknown siting {s}").into()),
    })
}

fn layout(s: &str) -> Res<bool> {
    match s {
        "420" => Ok(false),
        "444" => Ok(true),
        _ => Err("the layout is 420 or 444".into()),
    }
}

/// Scales every frame of `src` into `dst` with yuvscale, or with its f64 model (`reference`);
/// returns the frame count.
fn scale_file<S: Raw>(src: &str, dst: &str, spec: &Spec, reference: bool) -> Res<u64> {
    let limits = Limits::default();
    let cancel = AtomicBool::new(false);
    let mut scaler = Scaler::new(spec, &limits, &cancel)?;
    let sn = planes(spec.src, false);
    let frame = (sn.iter().sum::<usize>() * S::BYTES) as u64;
    let len = std::fs::metadata(src)?.len();
    if len == 0 || !len.is_multiple_of(frame) {
        return Err(format!("{src}: {len} bytes is not a whole number of frames").into());
    }
    let mut r = BufReader::new(File::open(src)?);
    let mut w = BufWriter::new(File::create(dst)?);
    let mut raw = vec![0u8; frame as usize];
    let mut out = planes(spec.dst, false).map(|n| vec![S::default(); n]);
    let mut bytes = Vec::new();
    for _ in 0..len / frame {
        r.read_exact(&mut raw)?;
        let (y, rest) = raw.split_at(sn[0] * S::BYTES);
        let (cb, cr) = rest.split_at(sn[1] * S::BYTES);
        let p = [S::get(y), S::get(cb), S::get(cr)];
        let src = Frame420 {
            planes: [&p[0][..], &p[1][..], &p[2][..]],
            strides: strides(spec.src),
            w: spec.src.0,
            h: spec.src.1,
        };
        let [a, b, c] = &mut out;
        let mut dst = Frame420Mut {
            planes: [&mut a[..], &mut b[..], &mut c[..]],
            strides: strides(spec.dst),
            w: spec.dst.0,
            h: spec.dst.1,
        };
        if reference {
            yuvscale::reference(spec, &mut dst, &src)?;
        } else {
            scaler.scale(&mut dst, &src, &limits, &cancel)?;
        }
        bytes.clear();
        for p in &out {
            S::put(p, &mut bytes);
        }
        w.write_all(&bytes)?;
    }
    w.flush()?;
    Ok(len / frame)
}

/// Rewrites each 4:2:0 frame of `src` as a 4:4:4 frame with the same Y plane and neutral chroma.
fn y444_file<S: Raw>(src: &str, dst: &str, d: (usize, usize)) -> Res<()> {
    let n = planes(d, false);
    let frame = n.iter().sum::<usize>() * S::BYTES;
    let data = std::fs::read(src)?;
    if data.is_empty() || !data.len().is_multiple_of(frame) {
        return Err(format!("{src}: not a whole number of frames").into());
    }
    let mut neutral = Vec::new();
    S::put(&vec![S::NEUTRAL; 2 * n[0]], &mut neutral);
    let mut out = Vec::new();
    for f in data.chunks(frame) {
        out.extend_from_slice(&f[..n[0] * S::BYTES]);
        out.extend_from_slice(&neutral);
    }
    std::fs::write(dst, out)?;
    Ok(())
}

/// Both files as samples, checked to be the same whole number of frames of `frame` samples.
fn read_pair<S: Raw>(a: &str, b: &str, frame: usize) -> Res<(Vec<S>, Vec<S>)> {
    let (a, b) = (S::get(&std::fs::read(a)?), S::get(&std::fs::read(b)?));
    if a.len() != b.len() || a.is_empty() || !a.len().is_multiple_of(frame) {
        return Err("the files differ in length or are not whole frames".into());
    }
    Ok((a, b))
}

/// Prints the share of identical samples and the largest difference per plane.
fn cmp_files<S: Raw>(a: &str, b: &str, d: (usize, usize), y444: bool) -> Res<()> {
    let n = planes(d, y444);
    let frame: usize = n.iter().sum();
    let (a, b) = read_pair::<S>(a, b, frame)?;
    let (mut same, mut total, mut max) = ([0u64; 3], [0u64; 3], [0i64; 3]);
    for (fa, fb) in a.chunks(frame).zip(b.chunks(frame)) {
        for (i, (&x, &y)) in fa.iter().zip(fb).enumerate() {
            let p = if i < n[0] {
                0
            } else if i < n[0] + n[1] {
                1
            } else {
                2
            };
            let (x, y): (i64, i64) = (x.into(), y.into());
            let diff = (x - y).abs();
            same[p] += u64::from(diff == 0);
            total[p] += 1;
            max[p] = max[p].max(diff);
        }
    }
    let pct = |p: usize| 100.0 * same[p] as f64 / total[p] as f64;
    println!(
        "same {:.6} {:.6} {:.6} max {} {} {}",
        pct(0),
        pct(1),
        pct(2),
        max[0],
        max[1],
        max[2]
    );
    Ok(())
}

/// Prints the crop window of frame `nth`: at most 256x256, centred on the first largest luma
/// difference, clamped to the frame, with even `x` and `y`.
fn window_files<S: Raw>(
    a: &str,
    b: &str,
    (w, h): (usize, usize),
    y444: bool,
    nth: usize,
) -> Res<()> {
    let n = planes((w, h), y444);
    let frame: usize = n.iter().sum();
    let (a, b) = read_pair::<S>(a, b, frame)?;
    let at = nth * frame;
    let ya = a.get(at..at + n[0]).ok_or("no such frame")?;
    let yb = b.get(at..at + n[0]).ok_or("no such frame")?;
    let (mut best, mut peak) = (0i64, 0usize);
    for (i, (&x, &y)) in ya.iter().zip(yb).enumerate() {
        let (x, y): (i64, i64) = (x.into(), y.into());
        if (x - y).abs() > best {
            (best, peak) = ((x - y).abs(), i);
        }
    }
    let (cw, ch) = (w.min(256), h.min(256));
    let x = (peak % w).saturating_sub(cw / 2).min(w - cw) & !1;
    let y = (peak / w).saturating_sub(ch / 2).min(h - ch) & !1;
    println!("{x} {y} {cw} {ch}");
    Ok(())
}

fn depth(s: &str) -> Res<u32> {
    match s {
        "8" => Ok(8),
        "10" => Ok(10),
        _ => Err("depth is 8 or 10".into()),
    }
}

fn run() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut args: Vec<&str> = args.iter().map(String::as_str).collect();
    let reference = args.contains(&"--reference");
    args.retain(|&a| a != "--reference");
    let eight = |bits: &str| depth(bits).map(|d| d == 8);
    match args[..] {
        ["scale", src, dst, s, d, bits, filter, cin, cout] => {
            let filter = match filter {
                "lanczos" => Filter::Lanczos3,
                "spline36" => Filter::Spline36,
                _ => return Err("the filter is lanczos or spline36".into()),
            };
            let spec = Spec {
                src: size(s)?,
                dst: size(d)?,
                depth: depth(bits)?,
                filter,
                chroma: siting(cin)?,
                dst_chroma: siting(cout)?,
            };
            let frames = if spec.depth == 8 {
                scale_file::<u8>(src, dst, &spec, reference)?
            } else {
                scale_file::<u16>(src, dst, &spec, reference)?
            };
            eprintln!("{src} -> {dst}: {frames} frames");
            Ok(())
        }
        ["y444", src, dst, s, bits] => {
            if eight(bits)? {
                y444_file::<u8>(src, dst, size(s)?)
            } else {
                y444_file::<u16>(src, dst, size(s)?)
            }
        }
        ["cmp", a, b, d, bits, ref l @ ..] if l.len() <= 1 => {
            let y444 = match l {
                [l] => layout(l)?,
                _ => false,
            };
            if eight(bits)? {
                cmp_files::<u8>(a, b, size(d)?, y444)
            } else {
                cmp_files::<u16>(a, b, size(d)?, y444)
            }
        }
        ["window", a, b, d, bits, l, nth] => {
            let (d, l, nth) = (size(d)?, layout(l)?, nth.parse()?);
            if eight(bits)? {
                window_files::<u8>(a, b, d, l, nth)
            } else {
                window_files::<u16>(a, b, d, l, nth)
            }
        }
        _ => Err(
            "usage: gate scale SRC DST WxH wxh DEPTH FILTER IN OUT [--reference] | \
                  gate y444 SRC DST WxH DEPTH | gate cmp A B wxh DEPTH [LAYOUT] | \
                  gate window A B wxh DEPTH LAYOUT N"
                .into(),
        ),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("gate: {e}");
        std::process::exit(1);
    }
}
