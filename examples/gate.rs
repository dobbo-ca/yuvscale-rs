//! yuvscale's side of the scaler gate (`tests/gate/gate.sh`, `docs/testing.md`). Raw planar
//! 4:2:0 frames: `u8` at depth 8, little-endian `u16` at depth 10.
//!
//! ```text
//! gate scale SRC DST WxH wxh DEPTH FILTER   scales every frame of SRC (WxH) into DST (wxh)
//! gate cmp A B wxh DEPTH                    per plane (Y, Cb, Cr) over all frames: the share of
//!                                           identical samples in percent, then the largest
//!                                           difference: "same Y Cb Cr max Y Cb Cr"
//! ```
//!
//! FILTER is `lanczos` (Lanczos-3) or `spline36`; the siting is `Left`. A target larger than the
//! source fails with yuvscale's `Upscale` error before any file is read.

use std::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::atomic::AtomicBool;
use yuvscale::{ChromaLoc, Filter, Frame420, Frame420Mut, Limits, Sample, Scaler, Spec};

type Res<T> = Result<T, Box<dyn Error>>;

/// A sample type as stored in a raw file.
trait Raw: Sample + Default + Into<i64> {
    const BYTES: usize;
    fn get(b: &[u8]) -> Vec<Self>;
    fn put(s: &[Self], out: &mut Vec<u8>);
}

impl Raw for u8 {
    const BYTES: usize = 1;
    fn get(b: &[u8]) -> Vec<u8> {
        b.to_vec()
    }
    fn put(s: &[u8], out: &mut Vec<u8>) {
        out.extend_from_slice(s);
    }
}

impl Raw for u16 {
    const BYTES: usize = 2;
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

/// Samples of each plane of a `w x h` 4:2:0 frame.
fn planes((w, h): (usize, usize)) -> [usize; 3] {
    let c = w.div_ceil(2) * h.div_ceil(2);
    [w * h, c, c]
}

fn strides((w, _): (usize, usize)) -> [usize; 3] {
    [w, w.div_ceil(2), w.div_ceil(2)]
}

/// Scales every frame of `src` into `dst`; returns the frame count.
fn scale_file<S: Raw>(src: &str, dst: &str, spec: &Spec) -> Res<u64> {
    let limits = Limits::default();
    let cancel = AtomicBool::new(false);
    let mut scaler = Scaler::new(spec, &limits, &cancel)?;
    let sn = planes(spec.src);
    let frame = (sn.iter().sum::<usize>() * S::BYTES) as u64;
    let len = std::fs::metadata(src)?.len();
    if len == 0 || !len.is_multiple_of(frame) {
        return Err(format!("{src}: {len} bytes is not a whole number of frames").into());
    }
    let mut r = BufReader::new(File::open(src)?);
    let mut w = BufWriter::new(File::create(dst)?);
    let mut raw = vec![0u8; frame as usize];
    let mut out = planes(spec.dst).map(|n| vec![S::default(); n]);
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
        scaler.scale(&mut dst, &src, &limits, &cancel)?;
        bytes.clear();
        for p in &out {
            S::put(p, &mut bytes);
        }
        w.write_all(&bytes)?;
    }
    w.flush()?;
    Ok(len / frame)
}

/// Prints the share of identical samples and the largest difference per plane.
fn cmp_files<S: Raw>(a: &str, b: &str, d: (usize, usize)) -> Res<()> {
    let (a, b) = (S::get(&std::fs::read(a)?), S::get(&std::fs::read(b)?));
    let n = planes(d);
    let frame: usize = n.iter().sum();
    if a.len() != b.len() || a.is_empty() || !a.len().is_multiple_of(frame) {
        return Err("the files differ in length or are not whole frames".into());
    }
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

fn depth(s: &str) -> Res<u32> {
    match s {
        "8" => Ok(8),
        "10" => Ok(10),
        _ => Err("depth is 8 or 10".into()),
    }
}

fn run() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["scale", src, dst, s, d, bits, filter] => {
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
                chroma: ChromaLoc::Left,
                dst_chroma: ChromaLoc::Left,
            };
            let frames = if spec.depth == 8 {
                scale_file::<u8>(src, dst, &spec)?
            } else {
                scale_file::<u16>(src, dst, &spec)?
            };
            eprintln!("{src} -> {dst}: {frames} frames");
            Ok(())
        }
        ["cmp", a, b, d, bits] => {
            if depth(bits)? == 8 {
                cmp_files::<u8>(a, b, size(d)?)
            } else {
                cmp_files::<u16>(a, b, size(d)?)
            }
        }
        _ => Err("usage: gate scale SRC DST WxH wxh DEPTH FILTER | gate cmp A B wxh DEPTH".into()),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("gate: {e}");
        std::process::exit(1);
    }
}
