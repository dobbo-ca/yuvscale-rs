//! The bench of `bench.yml` (`docs/benchmarks.md`): ms per frame for yuvscale and for ffmpeg's
//! zscale on the same frames, 10-bit, Lanczos-3, left siting, each the fastest of interleaved
//! rounds. Prints the CPU model and a markdown table.
//!
//! ```text
//! bench [ROUNDS]                  every case and column, ROUNDS rounds (default 5)
//! bench ours CASE THREADS         one yuvscale timing (run by `bench` itself as a child, so
//!                                 YUVSCALE_SIMD can differ per column): ms per frame
//! ```
//!
//! `ffmpeg` (with zscale) must be on the `PATH`. A zscale time is the ffmpeg run over twice the
//! case's frames less the run over its frames, per frame, so starting ffmpeg cancels out. ffmpeg
//! reads, decodes and filters on separate threads, so the frames' reading overlaps zscale and is
//! not subtracted.

use std::error::Error;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::time::Instant;
use yuvscale::{ChromaLoc, Filter, Frame420, Frame420Mut, Limits, Scaler, Spec};

type Res<T> = Result<T, Box<dyn Error>>;
/// (source size, target size, frames per timing).
type Case = ((usize, usize), (usize, usize), usize);

/// Source and target luma sizes, and frames per timing (the source file has `SRC_FRAMES`, used
/// in turn).
const CASES: [Case; 3] = [
    ((1920, 1080), (1280, 720), 48),
    ((3840, 2160), (1920, 1080), 16),
    ((1280, 720), (640, 360), 96),
];
const SRC_FRAMES: usize = 8;

fn planes((w, h): (usize, usize)) -> [usize; 3] {
    let c = w.div_ceil(2) * h.div_ceil(2);
    [w * h, c, c]
}

fn strides((w, _): (usize, usize)) -> [usize; 3] {
    [w, w.div_ceil(2), w.div_ceil(2)]
}

fn case(i: usize) -> Res<Case> {
    Ok(*CASES.get(i).ok_or("no such case")?)
}

fn path(i: usize) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("yuvscale-bench-{i}.yuv"))
}

/// `SRC_FRAMES` frames of random 10-bit samples, little-endian: the kernels' time does not
/// depend on the content.
fn write_source(i: usize) -> Res<()> {
    let (src, _, _) = case(i)?;
    let n = planes(src).iter().sum::<usize>() * SRC_FRAMES;
    let mut s = 0x9e37_79b9u32;
    let mut bytes = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        bytes.extend_from_slice(&((s >> 22) as u16).to_le_bytes());
    }
    Ok(std::fs::write(path(i), bytes)?)
}

/// yuvscale on case `i` at `threads` threads: ms per frame, after one frame of warm-up.
fn ours(i: usize, threads: usize) -> Res<f64> {
    let (src, dst, frames) = case(i)?;
    let bytes = std::fs::read(path(i))?;
    let all: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&p| u16::from_le_bytes(p))
        .collect();
    let sn = planes(src);
    let per: usize = sn.iter().sum();
    let mut out = planes(dst).map(|n| vec![0u16; n]);
    let spec = Spec {
        src,
        dst,
        depth: 10,
        filter: Filter::Lanczos3,
        chroma: ChromaLoc::Left,
        dst_chroma: ChromaLoc::Left,
    };
    let limits = Limits {
        max_threads: threads,
        ..Limits::default()
    };
    let cancel = AtomicBool::new(false);
    let mut sc = Scaler::new(&spec, &limits, &cancel)?;
    let mut run = |f: usize| -> Res<()> {
        let frame = all
            .get(f % SRC_FRAMES * per..)
            .and_then(|r| r.get(..per))
            .ok_or("short source file")?;
        let (y, rest) = frame.split_at(sn[0]);
        let (cb, cr) = rest.split_at(sn[1]);
        let s = Frame420 {
            planes: [y, cb, cr],
            strides: strides(src),
            w: src.0,
            h: src.1,
        };
        let [a, b, c] = &mut out;
        let mut d = Frame420Mut {
            planes: [&mut a[..], &mut b[..], &mut c[..]],
            strides: strides(dst),
            w: dst.0,
            h: dst.1,
        };
        Ok(sc.scale(&mut d, &s, &limits, &cancel)?)
    };
    run(0)?;
    let t = Instant::now();
    for f in 0..frames {
        run(f)?;
    }
    Ok(t.elapsed().as_secs_f64() * 1e3 / frames as f64)
}

/// One run of this binary in `ours` mode, with `YUVSCALE_SIMD` set if `simd` is.
fn child(i: usize, threads: usize, simd: Option<&str>) -> Res<f64> {
    let mut c = Command::new(std::env::current_exe()?);
    c.args(["ours", &i.to_string(), &threads.to_string()]);
    match simd {
        Some(v) => c.env("YUVSCALE_SIMD", v),
        None => c.env_remove("YUVSCALE_SIMD"),
    };
    let out = c.output()?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned().into());
    }
    Ok(String::from_utf8(out.stdout)?.trim().parse()?)
}

/// Seconds for ffmpeg to run `frames` frames of case `i` through zscale with `threads` filter
/// threads (`frames` a multiple of `SRC_FRAMES`).
fn ffmpeg(i: usize, frames: usize, threads: usize) -> Res<f64> {
    let ((w, h), _, _) = case(i)?;
    let vf = zscale(i)?;
    let t = Instant::now();
    let out = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-filter_threads",
            &threads.to_string(),
        ])
        .args([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p10le",
            "-s",
            &format!("{w}x{h}"),
        ])
        .args(["-stream_loop", &(frames / SRC_FRAMES - 1).to_string(), "-i"])
        .arg(path(i))
        .args(["-vf", &vf, "-pix_fmt", "yuv420p10le", "-f", "null", "-"])
        .output()?;
    let secs = t.elapsed().as_secs_f64();
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned().into());
    }
    Ok(secs)
}

fn zscale(i: usize) -> Res<String> {
    let (_, (w, h), _) = case(i)?;
    Ok(format!(
        "zscale=w={w}:h={h}:filter=lanczos:param_a=3:dither=none:chromalin=left:chromal=left:rangein=limited:range=limited"
    ))
}

/// The CPU model line of `/proc/cpuinfo` (`model name`), or its implementer and part on an
/// aarch64 host that has no model name.
fn cpu() -> String {
    let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let field = |k: &str| {
        info.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_once(':'))
            .map(|(_, v)| v.trim().to_string())
    };
    field("model name").unwrap_or_else(|| {
        format!(
            "CPU implementer {}, part {}",
            field("CPU implementer").unwrap_or_default(),
            field("CPU part").unwrap_or_default()
        )
    })
}

/// A column of the table: its heading and how to time one case (ms per frame for yuvscale,
/// seconds per run for ffmpeg).
type Column = (String, Box<dyn Fn(usize) -> Res<f64>>);

fn col(name: String, f: impl Fn(usize) -> Res<f64> + 'static) -> Column {
    (name, Box::new(f))
}

fn table(rounds: usize) -> Res<()> {
    let mut cols = vec![
        col("yuvscale 1t".into(), |i| child(i, 1, None)),
        col("yuvscale 4t".into(), |i| child(i, 4, None)),
        col("yuvscale scalar 1t".into(), |i| child(i, 1, Some("scalar"))),
    ];
    if cfg!(target_arch = "x86_64") {
        cols.push(col("yuvscale AVX2 1t".into(), |i| {
            child(i, 1, Some("avx2"))
        }));
    }
    // ffmpeg with zscale over the case's frames and over twice them, 1 then 4 filter threads;
    // each the fastest of its rounds on its own.
    for t in [1, 4] {
        cols.push(col(format!("zscale {t}t"), move |i| {
            ffmpeg(i, case(i)?.2, t)
        }));
        cols.push(col(format!("zscale {t}t x2"), move |i| {
            ffmpeg(i, case(i)?.2 * 2, t)
        }));
    }
    for i in 0..CASES.len() {
        write_source(i)?;
    }
    let mut best = vec![vec![f64::INFINITY; cols.len()]; CASES.len()];
    for round in 0..rounds {
        eprintln!("round {} of {rounds}", round + 1);
        for (i, row) in best.iter_mut().enumerate() {
            for ((_, f), b) in cols.iter().zip(row.iter_mut()) {
                *b = b.min(f(i)?);
            }
        }
    }
    let tier = yuvscale::tier();
    println!("CPU: {}", cpu());
    println!();
    println!(
        "ms per frame, 10-bit, Lanczos-3, fastest of {rounds} interleaved rounds; yuvscale's detected tier: {tier}; zscale is ffmpeg `-filter_threads N` over twice the frames less the run over the frames, per frame."
    );
    println!();
    let heads: Vec<&str> = cols
        .iter()
        .map(|(h, _)| h.as_str())
        .filter(|h| h.starts_with("yuvscale"))
        .collect();
    print!("| Case |");
    for h in &heads {
        print!(" {h} |");
    }
    println!(" zscale 1t | zscale 4t | 1t ratio (yuvscale / zscale) |");
    println!("|---|{}---|---|---|", "---|".repeat(heads.len()));
    for (i, row) in best.iter().enumerate() {
        let ((sw, sh), (dw, dh), frames) = case(i)?;
        let n = heads.len();
        let z = |t: usize| {
            let k = n + t * 2;
            match (row.get(k), row.get(k + 1)) {
                (Some(one), Some(two)) => (two - one).max(0.0) * 1e3 / frames as f64,
                _ => f64::NAN,
            }
        };
        let (z1, z4) = (z(0), z(1));
        print!("| {sw}x{sh} to {dw}x{dh} |");
        for v in row.iter().take(n) {
            print!(" {v:.2} |");
        }
        let one = row.first().copied().unwrap_or(f64::NAN);
        println!(" {z1:.2} | {z4:.2} | {:.2} |", one / z1);
    }
    Ok(())
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["ours", i, t] => {
            println!("{}", ours(i.parse()?, t.parse()?)?);
            Ok(())
        }
        [] => table(5),
        [rounds] => table(rounds.parse()?),
        _ => Err("usage: bench [ROUNDS] | bench ours CASE THREADS".into()),
    }
}
