#![no_main]
use libfuzzer_sys::fuzz_target;
use std::sync::atomic::AtomicBool;
use yuvscale::{ChromaLoc, Error, Filter, Frame420, Frame420Mut, Limits, Sample, Scaler, Spec};

const SITINGS: [ChromaLoc; 6] = [
    ChromaLoc::Left,
    ChromaLoc::Center,
    ChromaLoc::TopLeft,
    ChromaLoc::Top,
    ChromaLoc::BottomLeft,
    ChromaLoc::Bottom,
];

/// A sample type built from fuzz bytes.
trait Px: Sample + PartialEq + std::fmt::Debug {
    const U8: bool;
    /// The target's fill, so a write into its padding shows.
    const FILL: Self;
    fn from_bytes(a: u8, b: u8) -> Self;
}

impl Px for u8 {
    const U8: bool = true;
    const FILL: u8 = 0xEE;
    fn from_bytes(a: u8, _: u8) -> u8 {
        a
    }
}

impl Px for u16 {
    const U8: bool = false;
    const FILL: u16 = 0xEEEE;
    fn from_bytes(a: u8, b: u8) -> u16 {
        u16::from_le_bytes([a, b])
    }
}

/// The three planes of a `w x h` frame with `pad` samples of padding per row (none after the
/// last row), filled by `f`, and their strides.
fn planes<S: Px>(
    (w, h): (usize, usize),
    pad: usize,
    mut f: impl FnMut() -> S,
) -> ([Vec<S>; 3], [usize; 3]) {
    let c = (w.div_ceil(2), h.div_ceil(2));
    let dims = [(w, h), c, c];
    let strides = dims.map(|(pw, _)| pw + pad);
    let p = std::array::from_fn(|i| {
        let (pw, ph) = dims[i];
        (0..(ph - 1) * strides[i] + pw).map(|_| f()).collect()
    });
    (p, strides)
}

/// Scales a source built from `rest` into a target filled with `FILL`. Returns the target, whose
/// padding (and, after an error, every sample) is checked untouched.
fn run<S: Px>(
    spec: &Spec,
    limits: &Limits,
    (sp, dp): (usize, usize),
    rest: &[u8],
) -> Result<[Vec<S>; 3], Error> {
    let mut bytes = rest.iter().copied().cycle();
    let mut byte = || bytes.next().unwrap_or(0);
    let (src, ss) = planes(spec.src, sp, || {
        let a = byte();
        S::from_bytes(a, byte())
    });
    let (mut dst, ds) = planes(spec.dst, dp, || S::FILL);
    let off = AtomicBool::new(false);
    let r = Scaler::new(spec, limits, &off).and_then(|mut sc| {
        let s = Frame420 {
            planes: [src[0].as_slice(), src[1].as_slice(), src[2].as_slice()],
            strides: ss,
            w: spec.src.0,
            h: spec.src.1,
        };
        let [a, b, c] = &mut dst;
        let mut d = Frame420Mut {
            planes: [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice()],
            strides: ds,
            w: spec.dst.0,
            h: spec.dst.1,
        };
        sc.scale(&mut d, &s, limits, &off)
    });
    let cw = spec.dst.0.div_ceil(2);
    for (p, (&stride, pw)) in dst.iter().zip(ds.iter().zip([spec.dst.0, cw, cw])) {
        for (i, &v) in p.iter().enumerate() {
            if r.is_err() || i % stride >= pw {
                assert_eq!(v, S::FILL, "target written at {i} ({r:?})");
            }
        }
    }
    r.map(|()| dst)
}

/// The detected tier at 1 thread (`limits`) and at 4 threads, and the scalar code, give the same
/// result and bytes, and the result is `Ok` or the error the arguments call for.
fn check<S: Px>(spec: &Spec, limits: &Limits, pads: (usize, usize), rest: &[u8]) {
    let tier = run::<S>(spec, limits, pads, rest);
    let four = Limits {
        max_threads: 4,
        ..limits.clone()
    };
    assert!(
        run::<S>(spec, &four, pads, rest) == tier,
        "4 threads differ from 1"
    );
    yuvscale::force_scalar(true);
    let scalar = run::<S>(spec, limits, pads, rest);
    yuvscale::force_scalar(false);
    assert!(tier == scalar, "tier differs from scalar");
    let ((w, h), (dw, dh)) = (spec.src, spec.dst);
    let upscale = dw > w || dh > h;
    let pixels = limits.max_pixels < (w * h) as u64;
    let alloc = limits.max_alloc < Limits::default().max_alloc;
    let depth = S::U8 && spec.depth != 8;
    match tier {
        Ok(_) => assert!(!upscale && !pixels && !depth),
        Err(Error::Upscale) => assert!(upscale),
        Err(Error::PixelLimit { .. }) => assert!(!upscale && pixels),
        Err(Error::AllocLimit { .. }) => assert!(!upscale && !pixels && alloc),
        Err(Error::Invalid(_)) => assert!(!upscale && !pixels && depth),
        Err(e) => panic!("unexpected {e:?}"),
    }
}

/// A runner without a SIMD tier would fuzz only the scalar code: fail instead.
fn check_tier() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let scalar = std::env::var_os("YUVSCALE_SIMD").is_some_and(|v| v == "scalar");
        assert!(scalar || yuvscale::tier() != "generic", "no SIMD tier");
        eprintln!("tier: {}", yuvscale::tier());
    });
}

// data = [w][h][dw][dh][pads][mode][mode2][samples...]. w, h: the byte mod 130, plus 1; dw, dh:
// the byte mod (w + 2) (or h + 2), plus 1, so up to two past the source (an upscale); pads: the
// source's row padding in the low nibble, the target's in the high one; mode: bit 0 `u16` (else
// `u8`), bit 1 depth 10 (else 8; `u8` at depth 10 is an error), bit 2 spline36 (else Lanczos-3),
// bits 3 to 7 the source siting (mod 6); mode2: bits 0 to 2 the target siting (mod 6), bits 3 to 5
// a small `max_alloc` (that value times 1024) when bit 7 is set, bit 6 `max_pixels` one below the
// source. The samples cycle through the rest (two bytes per `u16`, so every value comes up).
fuzz_target!(|data: &[u8]| {
    check_tier();
    let Some((&[w, h, dw, dh, pads, mode, mode2], rest)) = data.split_first_chunk::<7>() else {
        return;
    };
    let (w, h) = (usize::from(w) % 130 + 1, usize::from(h) % 130 + 1);
    let (dw, dh) = (usize::from(dw) % (w + 2) + 1, usize::from(dh) % (h + 2) + 1);
    let spec = Spec {
        src: (w, h),
        dst: (dw, dh),
        depth: if mode & 2 == 0 { 8 } else { 10 },
        filter: if mode & 4 == 0 {
            Filter::Lanczos3
        } else {
            Filter::Spline36
        },
        chroma: SITINGS[usize::from(mode >> 3) % 6],
        dst_chroma: SITINGS[usize::from(mode2 & 7) % 6],
    };
    let mut limits = Limits {
        max_threads: 1,
        ..Limits::default()
    };
    if mode2 & 0x40 != 0 {
        limits.max_pixels = (w * h) as u64 - 1;
    }
    if mode2 & 0x80 != 0 {
        limits.max_alloc = usize::from(mode2 & 0x38) << 7;
    }
    let pads = (usize::from(pads & 15), usize::from(pads >> 4));
    if mode & 1 == 0 {
        check::<u8>(&spec, &limits, pads, rest);
    } else {
        check::<u16>(&spec, &limits, pads, rest);
    }
});
