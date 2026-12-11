#![no_main]
use libfuzzer_sys::fuzz_target;
use yuvscale::{ChromaLoc, Filter, Spec};

const SITINGS: [ChromaLoc; 6] = [
    ChromaLoc::Left,
    ChromaLoc::Center,
    ChromaLoc::TopLeft,
    ChromaLoc::Top,
    ChromaLoc::BottomLeft,
    ChromaLoc::Bottom,
];

// data = [sw: 2][sh: 2][dw: 2][dh: 2][mode][mode2], sizes little-endian. Source sizes 1 to 65536,
// targets 1 to the source. Every tap row of every axis (luma, chroma with the siting pair) sums to
// 2^14, reads inside the source and keeps `sum |c| <= 2^15` (`yuvscale::fuzz_taps`, fuzzing
// builds only).
fuzz_target!(|data: &[u8]| {
    let Some((&[a, b, c, d, e, f, g, h, mode, mode2], _)) = data.split_first_chunk::<10>() else {
        return;
    };
    let size = |lo, hi| usize::from(u16::from_le_bytes([lo, hi])) + 1;
    let (sw, sh) = (size(a, b), size(c, d));
    let (dw, dh) = ((size(e, f) - 1) % sw + 1, (size(g, h) - 1) % sh + 1);
    let spec = Spec {
        src: (sw, sh),
        dst: (dw, dh),
        depth: 10,
        filter: if mode & 1 == 0 {
            Filter::Lanczos3
        } else {
            Filter::Spline36
        },
        chroma: SITINGS[usize::from(mode >> 1) % 6],
        dst_chroma: SITINGS[usize::from(mode2) % 6],
    };
    if let Err(e) = yuvscale::fuzz_taps(&spec) {
        panic!("{spec:?}: {e}");
    }
});
