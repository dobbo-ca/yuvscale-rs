//! The crate's shared pool is lazy: it is built only by a call with `max_threads` above 1, no pool
//! of its own and work for a second thread. This is its own test binary with one test, so no
//! other test has built the pool first.
#![cfg(feature = "rayon")]
use std::sync::atomic::AtomicBool;
use yuvscale::{
    ChromaLoc, Filter, Frame420, Frame420Mut, Limits, ThreadPool, scale, shared_pool_started,
};

/// Scales a flat `src` frame to `dst` with `l`.
fn run(src: (usize, usize), dst: (usize, usize), l: &Limits) {
    let (cs, cd) = (src.0.div_ceil(2), dst.0.div_ceil(2));
    let (y, c) = (
        vec![100u8; src.0 * src.1],
        vec![128u8; cs * src.1.div_ceil(2)],
    );
    let mut o = [
        dst.0 * dst.1,
        cd * dst.1.div_ceil(2),
        cd * dst.1.div_ceil(2),
    ]
    .map(|n| vec![0u8; n]);
    let [a, b, cr] = &mut o;
    let mut d = Frame420Mut {
        planes: [&mut a[..], &mut b[..], &mut cr[..]],
        strides: [dst.0, cd, cd],
        w: dst.0,
        h: dst.1,
    };
    let s = Frame420 {
        planes: [&y[..], &c[..], &c[..]],
        strides: [src.0, cs, cs],
        w: src.0,
        h: src.1,
    };
    let cancel = AtomicBool::new(false);
    scale(&mut d, &s, 8, Filter::Lanczos3, ChromaLoc::Left, l, &cancel).unwrap();
}

#[test]
fn shared_pool_is_lazy() {
    let big = ((1280, 720), (640, 360));
    let threads = Limits {
        max_threads: 4,
        ..Limits::default()
    };
    // A tiny frame has no work for a second thread.
    run((4, 4), (2, 2), &threads);
    assert!(!shared_pool_started(), "tiny frame");
    run(
        big.0,
        big.1,
        &Limits {
            max_threads: 1,
            ..Limits::default()
        },
    );
    assert!(!shared_pool_started(), "max_threads 1");
    run(
        big.0,
        big.1,
        &Limits {
            pool: Some(ThreadPool::new(2).unwrap()),
            ..threads.clone()
        },
    );
    assert!(!shared_pool_started(), "caller pool");
    run(big.0, big.1, &threads);
    assert!(shared_pool_started(), "max_threads 4, no pool");
}
