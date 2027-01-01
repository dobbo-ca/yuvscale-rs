//! Every thread count, and a caller's pool, gives the bytes of one thread on frames of the real
//! sizes, with the real band size (the unit test `thread_counts_give_the_same_bytes` uses tiny
//! bands on small frames).
use std::sync::atomic::AtomicBool;
use yuvscale::{ChromaLoc, Filter, Frame420, Frame420Mut, Limits, Scaler, Spec, ThreadPool};

fn planes((w, h): (usize, usize), seed: u32) -> [Vec<u16>; 3] {
    let mut s = seed;
    let mut p = |n: usize| -> Vec<u16> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 22) as u16
            })
            .collect()
    };
    let c = w.div_ceil(2) * h.div_ceil(2);
    [p(w * h), p(c), p(c)]
}

/// FNV-1a of the samples of `p`: CI compares the printed digests of the builds with and without
/// the `rayon` feature.
fn digest(p: &[Vec<u16>; 3]) -> u64 {
    p.iter().flatten().fold(0xcbf2_9ce4_8422_2325, |h, &v| {
        (h ^ u64::from(v)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn real_sizes_same_bytes_at_every_thread_count() {
    let off = AtomicBool::new(false);
    let pool = ThreadPool::new(3).unwrap();
    for (src, dst, chroma, dst_chroma) in [
        ((1280, 720), (640, 360), ChromaLoc::Left, ChromaLoc::Left),
        ((1920, 1080), (1280, 720), ChromaLoc::Top, ChromaLoc::Left),
        (
            (721, 1281),
            (720, 1280),
            ChromaLoc::TopLeft,
            ChromaLoc::TopLeft,
        ),
    ] {
        for depth in [8, 10] {
            let sp = Spec {
                src,
                dst,
                depth,
                filter: Filter::Lanczos3,
                chroma,
                dst_chroma,
            };
            let s = planes(src, 99);
            let mut sc = Scaler::new(&sp, &Limits::default(), &off).unwrap();
            let cs = [src.0, src.0.div_ceil(2), src.0.div_ceil(2)];
            let cd = [dst.0, dst.0.div_ceil(2), dst.0.div_ceil(2)];
            let mut out = |threads, pool: Option<&ThreadPool>| {
                let mut d = planes(dst, 1);
                let [a, b, c] = &mut d;
                let mut f = Frame420Mut {
                    planes: [&mut a[..], &mut b[..], &mut c[..]],
                    strides: cd,
                    w: dst.0,
                    h: dst.1,
                };
                let l = Limits {
                    max_threads: threads,
                    pool: pool.cloned(),
                    ..Limits::default()
                };
                let fs = Frame420 {
                    planes: [&s[0][..], &s[1][..], &s[2][..]],
                    strides: cs,
                    w: src.0,
                    h: src.1,
                };
                sc.scale(&mut f, &fs, &l, &off).unwrap();
                d
            };
            let want = out(1, None);
            println!("digest={:016x}", digest(&want));
            for threads in [2, 3, 4, 7] {
                assert!(
                    out(threads, None) == want,
                    "{sp:?}: {threads} threads differ"
                );
            }
            assert!(out(4, Some(&pool)) == want, "{sp:?}: caller pool differs");
        }
    }
}

/// A `scale` call on a rayon worker of the caller runs no other job of the caller before it
/// returns. One worker runs the frames one after the other, so the lock is always free; if `scale`
/// ran the next frame inside this one, `lock` in place of `try_lock` would deadlock.
#[cfg(feature = "rayon")]
#[test]
fn a_call_on_a_rayon_worker_runs_no_other_job() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let off = AtomicBool::new(false);
    let sp = Spec {
        src: (1280, 720),
        dst: (640, 360),
        depth: 8,
        filter: Filter::Lanczos3,
        chroma: ChromaLoc::Left,
        dst_chroma: ChromaLoc::Left,
    };
    let s = planes(sp.src, 99);
    let callers = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for pool in [None, Some(ThreadPool::new(3).unwrap())] {
        let l = Limits {
            max_threads: 4,
            pool,
            ..Limits::default()
        };
        let sc = Mutex::new(Scaler::new(&sp, &l, &off).unwrap());
        let nested = AtomicUsize::new(0);
        callers.scope(|scope| {
            for _ in 0..50 {
                scope.spawn(|_| {
                    let Ok(mut sc) = sc.try_lock() else {
                        nested.fetch_add(1, Ordering::Relaxed);
                        return;
                    };
                    let mut d = planes(sp.dst, 1);
                    let [a, b, c] = &mut d;
                    let mut f = Frame420Mut {
                        planes: [&mut a[..], &mut b[..], &mut c[..]],
                        strides: [640, 320, 320],
                        w: 640,
                        h: 360,
                    };
                    let fs = Frame420 {
                        planes: [&s[0][..], &s[1][..], &s[2][..]],
                        strides: [1280, 640, 640],
                        w: 1280,
                        h: 720,
                    };
                    sc.scale(&mut f, &fs, &l, &off).unwrap();
                });
            }
        });
        assert_eq!(
            nested.into_inner(),
            0,
            "frames started inside another frame's scale call, caller pool: {}",
            l.pool.is_some()
        );
    }
}
