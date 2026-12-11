//! A counting global allocator: a `Scaler` allocates no more than the need it reports in
//! `AllocLimit::got`, at 1 and 4 threads, and a refused one allocates (almost) nothing; a second
//! `scale` on the same `Scaler` at one thread makes no allocator call.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use yuvscale::{ChromaLoc, Error, Filter, Frame420, Frame420Mut, Limits, Scaler, Spec};

// Live bytes and their peak, over all threads: worker allocations count too.
static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
// The counters are global, so the tests of this file run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

// Allocator calls made by the current thread. A const-initialised `Cell<u64>` has no destructor
// and no lazy setup, so touching it inside the allocator allocates nothing.
thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
}

struct Counting;

fn grow(n: u64) {
    let live = LIVE.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(live, Relaxed);
    let _ = CALLS.try_with(|c| c.set(c.get() + 1));
}

// SAFETY: forwards every call to `System` unchanged; the counters are atomics and a
// thread-local `Cell`, which neither allocate nor panic.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        grow(l.size() as u64);
        // SAFETY: the caller's contract for `alloc` is passed through.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        grow(l.size() as u64);
        // SAFETY: the caller's contract for `alloc_zeroed` is passed through.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as u64, Relaxed);
        // SAFETY: `p` and `l` come from the caller's matching `alloc`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        LIVE.fetch_sub(l.size() as u64, Relaxed);
        grow(n as u64);
        // SAFETY: the caller's contract for `realloc` is passed through.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Room for the tasks handed to the pool and the test harness.
const SLACK: u64 = 1 << 16;
static NO_CANCEL: AtomicBool = AtomicBool::new(false);

type Planes = ([Vec<u16>; 3], [usize; 3]);

/// The most bytes live at once above the level at the start, while `f` runs, on any thread.
fn peak_live<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let base = LIVE.load(Relaxed);
    PEAK.store(base, Relaxed);
    let r = f();
    (r, PEAK.load(Relaxed) - base)
}

fn lim(max_alloc: u64, max_threads: usize) -> Limits {
    Limits {
        max_alloc: max_alloc as usize,
        max_pixels: u64::MAX,
        max_threads,
        ..Limits::default()
    }
}

/// Owned 4:2:0 planes of `w x h`, no padding, filled with a pattern.
fn planes((w, h): (usize, usize)) -> Planes {
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let p = |n: usize| (0..n).map(|i| (i * 7 % 1024) as u16).collect();
    ([p(w * h), p(cw * ch), p(cw * ch)], [w, cw, cw])
}

fn spec(src: (usize, usize), dst: (usize, usize)) -> Spec {
    Spec {
        src,
        dst,
        depth: 10,
        filter: Filter::Lanczos3,
        chroma: ChromaLoc::Left,
        dst_chroma: ChromaLoc::Left,
    }
}

/// `sc.scale` from `src` into `dst`, with `l`.
fn scale(
    sc: &mut Scaler,
    sp: &Spec,
    dst: &mut Planes,
    src: &Planes,
    l: &Limits,
) -> Result<(), Error> {
    let [a, b, c] = &mut dst.0;
    let mut d = Frame420Mut {
        planes: [&mut a[..], &mut b[..], &mut c[..]],
        strides: dst.1,
        w: sp.dst.0,
        h: sp.dst.1,
    };
    let s = Frame420 {
        planes: [&src.0[0][..], &src.0[1][..], &src.0[2][..]],
        strides: src.1,
        w: sp.src.0,
        h: sp.src.1,
    };
    sc.scale(&mut d, &s, l, &NO_CANCEL)
}

/// `Scaler::new` then `scale`, with `l`.
fn new_and_scale(sp: &Spec, dst: &mut Planes, src: &Planes, l: &Limits) -> Result<(), Error> {
    scale(&mut Scaler::new(sp, l, &NO_CANCEL)?, sp, dst, src, l)
}

#[test]
fn scaler_allocates_within_reported_need() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let shapes = [
        ((1920, 1080), (1280, 720)),
        ((1281, 721), (640, 360)),
        ((64, 2000), (32, 100)),
        ((3000, 8), (1000, 8)),
    ];
    // Read YUVSCALE_SIMD and the CPU count, and start the shared pool and its workers' own state,
    // once before measuring (1280x720 has work for a second thread at the real band size).
    let warm = spec((1280, 720), (640, 360));
    let (mut wd, ws) = (planes(warm.dst), planes(warm.src));
    new_and_scale(&warm, &mut wd, &ws, &lim(1 << 28, 4)).unwrap();
    for threads in [1, 4] {
        for (s, d) in shapes {
            let sp = spec(s, d);
            let (src, mut dst) = (planes(s), planes(d));
            let (probe, refused) =
                peak_live(|| new_and_scale(&sp, &mut dst, &src, &lim(0, threads)));
            let Err(Error::AllocLimit { got, .. }) = probe else {
                panic!("{probe:?}")
            };
            assert!(refused < SLACK, "refused call allocated {refused}");
            let (r, used) = peak_live(|| new_and_scale(&sp, &mut dst, &src, &lim(got, threads)));
            r.unwrap();
            assert!(
                used <= got + SLACK,
                "{s:?} to {d:?}, {threads} threads: peak {used}, need {got}"
            );
        }
    }
}

/// At one thread a second `scale` on the same `Scaler` makes no allocator call.
#[test]
fn second_scale_allocates_nothing() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let sp = spec((640, 360), (426, 240));
    let (src, mut dst) = (planes(sp.src), planes(sp.dst));
    let l = lim(1 << 28, 1);
    let mut sc = Scaler::new(&sp, &l, &NO_CANCEL).unwrap();
    let mut call = || scale(&mut sc, &sp, &mut dst, &src, &l);
    call().unwrap();
    let before = CALLS.with(Cell::get);
    let r = call();
    let calls = CALLS.with(Cell::get) - before;
    assert_eq!(r, Ok(()));
    assert_eq!(calls, 0, "{calls} allocator calls in the second scale");
}
