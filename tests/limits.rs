//! `max_alloc` and the cancel flag bound the time of `Scaler::new`, not only its memory.
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::channel;
use std::time::Duration;
use yuvscale::{ChromaLoc, Error, Filter, Limits, Scaler, Spec};

/// A caller that raises `max_pixels` and relies on `max_alloc`, with the cancel flag already set:
/// the call must return, whatever the source size says.
#[test]
fn a_huge_source_is_refused_at_once() {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let spec = Spec {
            src: (1 << 62, 1),
            dst: (1, 1),
            depth: 8,
            filter: Filter::Lanczos3,
            chroma: ChromaLoc::Left,
            dst_chroma: ChromaLoc::Left,
        };
        let limits = Limits {
            max_pixels: u64::MAX,
            ..Limits::default()
        };
        let _ = tx.send(Scaler::new(&spec, &limits, &AtomicBool::new(true)).err());
    });
    let got = rx.recv_timeout(Duration::from_secs(10));
    assert!(
        matches!(got, Ok(Some(Error::AllocLimit { .. } | Error::Cancelled))),
        "{got:?}"
    );
}
