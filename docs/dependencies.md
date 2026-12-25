# Dependencies

- `rayon` `=1.12.0`: the worker pool that the caller's `ThreadPool` and the crate's lazy shared
  pool run on ([threading.md](threading.md)). Without it each pass would start its own threads,
  which costs tens of microseconds each, up to six passes a frame. The version is pinned exactly.
  It brings `rayon-core`, `crossbeam-deque`, `crossbeam-epoch`, `crossbeam-utils` and `either`;
  nothing else is a dependency.
  It is optional, behind the default-on `rayon` feature. Without it the crate has no dependency,
  `ThreadPool` keeps its API and starts no thread, and every call runs on the calling thread.
  CI builds and tests both and compares their output bytes.

Everything else is the standard library: the SIMD tiers are `std::arch` intrinsics
([safety.md](safety.md)), and `sin` is the crate's own port (`src/sin.rs`, notices in `NOTICE`).

- CI fetches the dependencies once in the image's toolchain stage, then builds with `--locked`
  and `CARGO_NET_OFFLINE=true`, so a dependency added by mistake fails the build.
- The fuzz crate (`tests/fuzz`, its own workspace) also depends on `libfuzzer-sys`; it is not part
  of the library ([fuzzing.md](fuzzing.md)).
- The gate uses ffmpeg with zscale (zimg) and libjxl's `ssimulacra2`; the bench uses ffmpeg with
  zscale only. Both are in the CI image only (`.github/ci/Dockerfile`, [gate.md](gate.md),
  [benchmarks.md](benchmarks.md)).
