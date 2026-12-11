# Performance

How to call this crate for speed. Measured numbers are in [benchmarks.md](benchmarks.md).

## Calling

- Build a `Scaler` once per size pair and siting and keep it: `Scaler::new` builds the tap tables
  and the intermediate plane, and `scale` reuses them for every frame. The one-call
  `yuvscale::scale` builds them every time.
- Keep one `Scaler` per worker; `scale` takes `&mut self`.
- `Limits::max_threads` (default: the CPU count) splits each pass into bands
  ([threading.md](threading.md)). A caller that already runs one frame per core (several
  `Scaler`s on their own threads) should pass `max_threads: 1`: the frames then run side by side
  with no pool task per pass, and at one thread `scale` allocates nothing and touches no pool.
- The SIMD tier is detected once per process: AVX2 on x86_64, NEON on aarch64
  ([safety.md](safety.md)). `YUVSCALE_SIMD=scalar` is for testing only.

## Build

No flags are needed: the AVX2 kernels are compiled with `#[target_feature]` and picked at run
time, so the default build runs everywhere and uses AVX2 where the CPU has it. A dependent crate's
release profile applies to this code; `lto = "fat"` and `codegen-units = 1` let the passes inline
across the crate boundary. `panic = "abort"` is fine: the crate does not panic on any input.

## Targets

From design.md section 12: GitHub-hosted x86_64 runner, 10-bit, Lanczos-3, one thread. They are
targets for the bench to confirm, not merge gates.

| Case | Scalar | AVX2 |
|---|---|---|
| 1920x1080 to 1280x720 | <= 40 ms | <= 8 ms |
| 3840x2160 to 1920x1080 | <= 120 ms | <= 25 ms |
| 1280x720 to 640x360 | <= 10 ms | <= 2 ms |

At 4 threads a 1080p frame should take under 3 ms. Against zscale at `-filter_threads 1` on the
same runner, the aim is at most 1.5 times its time. The horizontal AVX2 pass does one output at a
time (safety.md); summing four outputs together is the next step if the bench misses the AVX2
targets, and an AVX-512 tier only if it beats AVX2 by 10% or more (design.md section 9).
