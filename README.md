# yuvscale-rs

Downscaler for planar Y'CbCr 4:2:0 video frames, 8-bit and 10-bit, in pure Rust; the only dependency
is `rayon`. MIT licensed.

Status: first release in progress. This version has the two-pass kernel for depth 8 (`u8` or
`u16` samples) and depth 10 (`u16`), scalar, AVX2 and NEON, every tier bit-exact with scalar,
both filters, all six chroma sitings and siting conversion, held to ffmpeg's `zscale` by the CI
gate (odd sizes: luma against zscale on 4:4:4 frames, chroma against the crate's f64 model),
and band threading with the same bytes at every thread count. The plan is in
[docs/design.md](docs/design.md) (section 14).

- Separable Lanczos-3 or spline36, the definitions of zimg (the library behind ffmpeg's `zscale`).
- Chroma siting taken from the source (all six H.273 locations) and kept or resampled to another
  siting in the same pass; odd sizes supported.
- Downscale only: a larger target is an error. No range, matrix or transfer change; the only clamp
  is to the code range, so HLG and PQ overshoots survive.
- Integer arithmetic that follows zimg's, aiming at bit-exact output against `zscale`. A CI gate
  holds every frame to PSNR >= 50 dB per plane and SSIMULACRA2 >= 90 against it.
- Every call takes resource limits and a cancel flag, as in
  [raster-rs](https://github.com/dobbo-ca/raster-rs).

First users: a video transcoder and its independent verification gate (`vidcopy-rs`, `vidgate-rs`).

## Use

Build a `Scaler` once per size pair and call `scale` per frame (at one thread it allocates nothing per frame; the first frame of the process reads `YUVSCALE_SIMD` once),
or call `yuvscale::scale` once. Each pass runs in bands on up to `Limits::max_threads` threads
(default: the CPU count) on a kept pool: the caller's `Limits::pool`, else a lazy shared one;
`max_threads: 1` spawns no thread. The output is the same at every count. The crate documentation
has an example.

| Type | What |
|---|---|
| `Frame420`, `Frame420Mut` | borrowed planes Y, Cb, Cr with strides in samples; chroma is `ceil(w / 2) x ceil(h / 2)` |
| `Spec` | source and target luma sizes, depth (8 or 10), `Filter`, source and target `ChromaLoc` (`chroma`, `dst_chroma`) |
| `ChromaLoc` | the six H.273 sitings; `ChromaLoc::from_h273(code)` |
| `Scaler` | the taps and the intermediate plane of one `Spec` |
| `Limits` | `max_pixels`, `max_alloc`, `max_threads`, `pool` ([docs/limits.md](docs/limits.md)) |
| `ThreadPool` | worker threads a caller keeps and passes in `Limits::pool` |
| `Filter` | `Lanczos3` (the default, picked by the gate) or `Spline36` |
| `Error` | `Invalid`, `Upscale`, `PixelLimit`, `AllocLimit`, `OutOfMemory`, `Cancelled` |

The SIMD tier (AVX2 on x86_64, NEON on aarch64) is detected once; `yuvscale::tier()` names the
one in use, and `YUVSCALE_SIMD=scalar` forces scalar ([docs/safety.md](docs/safety.md)).

A caller that rounds a long side to an even number must round a tie down: `1281x721` to
`1280x720` is a downscale, to `1282x720` an upscale, which fails.

## Dependencies

`rayon` `=1.12.0`, pinned exactly: the worker pool for band threading. It is optional, behind the
default-on `rayon` feature; with `default-features = false` every call runs on the calling thread
and the output bytes are the same. Nothing else; the gate and bench tools are in the CI image only
([docs/dependencies.md](docs/dependencies.md)).

## Docs

- [docs/design.md](docs/design.md): decisions, geometry, arithmetic, the gate, the plan.
- [docs/limits.md](docs/limits.md): resource limits, errors and cancellation.
- [docs/testing.md](docs/testing.md): the unit tests and the CI jobs.
- [docs/gate.md](docs/gate.md): the scaler gate against zscale, its cases, clips and artifacts.
- [docs/safety.md](docs/safety.md): the SIMD tiers, their dispatch, why they equal scalar, and
  every `unsafe`.
- [docs/fuzzing.md](docs/fuzzing.md): the fuzz targets and the weekly fuzz job.
- [docs/threading.md](docs/threading.md): bands, threads, and why the bytes do not depend on them.
- [docs/performance.md](docs/performance.md): how to call and build the crate for speed, and the
  targets.
- [docs/benchmarks.md](docs/benchmarks.md): `bench.yml`, yuvscale against zscale, and the numbers.
- [docs/dependencies.md](docs/dependencies.md): `rayon`, and what the CI image uses.

`NOTICE` holds the fdlibm and musl notices for the port of `sin` in `src/sin.rs`.
