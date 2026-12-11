# Fuzzing

`tests/fuzz/` is a cargo-fuzz crate (run with `--fuzz-dir tests/fuzz`), its own workspace with its
own `Cargo.lock`, so only it depends on `libfuzzer-sys`. cargo-fuzz builds the library with
`--cfg fuzzing`, which adds two hooks that exist only there: `yuvscale::force_scalar(bool)` and
`yuvscale::fuzz_taps(&Spec)`.

| Target | Input | Checks |
|---|---|---|
| `scale` | `[w][h][dw][dh][pads][mode][mode2][samples...]`: sizes 1 to 130, targets up to two past the source, row padding 0 to 15 on each side (none after the last row, so every buffer is the shortest allowed), `u8` or `u16`, depth 8 or 10, both filters, every source and target siting, and optionally `max_pixels` one below the source or a `max_alloc` of 0 to 7 KiB. The samples cycle through the rest of the input, two bytes per `u16`, so every value comes up | `Ok`, or the error the arguments call for (`Upscale`, `PixelLimit`, `AllocLimit`, `Invalid` for `u8` at depth 10, and nothing else); the target's row padding untouched, and every sample untouched after an error; the same result and bytes at 4 threads as at 1, and with `force_scalar(true)`, so the detected tier is held to the scalar code |
| `taps` | `[sw: 2][sh: 2][dw: 2][dh: 2][mode][mode2]`: source sizes 1 to 65536, targets 1 to the source, both filters, every siting pair | every tap row of every axis that is not copied (luma, chroma with the siting pair) fits the source, reads inside it, sums to `2^14` and keeps `sum abs(c) <= 2^15` |

`scale` fails at its first input if the runner has no SIMD tier (unless `YUVSCALE_SIMD=scalar`),
so a leg cannot quietly fuzz only the scalar code; it prints the tier.

`fuzz.yml` runs weekly (Wednesday 05:41 UTC) and by dispatch, 10 minutes per target (the
`max_total_time` input changes it), with `-timeout=10 -rss_limit_mb=2048 -malloc_limit_mb=512`:

| Job | Runner | Targets | Tier |
|---|---|---|---|
| `fuzz` | `ubuntu-24.04` | `scale`, `taps` | the best the runner has (AVX2) |
| `fuzz-arm64` | `ubuntu-24.04-arm` | `scale` | NEON |

There is no `YUVSCALE_SIMD=avx2` leg: AVX2 is the best x86_64 tier, so it would fuzz the same
code. A new run waits for the one before it. Both jobs build the `fuzz` stage of
`.github/ci/Dockerfile` (nightly and cargo-fuzz 0.13.1) and run it with `docker run`, so a
BuildKit cache hit cannot skip the fuzzing. A crash is uploaded as the `crashers-<target>`
artifact (`crashers-scale-arm64` for the arm64 job).

Seeds (`tests/fuzz/seeds/<target>`, printable bytes):

- `scale/seed-10bit`: `O$0 !K!`, 80x37 to 49x33, `u16` depth 10, Lanczos-3, top to centre,
  padding 1 and 2: three AVX2 steps and a tail per vertical row.
- `scale/seed-8bit-u8`: `O$?Cp40`, 80x37 to 64x29, `u8`, spline36, left kept, target padding 7.
- `scale/seed-upscale`: `AACA K!`, 66x66 to 68x66, which must be `Upscale`.
- `taps/seed-12337`: `0000aaaaKA`, 12337x12337 to 256x256, spline36, centre to bottom.

`scale` runs every input at 1 thread and at 4 threads and requires the same result and bytes. A
fuzzing build splits a pass into bands of 64 multiply-adds (not `2^18`), so these small frames run
on several threads ([threading.md](threading.md)).

Run one locally (nightly and cargo-fuzz installed):

```sh
cargo +nightly fuzz run --fuzz-dir tests/fuzz scale tests/fuzz/corpus/scale tests/fuzz/seeds/scale
```
