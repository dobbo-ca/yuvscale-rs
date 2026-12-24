# Testing

A `/ci` comment on a PR starts CI (`.github/workflows/pr.yml`): the jobs of `ci.yml` and a Semgrep
scan, reported as the `ci` status on the PR head. Docs-only changes skip `ci.yml`, and a fork PR
needs `/ci <head sha>`. All jobs run on GitHub-hosted runners and, except Semgrep, are built from
`.github/ci/Dockerfile`:

- `test` (`ubuntu-24.04`): `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D
  warnings`, then `cargo test` on the detected SIMD tier (AVX2) and with `YUVSCALE_SIMD=scalar`.
  After each, and once with `YUVSCALE_SIMD=avx2` (that run alone: AVX2 is the best x86_64 tier),
  `simd_tier_in_use` runs with `--nocapture`, so the log shows the tier each run used.
- `arm64` (`ubuntu-24.04-arm`, every `/ci`): clippy as above (the NEON module is compiled only on
  aarch64), then `cargo test` on NEON and with `YUVSCALE_SIMD=scalar`. No fmt check; `test` has it.
- `gate`: the scaler gate below, on every `/ci`.
- `gate-clips`: the gate on real clips (`gate-clips.yml`), by dispatch and weekly.

`fuzz.yml` fuzzes weekly: [fuzzing.md](fuzzing.md). `bench.yml` times yuvscale against zscale by
dispatch, not as a check: [benchmarks.md](benchmarks.md).

## Unit tests

| Test | Where | What |
|---|---|---|
| `kernel_values` | `src/taps.rs` | both kernels at points worked out by hand: `lanczos3(0.5) = 6 / pi^2`, `spline36(0.5) = 91/152`, `spline36(1.5) = -9/76`, `spline36(2.5) = 3/152`, zeros at the integers |
| `hand_computed_rows` | `src/taps.rs` | whole Q14 tap rows against values worked out by hand from zimg's formulas (normalisation, mirroring at the edge, error diffusion), for both filters |
| `rows_sum_fit_and_bound` | `src/taps.rs` | every row sums to `2^14`, reads inside the source, has its largest `abs(c)` positive (ratios up to 32:1; above that the clamped kernel tail can make a negative edge tap the largest, where this crate follows zimg 3.0.5), and `sum abs(c) <= 2^15` (so the biased `i32` sum stays within `2^30`); all size pairs up to 64 and a spread up to 65536, luma and chroma geometry (siting kept, centre to left, bottom to centre), both filters. It prints the largest `sum abs(c)` |
| `close_to_std` | `src/sin.rs` | the crate's `sin` within a few ulp of the platform's over `[-3 pi, 3 pi]` |
| `narrow_rounds_half_to_even` | `src/lib.rs` | the 16-bit to 8-bit narrowing |
| `constant_planes_stay_constant` | `src/scaler.rs` | constant planes stay exactly constant: sizes with both, one or no axis changed, odd sizes, both filters, `u8`, `u16` at depth 8 (above 255 loads as 255) and depth 10 (above 1023 clamps) |
| `identity_is_exact` | `src/scaler.rs` | target = source copies byte for byte (8 and 10 bit, odd and even, out-of-range `u16`), and the target's row padding is untouched |
| `one_axis_equal_is_one_pass` | `src/scaler.rs` | with one dimension equal, each output row (or column) equals that row scaled alone as a one-row (one-column) frame |
| `within_f64_model_bound` | `src/scaler.rs`, `src/model.rs` | every output within the bound of the f64 model, computed from the actual taps: per pass `gain * e_in + quant * x_max + 0.5` (the largest `sum abs(c) / 2^14` of a row, the largest `sum abs(c / 2^14 - w)` of a row, the rounding), plus the narrowing at depth 8. It prints the largest gap and the bound per case |
| `every_siting_pair_within_f64_model_bound` | `src/scaler.rs` | the same bound for all 36 source and target siting pairs, kept and converted, on even, odd and one-axis-equal sizes, both filters and depths |
| `siting_change_at_identity` | `src/scaler.rs` | same size: a kept siting copies every plane byte for byte; a changed siting copies luma byte for byte and resamples exactly the chroma axes whose origin changes (centre to left: shift -0.25 horizontally, vertical skipped), within the f64 model's bound |
| `constant_planes_every_siting_pair` | `src/scaler.rs` | constant planes stay exactly constant for every siting pair |
| `from_h273_maps_every_code` | `src/lib.rs` | H.273 codes 0 to 5 map to the six sitings, every other code is `None`; each siting's chroma origin |
| `spec_errors`, `frame_errors_leave_dst_untouched` | `src/scaler.rs` | `Upscale` on either axis; `Invalid` for zero sizes, depth, `u8` at depth 10, strides, short buffers, overflow, a frame that does not match the spec; the target untouched |
| `limits_at_the_boundary` | `src/scaler.rs` | `max_pixels` and `max_alloc` at the boundary (the need in `AllocLimit::got` passes, one byte less does not), a kept `Scaler` held to each call's limits, refused calls leave the target untouched |
| `cancel` | `src/scaler.rs` | a pre-set flag returns `Cancelled` with the target untouched; a test hook fails the Nth check, and every check of a call (one per output row of every pass) cancels it |
| `pass_order` | `src/scaler.rs` | zimg's pass-order rule |
| `thread_counts_give_the_same_bytes` | `src/scaler.rs` | 1, 0, 2, 3, 4 and 7 threads, and 4 threads on a caller's `ThreadPool`, give the bytes of one thread, padding included: 60 random size pairs up to 90, both filters, random siting pairs, `u8` and `u16` at depth 8, `u16` at depth 10 (test builds use bands of 64 multiply-adds, so small frames split); 1 and 0 threads hand nothing to a pool; a pass hands it at most `threads - 1` tasks |
| `cancel_with_threads` | `src/scaler.rs` | a `Scaler` built with a clear flag, then `scale` at 4 threads with a set flag: the pass hands bands to the pool, returns `Cancelled`, and the target is untouched |
| `real_sizes_same_bytes_at_every_thread_count` | `tests/threads.rs` | 2, 3, 4 and 7 threads, and 4 threads on a caller's `ThreadPool`, give the bytes of one thread at the real band size: 1280x720 to 640x360, 1920x1080 to 1280x720 (top to left siting), 721x1281 to 720x1280, depths 8 and 10 |
| `shared_pool_is_lazy` | `tests/shared_pool.rs` (own test binary) | the shared pool is not built by a tiny frame, by `max_threads: 1` or by a call with a caller's pool, and is built by a 1280x720 call at 4 threads without one |
| `scaler_allocates_within_reported_need` | `tests/alloc.rs` | a counting global allocator: `Scaler::new` plus `scale` at 1 and 4 threads peaks within the need it reports in `AllocLimit::got` (plus 64 KiB for pool tasks and the harness; a 1280x720 call at 4 threads first starts the shared pool), and a call refused at `max_alloc` 0 allocates under 64 KiB; 1080p, odd, tall and wide shapes |
| `second_scale_allocates_nothing` | `tests/alloc.rs` | at one thread a second `scale` on the same `Scaler` makes no allocator call |
| `passes_match_scalar` | `src/simd/mod.rs` | the vertical and horizontal pass of every SIMD tier the host has (the test fails on x86_64 without AVX2 or aarch64 without NEON) give the scalar `i32` sum, bit for bit: widths 1 to 70, 1 to 16 vertical and 1 to 40 horizontal taps, random strides, unaligned starts and tap positions, taps over the whole `i16` range (wrapping included), random, all-0, all-max and mixed-extreme samples, `u8`, `u16` with the depth-8 load (above 255 included) and `u16` as it is; the count each returns is the whole steps that fit, and outputs past it are untouched |
| `tiers_match_scalar` | `src/scaler.rs` | whole frames through every pass on each SIMD tier and on scalar give the same bytes, padding included: 400 random size pairs 1 to 70 (both, one or no axis changed, either pass order), both filters, random siting pairs, `u8` and `u16` at depth 8 and `u16` at depth 10, with 0, the maximum and out-of-range `u16` mixed in, row padding 0 to 19 |
| `simd_tier_in_use` | `src/simd/mod.rs` | prints the tier (`--nocapture`); fails when `YUVSCALE_SIMD` asked for a tier that is not in use (`scalar`, `avx2` on x86_64, `avx512`, which has no tier yet), or when no tier runs on a host that has one |

## The scaler gate

[gate.md](gate.md): yuvscale against zscale (and, for odd-size chroma, against the f64 model)
frame by frame, on synthetic fixtures in `gate` (828 cases: every siting, siting conversions,
odd sizes, full range) and on real clips in `gate-clips`; the floors, the legs, the clips and
their licence check, and the artifacts.
