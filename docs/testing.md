# Testing

CI (`.github/workflows/ci.yml`) has two jobs, both on GitHub-hosted `ubuntu-24.04` runners, both
built from `.github/ci/Dockerfile`:

- `test`: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test`.
- `gate`: the scaler gate below, on every PR.

## Unit tests

| Test | Where | What |
|---|---|---|
| `kernel_values` | `src/taps.rs` | both kernels at points worked out by hand: `lanczos3(0.5) = 6 / pi^2`, `spline36(0.5) = 91/152`, `spline36(1.5) = -9/76`, `spline36(2.5) = 3/152`, zeros at the integers |
| `hand_computed_rows` | `src/taps.rs` | whole Q14 tap rows against values worked out by hand from zimg's formulas (normalisation, mirroring at the edge, error diffusion), for both filters |
| `rows_sum_fit_and_bound` | `src/taps.rs` | every row sums to `2^14`, reads inside the source, has its largest `abs(c)` positive (ratios up to 32:1; above that the clamped kernel tail can make a negative edge tap the largest, where this crate follows zimg 3.0.5), and `sum abs(c) <= 2^15` (so the biased `i32` sum stays within `2^30`); all size pairs up to 64 and a spread up to 65536, luma and chroma geometry, both filters. It prints the largest `sum abs(c)` |
| `close_to_std` | `src/sin.rs` | the crate's `sin` within a few ulp of the platform's over `[-3 pi, 3 pi]` |
| `narrow_rounds_half_to_even` | `src/lib.rs` | the 16-bit to 8-bit narrowing |
| `constant_planes_stay_constant` | `src/scaler.rs` | constant planes stay exactly constant: sizes with both, one or no axis changed, odd sizes, both filters, `u8`, `u16` at depth 8 (above 255 loads as 255) and depth 10 (above 1023 clamps) |
| `identity_is_exact` | `src/scaler.rs` | target = source copies byte for byte (8 and 10 bit, odd and even, out-of-range `u16`), and the target's row padding is untouched |
| `one_axis_equal_is_one_pass` | `src/scaler.rs` | with one dimension equal, each output row (or column) equals that row scaled alone as a one-row (one-column) frame |
| `within_f64_model_bound` | `src/scaler.rs`, `src/model.rs` | every output within the bound of the f64 model, computed from the actual taps: per pass `gain * e_in + quant * x_max + 0.5` (the largest `sum abs(c) / 2^14` of a row, the largest `sum abs(c / 2^14 - w)` of a row, the rounding), plus the narrowing at depth 8. It prints the largest gap and the bound per case |
| `spec_errors`, `frame_errors_leave_dst_untouched` | `src/scaler.rs` | `Upscale` on either axis; `Invalid` for zero sizes, depth, `u8` at depth 10, strides, short buffers, overflow, a frame that does not match the spec; the target untouched |
| `limits_at_the_boundary` | `src/scaler.rs` | `max_pixels` and `max_alloc` at the boundary (the need in `AllocLimit::got` passes, one byte less does not), a kept `Scaler` held to each call's limits, refused calls leave the target untouched |
| `cancel` | `src/scaler.rs` | a pre-set flag returns `Cancelled` with the target untouched; a test hook fails the Nth check, and every check of a call (one per output row of every pass) cancels it |
| `pass_order` | `src/scaler.rs` | zimg's pass-order rule |

## The scaler gate

`tests/gate/gate.sh` runs in the `gate` image (`FROM debian:trixie`: ffmpeg 7.1, zscale with zimg
3.0.5, `ssimulacra2` built from libjxl v0.11.1) with the `examples/gate` binary built in the
bookworm toolchain stage. The log and the job summary print the ffmpeg and zimg versions, and the
gate first scores one frame against itself with `ssimulacra2` (it must be 100 to three decimals).

- Fixtures (made in CI by ffmpeg, nothing committed), 8 moving frames each: `zoneplate` (every
  frequency up to Nyquist), `testsrc2`, `mandelbrot`, noise by `geq` (every code value, 0 and the
  maximum), `gradients` and a one-pixel checkerboard of 0 and the maximum. Each as 8-bit SDR
  (`yuv420p`), 10-bit SDR (`yuv420p10le`) and 10-bit HLG (converted by zscale to
  `arib-std-b67`, BT.2020, limited range, with the input tags set).
- Sizes: 1280x720 to 640x360, 1280x360 (one axis equal) and 1280x720 (identity); 1920x1080 to
  1280x720 and 640x360; 3840x2160 to 1920x1080; 1080x1920 to 720x1280; 1922x1082 to 1920x1080.
  Both filters, `Left` siting: 288 cases.
- Per case: yuvscale (`gate scale`) and zscale
  (`-filter_threads 1`, `dither=none`, `chromalin=left:chromal=left`, limited range in and out)
  scale the same raw frames. Floors: PSNR (ffmpeg `psnr`) >= 50 dB for each plane of every frame
  (identical frames are `inf`, a pass) and SSIMULACRA2 >= 90 for every frame (both sides turned
  into 16-bit RGB PPMs by the same zscale command); identity must be byte-equal to the source and
  to zscale. Reported, not a floor: the share of identical samples and the largest difference per
  plane (`gate cmp`).
- An upscale request must fail with yuvscale's `Upscale` error.
- Any miss, a missing case or a failed command fails the job. The summary also reports the default
  filter by the rule of `docs/design.md` section 10 (Lanczos-3 if all its cases pass).
- Output: `summary.md` (also the job summary) and `cases.tsv`, uploaded as the `gate-report`
  artifact (text only, 14 days).

Run it locally with `docker buildx build -f .github/ci/Dockerfile --target gate -t yuvscale-gate
--load .` and `docker run --rm -v "$PWD/gate-out:/out" yuvscale-gate`.
