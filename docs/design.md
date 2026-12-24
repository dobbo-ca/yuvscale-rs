# yuvscale-rs design

Status: design, 2026-12-10. No code yet. This note fixes what the first release does, how it is
checked, and the order of the pull requests.

yuvscale-rs downscales planar Y'CbCr 4:2:0 frames, 8-bit or 10-bit, in pure Rust. Its first users
are a video transcoder and its independent verification gate (planned crates `vidcopy-rs` and
`vidgate-rs`). Its output is held to ffmpeg's `zscale` filter (the zimg library) by a CI gate.

## Decisions

| # | Decision | Why |
|---|---|---|
| 1 | Planar 4:2:0 only; `u8` samples at depth 8, `u16` samples at depth 8 or 10 | That is what the decoders give and the encoders take; one kernel serves all three |
| 2 | Downscale only: each target dimension at most the source's (equal allowed per dimension). A larger one is `Error::Upscale` | The users never upscale; no upscale path means no untested one |
| 3 | No range change, no colour conversion, no transfer change. The only clamp is to `[0, 2^depth - 1]` | Keeps HLG and PQ overshoots and super-whites; it is what zscale does with equal input and output formats |
| 4 | Scale in the coded (non-linear) domain, the same for SDR, HLG and PQ | The oracle does exactly this; linear-light scaling would need the transfer and would not match it |
| 5 | Two filters, Lanczos-3 and spline36, both with zimg's definitions | The gate compares each with zscale using the same filter |
| 6 | Default filter: Lanczos-3, unless it fails the gate where spline36 passes | Sharper; the rule is mechanical (section 10) |
| 7 | Chroma siting in and out, six values each (H.273 types 0 to 5); the output siting may differ from the input's, in the same pass, also at the same size | The users keep left and top-left and resample every other known siting to left, which AV1 can signal (section 4) |
| 8 | zimg's sample-position maths, including chroma offsets and edge mirroring | Needed to match zscale to within rounding |
| 9 | zimg's integer path: Q14 `i16` taps with zimg's error diffusion, `i32` sums, `u16` intermediate at the working depth (16 for 8-bit input, 10 for 10-bit) | Bit-exact with zscale is the aim, not just "close" |
| 10 | Pass order per plane by zimg's cost rule (vertical first for equal ratios) | The intermediate is rounded, so the order changes output bits |
| 11 | Odd sizes supported: chroma plane `ceil(luma / 2)`, chroma extent exactly half the luma extent | Sources can be odd. zimg refuses odd 4:2:0, so odd luma is checked by zscale on a 4:4:4 frame, and odd chroma only by an f64 model |
| 12 | Taps built in f64 with the crate's own `sin`, so they are the same on every target | One tap table everywhere: x86_64 and aarch64 give the same bytes |
| 13 | Integer kernels only; scalar, AVX2 and NEON tiers, every tier bit-exact with scalar | Tests compare tiers byte for byte |
| 14 | A `Scaler` built once per size pair (taps, buffers), reused per frame | Per frame it allocates nothing at one thread |
| 15 | raster-rs's `Limits`, `Error`, cancel flag, thread pool, SIMD dispatch, CI and docs layout | Proven there; one pattern across the crates |

## 1. Users and sizes

- The transcoder scales each decoded frame to a size rule of its own (a capped short side). The
  verification gate scales the same source frames with this crate to build its reference.
- So a scaler bug would sit in both the copy and its reference, and the verification gate could not
  see it. The gate in this repo (section 10), against an outside implementation, is the check that
  catches it. That is why it aims at bit-exactness and not only at a quality floor.
- Requests seen:

| Source | Target | Note |
|---|---|---|
| 1280x720 | 640x360 | the first end-to-end input, 8-bit |
| 1920x1080 | 1280x720, 640x360 | |
| 3840x2160 | 1920x1080 | 10-bit HLG phone video |
| 1080x1920 | 720x1280 | portrait |
| odd, for example 1281x721 | 1280x720 | an odd short side is scaled by one pixel |
| any | the same size | allowed; returns the input exactly when the siting is unchanged |
| any, siting 1, 3, 4 or 5 | the same size, siting 0 | luma copied exactly, chroma resampled (section 4) |

- A one-pixel scale (721 to 720) resamples every pixel; it is not a crop. Expect a very slight
  softening, as with zscale.
- Size rule: a caller that rounds a long side to an even number rounds a tie down. Golden vector:
  a 1281x720 source with short side 720 gives 1280x720, not 1282x720 (`1281 * 720 / 720` is 1281;
  rounding it up to 1282 asks for an upscale).
- Invariant: the target width and height are each at most the source's. This crate enforces it
  (`Error::Upscale`); the callers and their rate test tool assert it too.
- The scaled frame feeds statistics computed later (for example an RPU rewriter that recomputes
  per-frame min, average and max). Being bit-exact with zscale lets those be checked against
  zscale-scaled frames too.

## 2. Scope

In:

- Planar 4:2:0, progressive frames. Luma `w x h`, each chroma plane `ceil(w / 2) x ceil(h / 2)`.
- Sample types: `u8` (depth 8), `u16` (depth 8 or 10). Input and output have the same type and depth.
  `u16` at depth 8 is there because AV1 encoder images hold `u16` at every depth.
- Target `1 <= dst_w <= src_w`, `1 <= dst_h <= src_h`. One dimension may be equal while the other
  shrinks. Both equal with the siting unchanged: the planes are copied byte for byte. Both equal
  with a siting change: luma is copied byte for byte and chroma is resampled.
- `u16` samples above `2^depth - 1` are not rejected (that would cost a pass). At depth 8 they are
  loaded as `min(v, 255)`; at depth 10 they go in as they are. Every resized plane is clamped to the
  code range. An identity copy (same size, same siting) returns the input byte for byte,
  out-of-range values included.

Out (each is an error or simply not offered):

| Not done | Instead |
|---|---|
| Upscale | `Error::Upscale` |
| 4:2:2, 4:4:4, grey, alpha | not offered |
| 12-bit and 16-bit | not offered; the kernel has room for 12 if needed later |
| Range change, matrix or transfer conversion, tone mapping | not offered |
| Interlaced and field siting | not offered; frames are progressive |
| Other filters, Lanczos with other tap counts | not offered |

## 3. Filters

Both have support 3 (radius in source samples at a 1:1 scale), as in zimg's `filter.cpp`.

| Filter | Kernel `f(x)`, `x = abs(x)` |
|---|---|
| Lanczos-3 | `sinc(x) * sinc(x / 3)` for `x < 3`, else 0; `sinc(x) = sin(pi x) / (pi x)`, `sinc(0) = 1` |
| spline36 | `x < 1`: `poly3(x, 1, -3/209, -453/209, 13/11)`; `1 <= x < 2`: `poly3(x - 1, 0, -156/209, 270/209, -6/11)`; `2 <= x < 3`: `poly3(x - 2, 0, 26/209, -45/209, 1/11)`; else 0 |

`poly3(t, c0, c1, c2, c3) = c0 + t * (c1 + t * (c2 + t * c3))`, evaluated in that order (Rust never
fuses a multiply and add, so the doubles match zimg's on x86_64).

On downscale the kernel is stretched by `1 / step` (`step` = the scale ratio), so a 2:1 downscale
uses 12 taps per output and 1080 to 720 uses 10.

`sin` is the crate's own (a port of the fdlibm/musl kernel, with the small argument range this
needs), not the platform's, so the taps do not depend on the libm or on FMA contraction.
`NOTICE` keeps the fdlibm (SunPro) notice and musl's MIT text for this port (section 13).

## 4. Geometry and chroma siting

### Siting

| `ChromaLoc` | H.273 `chroma_sample_loc_type` | AV1 `chroma_sample_position` | ffmpeg / zscale name | Horizontal | Vertical |
|---|---|---|---|---|---|
| `Left` | 0 | 1 (vertical) | `left` | left | center |
| `Center` | 1 | - | `center` | center | center |
| `TopLeft` | 2 | 2 (colocated) | `topleft` | left | top |
| `Top` | 3 | - | `top` | center | top |
| `BottomLeft` | 4 | - | `bottomleft` | left | bottom |
| `Bottom` | 5 | - | `bottom` | center | bottom |

- Unknown siting (H.264/H.265 with no chroma location info, AV1 position 0): pass `Left` in and
  out, so the samples are kept with no shift. H.264 and H.265 infer type 0 when it is absent, and
  zscale treats unspecified as left too.
- `ChromaLoc::from_h273(u8) -> Option<ChromaLoc>` maps the code. ffmpeg's `AVChromaLocation` is the
  H.273 code plus 1.
- AV1 can signal only `Left` and `TopLeft`. The users' rule for an AV1 copy:

| Source siting (H.273) | Siting in | Siting out | AV1 copy signals |
|---|---|---|---|
| 0 (left) | `Left` | `Left` | 1 (vertical) |
| 2 (top-left) | `TopLeft` | `TopLeft` | 2 (colocated) |
| 1, 3, 4, 5 | that siting | `Left`, resampled in the same pass, also at the same size | 1 (vertical) |
| unspecified | `Left` | `Left` (samples kept) | 0 (unknown) |

- A known siting is never written as unknown: players then assume left and shift chroma by half a
  sample.
- The verification gate checks the signalled siting against this rule and uses the same target
  siting in its own reference scale. HEVC copies will keep the source siting in the VUI; for this
  crate that is siting in = siting out.
- The rule lives in the callers, documented here; the crate has no helper for it. A shared helper
  would put a rule bug in both the copy and its reference, where the gate could not see it.

### Positions (what zimg's `graphbuilder.cpp` and `filter.cpp` do)

Per plane and axis, all in f64, in this order:

- `n_s`, `n_d`: source and target samples of the plane on this axis.
- `a_s`, `a_d`: the active extent. Luma: `n`. Chroma: the luma size times 0.5 (so 360.5 for a
  721-pixel luma side).
- `o_s`, `o_d`: the active origin. Luma 0. Chroma: `+0.25` for left (horizontal) or top
  (vertical) siting, `-0.25` for bottom, 0 for center. (zimg: offset `-0.5 + 0.5 * 0.5` for left
  and top, `0.5 - 0.5 * 0.5` for bottom, subtracted from the origin.) `o_s` comes from the source
  siting and `o_d` from the target siting, which may differ.
- `r = a_d / a_s`; `shift = o_s - o_d / r`; `width = a_s * (n_d / a_d)`.
- `scale = n_d / width`; `step = min(scale, 1)`; `support = 3 / step`;
  `taps = max(2 * ceil(support), 1)`.
- For output `i`: `pos = (i + 0.5) / scale + shift`;
  `begin = round_halfup(pos - taps / 2) + 0.5`, where `round_halfup(v)` is
  `floor(v + 0.49999999999999994)` for `v >= 0` and `floor(v + 0.5)` below 0.
- `total` = the sum of `f((begin + j - pos) * step)` over `j < taps`, before any mirroring.
- For each `j`: `x = begin + j`; mirror once (`x < 0`: `-x`; `x >= n_s`: `2 n_s - x`); clamp to
  `[0, next_below(n_s)]`; `k = floor(x)`; `w[k] += f((x - pos) * step) / total`, in `j` order.

So the edges are half-sample symmetric (sample -1 reads sample 0), as in zimg. With even sizes,
luma has `shift = 0` and left-sited chroma has `shift = 0.25 - 0.25 / r`. Center to left at the
same size has `shift = -0.25` horizontally and 0 vertically.

An axis is skipped (copied) when `n_s == n_d`, `a_s == a_d` and `shift == 0`. zimg's `resize.cpp`
skips such an axis too (no size change, shift 0), so identity with an unchanged siting is exact on
both sides. With a siting change at the same size, luma has shift 0 on both axes and is copied (no
luma pass); each chroma axis whose offset changes is resampled. zscale does not pass such a frame
through: ffmpeg compares the chroma location along with the sizes.

## 5. Arithmetic

### Taps

Each output row of weights is quantised left to right with zimg's error diffusion:
`t = w[k] * 16384 - e`, `c = round_ties_even(t)` as `i16`, `e = c - t`. Then `16384 - sum(c)` is
added to the first tap with the largest `|c|`. Every row sums to exactly `2^14`.

Rows are stored at one width per axis (the widest row), each starting at `left`, clamped so the row
fits the source; the extra taps are 0. Zero taps carry the diffusion error unchanged, so the padding
does not change any tap.

### Passes

Working depth `D` and input `x`:

| Samples | `x` fed to the first pass | Working max `M` | Output |
|---|---|---|---|
| depth 8, `u8` | `v << 8` | 65535 | `min(255, round_ties_even(y / 256))` |
| depth 8, `u16` | `min(v, 255) << 8` | 65535 | as above, stored as `u16` |
| depth 10 | `v` | 1023 | `y` |

Each pass, for each output sample: `acc = sum(c_k * (x_k - 32768))` in `i32`;
`y = ((acc + 8192) >> 14) + 32768`, clamped to `[0, M]`. Because the taps sum to `2^14` this equals
`floor((sum(c_k * x_k) + 8192) / 16384)`. The bias lets 16-bit samples sit in `i16` lanes
(`pmaddwd`, `vmlal_s16`). The intermediate plane is `u16` at depth `D`, so the first pass rounds
and clamps too. This is zimg's `resize_impl` arithmetic and its depth-8 path (limited-range 8-bit is
widened to 16 bits by a left shift, resized, then narrowed with dither "none", which rounds half to
even).

Overflow: the sum of `|c|` stays near 1.3 x `2^14` (to be confirmed by the test) for both filters at any downscale, so
`|acc| < 2^30`. A unit test checks the bound for every size pair up to 4096 and sampled pairs up to
65536. The scalar code uses wrapping `i32` operations, so even a broken bound cannot panic, and the
SIMD tiers wrap the same way.

### Pass order

Per plane, with `xs = n_d / width` on each axis (zimg's `resize.cpp`): horizontal first when
`max(xs, 1) * 2 + xs * max(ys, 1) < max(ys, 1) + ys * max(xs, 1) * 2`, else vertical first. For a
downscale with equal ratios this is vertical first: the slower horizontal pass then runs on the
fewer (target) rows. We follow it because the rounded intermediate makes the order visible in the
output.

### Determinism

- Taps: f64 `+ - * /`, `floor`, `ceil`, `round_ties_even` and the crate's `sin` only; no FMA. Same
  on every target. A golden test hashes the tap tables of a fixed size list on x86_64 and aarch64.
- Kernels: integers only. Every SIMD tier equals scalar for every input. Every thread count gives the
  same bytes.

## 6. zimg behaviours: matched and not

Matched (zimg 3.0.5, the version the gate runs): the filter definitions; support, tap count and
positions; `round_halfup`; one mirror then clamp at edges; normalisation before mirroring; Q14 `i16`
taps with error diffusion and the residual on the first tap with the largest `|c|`; the `i32` biased
sum with `+8192 >> 14`; the intermediate rounded and clamped to the working depth; the per-plane pass
order; skipping an unchanged axis; 8-bit through 16 bits with round-half-even narrowing; 10-bit at
depth 10; chroma offsets for all six sitings, in and out, including a change of siting (one
shift formula with per-side offsets); full-range 8-bit (when input and output are both full
range at the same depth, zimg reinterprets them as limited, so it takes the same integer path).

The residual tap: zimg 3.0.5 compares `abs(c)` with the signed running value, master compares
`abs(c)` with `abs` of it. Both pick the first tap with the largest `|c|` when that tap is positive,
which it is for these two filters up to 32:1; a tap test checks it (section 11). At extreme ratios
(a target of 1 or 2 samples from a source above about 128) the clamped kernel tail makes a negative
edge tap the largest, so 3.0.5 and master put the residual on different taps there; this crate
follows 3.0.5.

| Not matched | Why | Expected effect against zscale |
|---|---|---|
| `sin`: ours, zimg uses the platform libm | same taps on every target | a tap can differ by 1 (of 16384) when a product lands on a rounding tie; a few samples 1 LSB off, PSNR far above 60 dB |
| Odd 4:2:0 sizes: zimg refuses them ("not divisible"); it refuses odd sizes only for subsampled planes | sources can be odd | odd luma is checked by zscale on a 4:4:4 frame (luma geometry does not depend on chroma). Odd chroma (active extent `w / 2` over `ceil(w / 2)` samples) is the one geometry with no outside oracle: only the f64 model checks it |
| ffmpeg's slice threads give each slice fractional source positions | ours are per whole frame | none: the oracle runs with `-filter_threads 1` |
| zimg built for aarch64 may contract FMAs in its tap maths | ours never does | none: the oracle runs on x86_64 |
| Field parity offsets, other filters, f32/f16 paths | out of scope | none for the cases we serve |

Verified by reading 3.0.5: `get_scale_offset` gives scale `1/256`, offset 0 for limited 16-bit to
8-bit, luma and chroma. zimg's x86 integer kernels (AVX2 `vpmaddwd`, `i32` sums, `+8192 >> 14`,
clamp) equal its C path.

## 7. API

```rust
pub trait Sample: Copy + sealed::Sealed {} // u8, u16

pub enum Filter { Lanczos3, Spline36 }      // Default: the gate's pick (section 10)
pub enum ChromaLoc { Left, Center, TopLeft, Top, BottomLeft, Bottom }

/// Borrowed 4:2:0 frame. `w`, `h` are luma; chroma is `ceil(w/2) x ceil(h/2)`.
/// Strides in samples, per plane (Y, Cb, Cr).
pub struct Frame420<'a, S: Sample> { pub planes: [&'a [S]; 3], pub strides: [usize; 3], pub w: usize, pub h: usize }
pub struct Frame420Mut<'a, S: Sample> { pub planes: [&'a mut [S]; 3], pub strides: [usize; 3], pub w: usize, pub h: usize }

/// `chroma`: the source siting. `dst_chroma`: the target siting (equal to `chroma` to keep it).
pub struct Spec { pub src: (usize, usize), pub dst: (usize, usize), pub depth: u32, pub filter: Filter,
                  pub chroma: ChromaLoc, pub dst_chroma: ChromaLoc }

pub struct Scaler { /* taps per plane and axis, pass order, kept buffers */ }
impl Scaler {
    pub fn new(spec: &Spec, limits: &Limits, cancel: &AtomicBool) -> Result<Scaler, Error>;
    pub fn scale<S: Sample>(&mut self, dst: &mut Frame420Mut<'_, S>, src: &Frame420<'_, S>,
                            limits: &Limits, cancel: &AtomicBool) -> Result<(), Error>;
}

/// One call: `Scaler::new` then `scale`, keeping the siting (`dst_chroma = chroma`).
pub fn scale<S: Sample>(dst: &mut Frame420Mut<'_, S>, src: &Frame420<'_, S>, depth: u32,
                        filter: Filter, chroma: ChromaLoc, limits: &Limits, cancel: &AtomicBool)
                        -> Result<(), Error>;

pub fn tier() -> &'static str; // "avx512", "avx2", "neon", "generic"
```

- Input is borrowed; output is the caller's buffer (as in raster-rs). Nothing is returned but the
  result.
- A siting change is asked for through `Spec::dst_chroma` and a `Scaler`; the one-call `scale` keeps
  the siting.
- `scale` checks the frames against the `Spec` (sizes, depth for the sample type: `u8` needs 8),
  every stride (`>= ` plane width) and every buffer length (`stride * (rows - 1) + width`, checked
  arithmetic), before it writes anything.
- `Scaler` keeps the intermediate plane and row buffers between calls. Keep one per worker; `scale`
  takes `&mut self`.
- Queries and plain-value helpers (`tier`, `ChromaLoc::from_h273`) take no `Limits`, as in raster-rs.
- No `unwrap`, `expect`, `panic` or indexing that can panic in non-test code (clippy denies the first
  three, as raster-rs does). An unavailable forced SIMD tier is not a panic (section 9).

## 8. Limits, errors, cancel

Copied from raster-rs (`src/limits.rs`, `src/error.rs`, `docs/limits.md`), minus `max_output`:

| Field | Unit | Default | Over it |
|---|---|---|---|
| `max_pixels` | luma pixels of the source (never smaller than the target) | `1 << 26` | `Error::PixelLimit` |
| `max_alloc` | bytes of working memory, all threads | `1 << 28` | `Error::AllocLimit` |
| `max_threads` | threads, the calling one included; 0 is 1 | `available_parallelism()`, 1 if unknown | uses fewer |
| `pool` | `Option<ThreadPool>` | `None`: the lazy shared pool | - |

- `max_output` is dropped: the output is never larger than the input, which `max_pixels` already caps.
  There is no separate maximum width or height: `max_pixels` and `max_alloc` bound every buffer, and
  all size arithmetic is checked.
- `max_alloc` covers the tap tables, the intermediate plane (`u16`, `src_w x dst_h` or
  `dst_w x src_h`, with row slack) and one padded row buffer per running band. The need is computed
  up front from the sizes and the thread count; a call over it is refused before anything is
  allocated, and `got` carries the need. Allocation uses `try_reserve`; a refusal is
  `Error::OutOfMemory`. A kept buffer counts at its capacity.
- Default use: 3840x2160 to 1920x1080 needs about 9 MiB.

```rust
pub enum Error {
    Invalid(&'static str),            // bad frame, stride, length, depth, zero size, overflow
    Upscale,                          // a target dimension above the source's
    PixelLimit { got: u64, max: u64 },
    AllocLimit { got: u64, max: u64 },
    OutOfMemory,
    Cancelled,
}
```

- No call writes to `dst` once an argument or limit error is returned.
- `cancel` is read before every output row of every pass, by every thread, and in `Scaler::new`
  before every tap row. After `Error::Cancelled` the target can be partly written.
- A `cancel-hook` test feature (as raster-rs) fails the Nth check, for the mid-call tests.

## 9. Threading and SIMD

### Threading (raster-rs `src/parallel.rs`, `docs/threading.md`)

- `rayon` pinned exactly (`=1.12.0`), the only dependency. A caller's `ThreadPool` wins; else a
  lazy shared pool (`OnceLock`), built by the first call that has work for a second thread.
  `max_threads: 1` spawns nothing and touches no pool.
- Each pass of each plane splits its output rows into bands of at least about 32 us of work (output
  samples times taps). A pass finishes before the next starts. Bands write disjoint rows, so the
  bytes never depend on the thread count.

### SIMD (raster-rs `src/simd/`, `docs/safety.md`)

| Tier | Vertical pass | Horizontal pass |
|---|---|---|
| scalar | reference, always built | reference |
| AVX2 | 16 columns per step: two rows interleaved, `vpmaddwd` with a tap pair, `i32` sums | per output, taps in 16-lane chunks, 4 outputs summed together (not done in PR 3: one output at a time) |
| NEON | 8 columns per step, `vmlal_s16` | per output, 8-lane chunks |
| AVX-512 | only if the bench shows it beats AVX2 by 10% or more | same rule |

- Loaders widen `u8` (`<< 8`), load `u16` at depth 8 as `min(v, 255) << 8`, or read `u16` at
  depth 10 as it is, then flip the top bit (the `- 32768` bias). Storers clamp to `u16` at `M` or
  narrow to `u8` with round-half-even. The scalar code is the same arithmetic.
- The horizontal pass reads rows with 16 samples of slack: the intermediate is allocated with it,
  and source rows (when horizontal runs first) are first copied into a padded row buffer, which
  also widens `u8`. PR 3 does not pad: the horizontal pass uses masked taps that read to the end
  of the plane instead (see `docs/safety.md`).
- Detected once, best first. `YUVSCALE_SIMD=scalar` forces scalar, `avx2` caps x86_64 at AVX2,
  `avx512` asks for AVX-512. Unlike raster-rs, a tier the CPU lacks is not a panic: the crate runs the
  best tier it has, and the test `simd_tier_in_use` fails when the asked tier is not in use.
- Kernels are safe `#[target_feature]` fns; `unsafe` only in dispatch (after detection) and in
  load/store helpers that take array refs, as in raster-rs.

## 10. Scaler gate (CI)

Per frame, yuvscale's output against zscale with the same filter and the same source and target
sitings. GitHub-hosted runners only (`ubuntu-24.04`, x86_64).

### Pass rule

| Check | Floor |
|---|---|
| PSNR, each plane, every frame (ffmpeg `psnr` filter) | >= 50 dB (identical frames report `inf`, a pass) |
| SSIMULACRA2, every frame, minimum over the run | >= 90 |
| Upscale request | the gate binary must exit with `Error::Upscale` |

Reported (not a floor): share of identical samples and the largest difference per plane, per case.
Expected: identical except rare 1 LSB samples. PR1 spends at most one day explaining 8-bit and
10-bit even-size differences; any still unexplained after that go to section 15, and PR1 merges if
the floors pass.

### Tools (in the gate's Docker stages)

- The `oracle` stage is `FROM debian:trixie`, not the raster-rs toolchain base
  (`rust:1.99.1-bookworm` ships ffmpeg 5.1 and zimg 3.0.4). It has ffmpeg 7.1 with zscale
  (zimg 3.0.5) from apt, and libjxl's `ssimulacra2` (BSD-3) built from a pinned release tag with
  devtools on. The log prints `ffmpeg -version` and the zimg version.
- The `gate` stage is `FROM oracle` and copies in the `examples/gate` binary built in the bookworm
  stage (a bookworm binary runs on trixie's newer glibc).
- `ssimulacra2` reads 16-bit PPM with no image library (PNG would need libpng at libjxl's configure
  time). The gate first scores one frame against itself and requires 100.
- `examples/gate.rs`: reads raw frames, runs yuvscale, writes raw frames. With `--reference` it runs
  the f64 model instead (odd-size chroma). `gate y444` writes the luma plane into a 4:4:4 frame
  with neutral chroma (128 or 512), for the odd-size zscale leg, whose result is compared on the
  Y plane. With an upscale size it must fail. Details in `docs/gate.md`.
- `tests/gate/gate.sh`: makes fixtures, runs both sides, collects the numbers, writes the job
  summary and the crops. It runs inside the image with `docker run`, so the crops can be uploaded.

### Fixtures

Synthetic (every PR; made in CI by ffmpeg, nothing committed, no licence questions), 8 frames each,
moving:

| Source | Why |
|---|---|
| `zoneplate` | every frequency and phase: aliasing and ringing |
| `testsrc2` | hard edges, text, colour bars |
| `mandelbrot` | fine detail |
| noise via `geq` on the planes | every code value, 0 and max: the clamps |
| `gradients` | smooth ramps: DC and banding |
| one-pixel checkerboard | worst overshoot at the code limits |

- SDR: 8-bit `yuv420p` and 10-bit `yuv420p10le`. HLG: the same sources converted by zscale to
  `transfer=arib-std-b67`, BT.2020, 10-bit limited range. Lavfi frames carry no transfer or
  primaries, and zimg will not convert from unspecified ones, so the input tags are set:

```sh
ffmpeg -nostdin -v error -f lavfi -i "zoneplate=s=1920x1080" -frames:v 8 \
  -vf "format=gbrp,zscale=transferin=709:primariesin=709:transfer=arib-std-b67:primaries=2020:matrix=2020_ncl:range=limited:chromal=left,format=yuv420p10le" \
  -f rawvideo hlg.yuv
```

  zimg also checks the target size against the subsampling, so this command fails for an odd size.
  An odd HLG (or SDR) source is made at the next even size and cropped to the odd size by a
  following `crop` filter (swscale and `crop` accept odd 4:2:0 sizes), for example
  `...,format=yuv420p10le,crop=1281:721:0:0:exact=1` on a 1282x722 source (without `exact=1`,
  `crop` rounds the size down to the subsampling).
  The default nominal peak is fine: the fixture only needs HLG-like statistics. The oracle never sees
  tags (it reads raw frames), so HLG differs only in its sample statistics, which is the point: the
  scaler must not care.
- Real clips (on `main`, by dispatch and weekly; fetched in CI only, cached by `actions/cache`
  keyed on `tests/gate/clips.toml`, which lists URL, SHA-256 and licence per file):

| Candidate | Licence | Use |
|---|---|---|
| Big Buck Bunny 1080p (Blender Foundation) | CC BY 3.0 | 8-bit SDR |
| Tears of Steel (Blender Foundation) | CC BY 3.0 | 8-bit SDR, live action |
| Netflix Open Content HDR title (for example Meridian or Sparks), a few frames of the image sequence | CC BY 4.0 as reported; the file's own licence text is checked before use | 10-bit, converted to HLG by zscale with the input tags set as above; the tags are read from the file and kept in `clips.toml` (for a PQ master `transferin=smpte2084:primariesin=2020`) |

### Sizes

| Source | Target | Leg |
|---|---|---|
| 1280x720 | 640x360 | zscale |
| 1920x1080 | 1280x720, 640x360 | zscale |
| 3840x2160 | 1920x1080 | zscale |
| 1080x1920 | 720x1280 | zscale |
| 1922x1082 | 1920x1080 | zscale (ratio near 1) |
| 1280x720 | 1280x360 | zscale (one axis equal) |
| 1280x720 | 1280x720 | zscale (identity, same siting: must be byte-equal) |
| 1920x1080, siting 1, 3, 4, 5 | 1280x720, siting 0 | zscale (siting conversion) |
| 1280x720, siting 1, 3, 4, 5 | 1280x720, siting 0 | zscale (siting conversion at identity: luma must be byte-equal, chroma held to the floors) |
| 1281x721, 1919x1079, 721x1281 | 1280x720, 1918x1078, 720x1280 | zscale on the Y plane in a 4:4:4 frame; f64 model for chroma (zimg refuses odd 4:2:0) |

Each row with no siting in its Source column runs 8-bit SDR, 10-bit SDR and 10-bit HLG, with both
filters, `Left` siting in and out. The five other sitings, kept unchanged, run on 1920x1080 to
1280x720 10-bit, both filters. The siting-conversion rows (1, 3, 4 and 5 to 0) run 10-bit SDR
and 10-bit HLG, both filters. One 8-bit full-range case runs with `rangein=full:range=full`; it
must be byte-identical too (section 6).

### Oracle commands

Scaled frames (`yuv420p` for 8-bit):

```sh
ffmpeg -nostdin -v error -filter_threads 1 \
  -f rawvideo -pix_fmt yuv420p10le -s 1920x1080 -i src.yuv \
  -vf "zscale=w=1280:h=720:filter=lanczos:param_a=3:dither=none:chromalin=left:chromal=left:rangein=limited:range=limited" \
  -f rawvideo -pix_fmt yuv420p10le oracle.yuv
```

`filter=spline36` (no `param_a`) for spline36. `chromalin`/`chromal` take `left`, `center`,
`topleft`, `top`, `bottomleft`, `bottom`. `chromalin` is the source siting and `chromal` the
target: a conversion from top is `chromalin=top:chromal=left`. Input and output pixel formats are
equal, so ffmpeg inserts no other conversion.

Odd sizes, luma: `examples/gate --y444` puts the Y plane in a 4:4:4 frame (zimg checks divisibility
only for subsampled planes), and the gate keeps the Y plane of the result:

```sh
ffmpeg -nostdin -v error -filter_threads 1 \
  -f rawvideo -pix_fmt yuv444p10le -s 1281x721 -i src444.yuv \
  -vf "zscale=w=1280:h=720:filter=lanczos:param_a=3:dither=none:rangein=limited:range=limited" \
  -f rawvideo -pix_fmt yuv444p10le oracle444.yuv
```

Same floors and the same exact-match report as the 4:2:0 cases: PSNR on the Y plane, SSIMULACRA2 on
the 4:4:4 frames (our Y and the same neutral chroma). ffmpeg 8 offers `gray`/`gray10le` to zscale,
which would do the same; trixie's 7.1 does not.

PSNR per frame and plane:

```sh
ffmpeg -nostdin -v error -f rawvideo -pix_fmt yuv420p10le -s 1280x720 -i ours.yuv \
  -f rawvideo -pix_fmt yuv420p10le -s 1280x720 -i oracle.yuv \
  -lavfi "psnr=stats_file=psnr.log" -f null -
```

SSIMULACRA2: both frames are turned into 16-bit RGB PPMs by the same ffmpeg command, then scored:

```sh
ffmpeg -nostdin -v error -f rawvideo -pix_fmt yuv420p10le -s 1280x720 -i x.yuv \
  -vf "zscale=matrixin=709:rangein=limited:chromalin=left:filter=spline36,format=gbrp16le" \
  -pix_fmt rgb48be -start_number 0 x_%04d.ppm
ssimulacra2 oracle_0000.ppm ours_0000.ppm
```

`format=gbrp16le` pins zscale's output; the pack to `rgb48be` after it is lossless.

`matrixin=2020_ncl` for HLG. The transfer is left alone, so `ssimulacra2` reads HLG values as if
they were sRGB. Both images get the same treatment, so the score compares the two scalings, not the
display. The conversion is done by the oracle tools, not by this crate.

### Worst frames

The 5 cases with a difference and the lowest SSIMULACRA2 (ties: lowest plane PSNR) are uploaded
as the `gate-worst` artifact (14 days): for the worst frame of each, a 256x256 crop of ours, zscale's and the
difference times 8, as PNGs. The crop is the window with the largest luma difference, found by
`examples/gate.rs`; the PNGs are cut by ffmpeg.

### Picking the default filter

Both filters run in every case. The default is Lanczos-3 if every Lanczos-3 case passes; else
spline36 if every spline36 case passes; else the gate fails. Both passing is expected, so in
practice the default is Lanczos-3. The gate matches each filter to zscale's own; it does not say
which looks better after encoding. That is a question for the transcoder's own quality gate, which
can switch the default with one line if it finds spline36 better.

## 11. Other tests

| Test | What |
|---|---|
| Taps | every row sums to `2^14`; indices in range; the overflow bound; the largest-`abs(c)` tap of every row is positive (ratios up to 32:1); golden hash of tap tables (x86_64 and aarch64) |
| Constant planes (DC) | any constant stays exactly constant (taps sum to `2^14`), every size, depth, filter, and every source and target siting pair |
| Identity | target = source with the siting unchanged gives the input byte for byte (8 and 10 bit, odd and even, out-of-range `u16` included) |
| Siting change at identity | same size, sitings 1, 3, 4, 5 to 0: luma byte for byte, chroma within the f64 model's bound (zscale checks it in the gate, section 10) |
| One axis equal | that axis is untouched when its chroma offset is unchanged (always for luma): equals a one-pass reference |
| f64 model | every output within a bound computed from the actual taps (each pass rounding, carried through the next pass sum of `abs(c)`, plus the tap quantisation error), not a fixed number |
| Tiers | each kernel of each tier the host has equals scalar: random, all-0 and all-max data, `u16` above 255 at depth 8, widths 1 to 70, unaligned starts, both loaders and storers |
| Golden | SHA-256 of outputs on fixed synthetic frames, same on every tier and target |
| Threads | 1, 2, 4 and 0 threads give the same bytes; a caller pool; the shared pool is not built by `max_threads: 1` (own test binary) |
| Limits | `max_pixels` and `max_alloc` at the boundary; refused calls leave `dst` untouched |
| Cancel | a pre-set flag returns `Cancelled` with `dst` untouched; a mid-call cancel (`cancel-hook`) |
| Errors | upscale on either axis is `Upscale`; bad stride, short buffer, wrong depth, zero size are `Invalid` |
| Alloc | a counting global allocator: peak within the reported need; a second `scale` on the same `Scaler` at one thread allocates nothing |

CI runs the tests on the detected tier and with `YUVSCALE_SIMD=scalar` (x86_64; with
`YUVSCALE_SIMD=avx2` only the tier check runs), and NEON and scalar on a native arm64 runner.

### Fuzzing (raster-rs `tests/fuzz`, `fuzz.yml`)

- `scale`: hostile sizes (1 to 130), target sizes up to and over the source, strides with padding,
  depth, sample type, filter, source and target siting, limits. It requires `Ok` or the expected
  error, row padding untouched, and the same bytes at 1 and 4 threads and with
  `yuvscale::force_scalar(true)` (`cfg(fuzzing)` only).
- `taps`: random size pairs up to 65536 and siting pairs; every row sums to `2^14`, indices in range,
  the overflow bound holds.
- Weekly, 10 minutes per target, best tier; plus an arm64 leg for `scale`.

## 12. Performance

Targets on a GitHub-hosted x86_64 runner, 10-bit, Lanczos-3, one thread. They are targets for the
bench to confirm, not merge gates:

| Case | Scalar | AVX2 |
|---|---|---|
| 1920x1080 to 1280x720 | <= 40 ms | <= 8 ms |
| 3840x2160 to 1920x1080 | <= 120 ms | <= 25 ms |
| 1280x720 to 640x360 | <= 10 ms | <= 2 ms |

Basis: 1080p to 720p is about 35 million multiply-adds for all three planes. At 4 threads a
1080p frame should be under 3 ms. Against zscale at `-filter_threads 1` on the same runner, aim for
at most 1.5 times its time.

`bench.yml` (as raster-rs): on push to `main` and by dispatch, not a required check. It prints the
runner's CPU model line, then ms per frame for yuvscale at 1 thread and 4 threads, the AVX2 tier at
1 thread (`YUVSCALE_SIMD=avx2`), and zscale with `-filter_threads 1` on the same frames, each
the fastest of 5 interleaved rounds. The table goes to the job summary.

## 13. CI and repo layout (copied from raster-rs)

| Piece | From raster-rs | Change |
|---|---|---|
| `.github/ci/Dockerfile` | stages `toolchain` (fetch offline), `src`, `ci`, `arm64`, `bench`; cache mounts with `sharing=locked`; touch sources before each cargo run | add `oracle` (`FROM debian:trixie`: ffmpeg 7.1, zimg 3.0.5, `ssimulacra2`) and `gate` (`FROM oracle` plus the `examples/gate` binary); no Go stages |
| `ci.yml` | `test` on every PR, `arm64` on `main` and dispatch, BuildKit with the Actions cache, pinned action SHAs | add `gate` (synthetic, every PR) and `gate-clips` (`main`, dispatch, weekly); `arm64` runs on every PR, since the NEON module only compiles there; `avx512-sde` only once an AVX-512 tier exists |
| `fuzz.yml`, `bench.yml` | schedule, concurrency, limits | targets and bench rows above |
| `rust-toolchain.toml`, edition 2024 | 1.99.1 | same |
| Lints | deny `unwrap`, `expect`, `panic` outside tests; `cfg(fuzzing)` check | same |
| `NOTICE` | raster-rs keeps one for ported code | the fdlibm (SunPro) notice and musl's MIT text for the `sin` port in `src/sin.rs`; added in PR 1 |
| Docs | README, `docs/limits.md`, `threading.md`, `safety.md`, `testing.md`, `fuzzing.md`, `performance.md`, `benchmarks.md`, `dependencies.md` | `docs/gate.md` replaces `parity.md` |

## 14. Pull requests

| PR | Content | Size |
|---|---|---|
| 1 | Crate skeleton, `Limits`, `Error`, cancel, frame types, `Spec` (with `chroma` and `dst_chroma`, both `Left` only; any other value is `Error::Invalid` until PR 2), `Scaler`; tap builder (both filters, own `sin`, `Left` siting); `NOTICE`; scalar two-pass kernel for depth 8 (`u8`, `u16`) and depth 10; f64 model; unit and property tests; `ci.yml` `test`; Dockerfile `oracle` and `gate` stages; synthetic gate on the even sizes; at most one day on explaining differences | 5 days |
| 2 | The other five sitings and `from_h273`; siting conversion (`Spec::dst_chroma`, the shift-0 skip rule, the identity-size conversion test, the conversion gate rows); odd sizes with the 4:4:4 luma leg and the f64-model chroma leg; full-range case (byte-identical); `gate-clips` with `clips.toml`, and the Netflix licence check (section 15); worst-5 crops; `docs/gate.md` | 3 days |
| 3 | SIMD: AVX2 and NEON vertical and horizontal kernels, dispatch, `YUVSCALE_SIMD`, `tier()`; tier tests; `arm64` job; fuzz targets and `fuzz.yml`; `docs/safety.md`, `docs/fuzzing.md` | 4-5 days |
| 4 | Threading (pool, bands), alloc and shared-pool tests, `bench.yml` with zscale timing, the default filter set from the gate, remaining docs | 3 days |
| 5 (only if the bench says) | AVX-512 kernels and the `avx512-sde` job | 2 days |

Total 15 to 16 working days without PR 5, about 3 weeks: the top of M, with little slack. If it runs
late, fuzzing (targets, `fuzz.yml`, `docs/fuzzing.md`) moves from PR 3 to after PR 4. The first
end-to-end input (8-bit 1280x720 to 640x360) works after PR 1; 10-bit HLG after PR 1 as well, with
all sitings and the siting conversion after PR 2.

## 15. Open questions

None block PR 1.

1. Netflix Open Content licence: answered in PR 2. The Sparks folder ships
   `creative-commons-attribution-4-intl-public-license.txt`, which opens "Our open source content
   is available under the Creative Commons Attribution 4.0 International Public License." and
   holds the CC BY 4.0 legal code. `gate-clips` checks that text on every run and leaves the clip
   out if it changes; attribution is in `tests/gate/README.md`.
2. Any 8-bit or 10-bit even-size difference against zscale that PR 1's one-day hunt does not
   explain is listed here.

## References

Versions are the ones in Debian trixie, which the gate runs and prints.

- zimg 3.0.5: [`resize/filter.cpp`](https://github.com/sekrit-twc/zimg/blob/release-3.0.5/src/zimg/resize/filter.cpp)
  (filters, `compute_filter`, `matrix_to_filter`),
  [`resize/resize_impl.cpp`](https://github.com/sekrit-twc/zimg/blob/release-3.0.5/src/zimg/resize/resize_impl.cpp)
  (integer kernels), [`resize/resize.cpp`](https://github.com/sekrit-twc/zimg/blob/release-3.0.5/src/zimg/resize/resize.cpp)
  (pass order, skip), [`graph/graphbuilder.cpp`](https://github.com/sekrit-twc/zimg/blob/release-3.0.5/src/zimg/graph/graphbuilder.cpp)
  (chroma offsets, resize format, full-range reinterpretation, divisibility), [`depth/dither.cpp`](https://github.com/sekrit-twc/zimg/blob/release-3.0.5/src/zimg/depth/dither.cpp)
  (narrowing with dither none), [`depth/quantize.h`](https://github.com/sekrit-twc/zimg/blob/release-3.0.5/src/zimg/depth/quantize.h)
  (`get_scale_offset`).
- ffmpeg 7.1 [`libavfilter/vf_zscale.c`](https://github.com/FFmpeg/FFmpeg/blob/n7.1/libavfilter/vf_zscale.c)
  (options, chroma location mapping, slice threads, pixel formats).
- ITU-T H.273 (`chroma_sample_loc_type`); AV1 specification (`chroma_sample_position`).
- [raster-rs](https://github.com/dobbo-ca/raster-rs): the patterns copied here.
