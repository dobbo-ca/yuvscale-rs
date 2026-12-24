# The scaler gate

yuvscale's output is held to an outside implementation, ffmpeg's `zscale` filter (zimg 3.0.5),
frame by frame, with the same filter and the same source and target chroma sitings. The design
is in [design.md](design.md), section 10; this page says what runs and how to read it.

Two CI jobs (`gate` in `.github/workflows/ci.yml`, `gate-clips` in `gate-clips.yml`), both on GitHub-hosted `ubuntu-24.04` runners, both
running `tests/gate/gate.sh` in the `gate` image of `.github/ci/Dockerfile` (`FROM debian:trixie`:
ffmpeg 7.1, zscale with zimg 3.0.5, `ssimulacra2` built from libjxl v0.11.1, and the
`examples/gate` binary built with the `reference` feature):

| Job | When | Fixtures |
|---|---|---|
| `gate` | `/ci` on a PR, dispatch of `ci` | synthetic, made by ffmpeg in the job |
| `gate-clips` | dispatch, weekly (Monday 04:17 UTC) | the real clips of `tests/gate/clips.toml` |

The log and the summary print the ffmpeg and zimg versions. The gate first scores one frame
against itself with `ssimulacra2`; it must give 100.

## Pass rule

| Check | Floor |
|---|---|
| PSNR (ffmpeg `psnr`), each plane, every frame | >= 50 dB (identical frames report `inf`, a pass) |
| SSIMULACRA2, every frame | >= 90 (both sides turned into 16-bit RGB PPMs by the same zscale command) |
| Same size, same siting | byte-equal to the source and to zscale |
| Same size, siting changed | luma byte-equal to the source and to zscale; chroma held to the floors |
| Full range (`rangein=full:range=full`) | byte-equal to zscale |
| Upscale request | `gate` must fail with yuvscale's `Upscale` error |

When ours and the oracle are byte-equal and hold all 8 frames, the gate records `inf` and 100
without running `psnr` or `ssimulacra2`: identical frames score exactly that.

Reported, not a floor: the share of identical samples and the largest difference per plane
(`gate cmp`). Any miss, a missing case or a failed command fails the job. The summary also gives
the default filter by the rule of design.md section 10 (Lanczos-3 if all its cases pass).

## Legs

| Leg | Oracle | For |
|---|---|---|
| `zscale` | `zscale=w=..:h=..:filter=..:dither=none:chromalin=IN:chromal=OUT:rangein=limited:range=limited`, `-filter_threads 1`, same pixel format in and out | every even size |
| `y444` | zscale on 4:4:4 frames: `gate y444` puts the Y plane of the source, and of yuvscale's output, in a 4:4:4 frame with neutral chroma (128 or 512) | odd sizes, luma: zimg refuses odd 4:2:0 sizes but checks divisibility only for subsampled planes. PSNR on Y (the neutral chroma stays exact), SSIMULACRA2 on the 4:4:4 frames |
| `model` | `gate scale --reference`: the crate's f64 model (`yuvscale::reference`, feature `reference`): the same geometry, f64 weights, no rounding between passes, one rounding at the end | odd sizes, chroma: the one geometry with no outside oracle |

`chromalin` is the source siting, `chromal` the target; a conversion from top is
`chromalin=top:chromal=left`. `filter=lanczos:param_a=3` or `filter=spline36`.

## Synthetic cases (`gate`)

Sources, 8 moving frames each: `zoneplate` (every frequency up to Nyquist), `testsrc2`,
`mandelbrot`, noise by `geq` (every code value, 0 and the maximum), `gradients` and a one-pixel
checkerboard of 0 and the maximum. Variants: 8-bit SDR (`yuv420p`), 10-bit SDR (`yuv420p10le`),
10-bit HLG (converted by zscale to `arib-std-b67`, BT.2020, limited range, with the input tags
set). An odd size is made at the next even size and cut by ffmpeg's `crop` with `exact=1`.

| Source | Target | Sitings | Variants | Leg | Cases |
|---|---|---|---|---|---|
| 1280x720 | 640x360, 1280x360, 1280x720 | left | all three | zscale | 108 |
| 1920x1080 | 1280x720, 640x360 | left | all three | zscale | 72 |
| 3840x2160 | 1920x1080 | left | all three | zscale | 36 |
| 1080x1920 | 720x1280 | left | all three | zscale | 36 |
| 1922x1082 | 1920x1080 | left | all three | zscale | 36 |
| 1920x1080 | 1280x720 | center, topleft, top, bottomleft, bottom, kept | 10-bit SDR, HLG | zscale | 120 |
| 1920x1080 | 1280x720 | center, top, bottomleft, bottom to left | 10-bit SDR, HLG | zscale | 96 |
| 1280x720 | 1280x720 | center, top, bottomleft, bottom to left | 10-bit SDR, HLG | zscale | 96 |
| 1920x1080 | 1280x720 | left, full range | 8-bit SDR | zscale | 12 |
| 1281x721, 1919x1079, 721x1281 | 1280x720, 1918x1078, 720x1280 | left | all three | y444 and model | 216 |

Every row runs all six sources and both filters: 828 cases.

## Real clips (`gate-clips`)

`tests/gate/clips.toml` lists each clip (how the gate uses it) and each file (URL and SHA-256).
`tests/gate/fetch-clips.sh` runs on the runner before the gate:

- It downloads each file of an enabled clip unless the cached copy already matches its hash, and
  checks the SHA-256. An empty or wrong hash fails the job and prints the hash it got: a new
  file is pinned by checking that hash and writing it into `clips.toml`. A file marked
  `unzip = "true"` (the Blender movies, published as `.mov.zip`) is then extracted. A file
  marked `stream = "true"` (Sol Levante, a 16 GB movie) is not downloaded: the gate image's
  ffmpeg reads it over HTTP with an input seek (`-ss` before `-i`) and writes only the 8 frames,
  as 8-bit 4:2:0 y4m (a plain pixel-format conversion if the master is not already that). The
  conversion is bit-exact (`-sws_flags +accurate_rnd+bitexact`) and the hash pinned is that of
  the y4m, so it holds while the image's ffmpeg is unchanged. The conversion does not bias
  the gate: yuvscale and zscale both scale the same extracted frames.
- A clip with a `licence_file` is used only if that text, fetched with the clip, has the
  `licence_line` as a whole line and names no NonCommercial or NoDerivatives term. Otherwise the
  clip is left out (the report says so).
- It writes `ready.tsv` (the clips the gate runs) and `report.md` (added to the job summary).

The files are kept with `actions/cache`, keyed on the hash of `clips.toml`, and saved as soon as
the fetch succeeds, so a red gate does not fetch them again. Nothing is fetched
on a PR, and nothing is committed. Attribution: `tests/gate/README.md`.

| Clip | Licence | Use |
|---|---|---|
| Big Buck Bunny 1080p (Blender Foundation) | CC BY 3.0 | 8-bit SDR, 1920x1080 to 1280x720 and 640x360. Disabled: download.blender.org answers HTTP 403 to GitHub-hosted runners |
| Tears of Steel 1080p (Blender Foundation) | CC BY 3.0 | 8-bit SDR, 1920x800 to 1280x532 and 960x400. Disabled, as Big Buck Bunny |
| Sparks (Netflix Open Content), 8 frames of the HDR10 image sequence | CC BY 4.0, checked in the shipped licence text | PQ BT.2020 RGB, centre 3840x2160 converted to 10-bit HLG (`transferin=smpte2084:primariesin=2020`), to 1920x1080 |
| Sol Levante (Netflix Open Content), 8 frames of the SDR UHD movie from 60 s, streamed | CC BY 4.0, checked in the shipped licence text | 8-bit SDR, 3840x2160 to 1920x1080, 1280x720 and 640x360 |

Each clip: 8 frames, both filters, `left` siting, the zscale leg.

## Output

- `summary.md` (also the job summary) and `cases.tsv`: the `gate-report` artifact
  (`gate-clips-report` for the clips job, with `report.md`), text only, 14 days. Columns of
  `cases.tsv`: leg, variant, source, source size, target size, filter, sitings `in>out`, range,
  lowest PSNR Y, Cb, Cr over the frames, lowest SSIMULACRA2, identical share Y, Cb, Cr (%),
  largest difference Y, Cb, Cr, result, worst frame.
- `worst/`: the `gate-worst` artifact (`gate-clips-worst`), 14 days. For the 5 cases with a
  difference and the lowest SSIMULACRA2 (ties: the lowest plane PSNR), the worst frame of each
  (lowest SSIMULACRA2, ties: lowest plane PSNR): 256x256 PNG crops of ours (`ours.png`), the
  oracle's (`oracle.png`) and the luma difference times 8 (`diff-x8.png`), and `where.txt`. The
  window is centred on the first largest luma difference (`gate window`). Cases with no
  difference make no crops, so a bit-exact run uploads none. One frame per case, so the 5 are
  5 different cases.

## `examples/gate`

```text
gate scale SRC DST WxH wxh DEPTH FILTER IN OUT [--reference]
gate y444 SRC DST WxH DEPTH
gate cmp A B wxh DEPTH [420|444]
gate window A B wxh DEPTH 420|444 N
```

Raw planar frames, `u8` at depth 8 and little-endian `u16` at depth 10. `IN` and `OUT` take
zscale's siting names. It needs the `reference` feature:
`cargo build --release --features reference --example gate`.

It runs the SIMD tier the crate detects, so on the GitHub-hosted `ubuntu-24.04` runners the gate
holds the AVX2 passes to zscale. Every tier gives the scalar bytes (`docs/safety.md`; the unit
tests and the `scale` fuzz target check it), so the gate's results hold for the scalar and NEON
tiers too. `YUVSCALE_SIMD=scalar` in the container's environment would run it on scalar.

## Running it locally

```sh
docker buildx build -f .github/ci/Dockerfile --target gate -t yuvscale-gate --load .
mkdir -p gate-out
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/gate-out:/out" yuvscale-gate
# Real clips, after
# FFMPEG="docker run --rm yuvscale-gate ffmpeg" bash tests/gate/fetch-clips.sh tests/gate/clips.toml clips:
docker run --rm --user "$(id -u):$(id -g)" -e CLIPS=/clips -v "$PWD/clips:/clips:ro" -v "$PWD/gate-out:/out" yuvscale-gate
```
