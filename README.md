# yuvscale-rs

Downscaler for planar Y'CbCr 4:2:0 video frames, 8-bit and 10-bit, in pure Rust. MIT licensed.

Status: design only, no code yet. The design is in [docs/design.md](docs/design.md).

- Separable Lanczos-3 or spline36, the definitions of zimg (the library behind ffmpeg's `zscale`).
- Chroma siting taken from the source (all six H.273 locations) and kept or resampled to another
  siting in the same pass; odd sizes supported.
- Downscale only: a larger target is an error. No range, matrix or transfer change; the only clamp
  is to the code range, so HLG and PQ overshoots survive.
- Integer arithmetic that follows zimg's, aiming at bit-exact output against `zscale`. A CI gate
  holds every frame to PSNR >= 50 dB per plane and SSIMULACRA2 >= 90 against it.
- Scalar, AVX2 and NEON, each bit-exact with the scalar code; rows split over a thread pool.
- Every call takes resource limits and a cancel flag, as in
  [raster-rs](https://github.com/dobbo-ca/raster-rs).

First users: a video transcoder and its independent verification gate (`vidcopy-rs`, `vidgate-rs`).
