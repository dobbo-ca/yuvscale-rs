# Benchmark

`bench.yml` times yuvscale against ffmpeg's `zscale` on the same frames. It runs on every push
to `main` and by dispatch (`gh workflow run bench.yml`, or "Run workflow" on the Actions tab), and
is not a required check. Two jobs, one per GitHub-hosted runner: `ubuntu-24.04` (x86_64) and
`ubuntu-24.04-arm` (aarch64).

Each job builds the `bench` stage of `.github/ci/Dockerfile` (the release build of
`examples/bench.rs`, built on the bookworm toolchain image and run in a Debian trixie stage with
ffmpeg 7.1 and zimg 3.0.5, the gate's oracle) and runs it with `docker run`. The bench:

- writes 8 frames of random 10-bit 4:2:0 samples per case (the kernels' time does not depend on the
  content) and uses them in turn;
- cases, 10-bit, Lanczos-3, left siting in and out: 1920x1080 to 1280x720 (48 frames a timing),
  3840x2160 to 1920x1080 (16), 1280x720 to 640x360 (96);
- columns: yuvscale at 1 thread and at 4 threads (`Limits::max_threads`, detected tier), yuvscale
  scalar at 1 thread (`YUVSCALE_SIMD=scalar`), yuvscale AVX2 at 1 thread (`YUVSCALE_SIMD=avx2`,
  x86_64 only; the same as the detected tier until a higher x86_64 tier exists), and zscale with
  `-filter_threads 1` and `-filter_threads 4`;
- yuvscale is timed in a child process per column (the tier is read once per process), one frame
  of warm-up, then the frames of the case;
- zscale is timed as the ffmpeg run with `zscale=...:filter=lanczos:param_a=3:dither=none` over
  twice the case's frames (`-stream_loop`) less the run over its frames, per frame, so starting
  ffmpeg cancels out (ffmpeg 7 reads, decodes and filters on separate threads, so reading overlaps
  zscale and a `-vf null` run cannot be subtracted);
- 5 rounds; each round runs every case and column in turn, and each column keeps its fastest
  round, because shared runners vary by 20-30% from run to run;
- prints the runner's CPU model (`model name` from `/proc/cpuinfo`; on aarch64, which has none,
  the CPU implementer and part), then a markdown table of ms per frame with the ratio yuvscale 1
  thread / zscale 1 thread.

The job writes the output to the job summary and uploads it as the `bench-<runner>` artifact
(`bench.txt`, a few lines of text, 30 days). Locally, with ffmpeg and zscale on the `PATH`:

```sh
cargo run --release --example bench        # 5 rounds
cargo run --release --example bench -- 1   # 1 round
```

## Numbers

None recorded yet: they come from the first `bench.yml` run. The targets they are read against
are in [performance.md](performance.md).
