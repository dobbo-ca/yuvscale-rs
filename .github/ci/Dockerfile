# CI image: every check runs inside this Dockerfile, so CI and a local `docker buildx build` run the
# same steps. The crate's one dependency (rayon) is fetched in the toolchain stage, from the manifest
# and lockfile with stub sources, before the source is copied; every later stage builds offline
# from that layer. The fuzz stages (below) also fetch nightly, cargo-fuzz and libfuzzer-sys.
# There is no official rust:1.101.0 image yet, so rustup installs the toolchain.
FROM rust:1.100.1-bookworm AS toolchain
ENV RUSTUP_TOOLCHAIN=1.101.0
RUN rustup toolchain install 1.101.0 --profile minimal -c rustfmt,clippy
RUN rustup component add rustfmt clippy
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src examples && touch src/lib.rs && echo 'fn main() {}' > examples/gate.rs \
    && cargo fetch --locked && rm -rf src examples
ENV CARGO_NET_OFFLINE=true

FROM toolchain AS src
COPY . .

# The checks run in the build, so a red check fails the build; a rerun of the same source is a
# BuildKit cache hit. The target dir is a cache mount, shared by every branch: sharing=locked lets
# one build at a time use it, and the touch of the sources before every cargo RUN covers a mount
# that another branch wrote earlier (a cached artifact newer than the copied files would count as
# fresh and cargo would build stale code).
FROM src AS ci
RUN cargo fmt --check
RUN --mount=type=cache,id=yuvscale-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo clippy --locked --all-targets --all-features -- -D warnings
# The tests on each SIMD tier: the detected one (AVX2 on the GitHub runners) and
# YUVSCALE_SIMD=scalar. With YUVSCALE_SIMD=avx2 only simd_tier_in_use runs again: AVX2 is the best
# x86_64 tier, so the full run would repeat the detected one (restore it when a tier above AVX2
# exists). simd_tier_in_use with --nocapture prints the tier each run used, and fails if the asked
# tier is not the one in use.
RUN --mount=type=cache,id=yuvscale-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo test --locked \
    && cargo test --locked --lib -- --nocapture simd_tier_in_use
RUN --mount=type=cache,id=yuvscale-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && YUVSCALE_SIMD=avx2 cargo test --locked --lib -- --nocapture simd_tier_in_use
RUN --mount=type=cache,id=yuvscale-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && YUVSCALE_SIMD=scalar cargo test --locked \
    && YUVSCALE_SIMD=scalar cargo test --locked --lib -- --nocapture simd_tier_in_use

# Without the `rayon` feature (one thread): clippy, the tests, and the same output bytes. The
# digests that tests/threads.rs prints must equal those of the default build.
RUN --mount=type=cache,id=yuvscale-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + \
    && cargo clippy --locked --all-targets --no-default-features --features reference -- -D warnings \
    && cargo test --locked --no-default-features \
    && cargo test --locked --test threads -- --nocapture | grep -o 'digest=[0-9a-f]*' > /tmp/rayon \
    && cargo test --locked --no-default-features --test threads -- --nocapture | grep -o 'digest=[0-9a-f]*' > /tmp/no-rayon \
    && test -s /tmp/rayon && diff /tmp/rayon /tmp/no-rayon

# The arm64 job (ci.yml) builds this stage on a native arm64 runner: clippy (the NEON module is
# compiled only there), then the tests on NEON and with YUVSCALE_SIMD=scalar. No fmt: the `test`
# job checks it, and it does not depend on the target.
FROM src AS arm64
RUN --mount=type=cache,id=yuvscale-target-arm64,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo clippy --locked --all-targets --all-features -- -D warnings
RUN --mount=type=cache,id=yuvscale-target-arm64,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo test --locked \
    && cargo test --locked --lib -- --nocapture simd_tier_in_use
RUN --mount=type=cache,id=yuvscale-target-arm64,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && YUVSCALE_SIMD=scalar cargo test --locked \
    && YUVSCALE_SIMD=scalar cargo test --locked --lib -- --nocapture simd_tier_in_use

# Without the `rayon` feature (one thread): clippy, the tests, and the same output bytes. The
# digests that tests/threads.rs prints must equal those of the default build.
RUN --mount=type=cache,id=yuvscale-target-arm64,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + \
    && cargo clippy --locked --all-targets --no-default-features --features reference -- -D warnings \
    && cargo test --locked --no-default-features \
    && cargo test --locked --test threads -- --nocapture | grep -o 'digest=[0-9a-f]*' > /tmp/rayon \
    && cargo test --locked --no-default-features --test threads -- --nocapture | grep -o 'digest=[0-9a-f]*' > /tmp/no-rayon \
    && test -s /tmp/rayon && diff /tmp/rayon /tmp/no-rayon

# The gate's binary (examples/gate.rs), built here and run in the trixie `gate` stage: a bookworm
# binary runs on trixie's newer glibc.
FROM src AS gate-bin
RUN --mount=type=cache,id=yuvscale-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo build --locked --release --features reference --example gate \
    && mkdir -p /out && cp target/release/examples/gate /out/gate

# The oracle: Debian trixie's ffmpeg 7.1 with zscale (zimg 3.0.5), not the toolchain base (bookworm
# ships ffmpeg 5.1 and zimg 3.0.4), and libjxl's ssimulacra2 (BSD-3) built from a pinned release
# tag with devtools on. No submodules: highway, brotli and lcms2 come from trixie, and ssimulacra2
# reads 16-bit PPM with no image library. Nothing here depends on the source, so a new commit does
# not rebuild it.
FROM debian:trixie AS oracle
ARG LIBJXL_TAG=v0.11.1
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates git cmake ninja-build gcc g++ \
       pkg-config libhwy-dev libbrotli-dev liblcms2-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "$LIBJXL_TAG" https://github.com/libjxl/libjxl.git /tmp/libjxl \
    && cmake -S /tmp/libjxl -B /tmp/libjxl/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DJPEGXL_ENABLE_TOOLS=ON -DJPEGXL_ENABLE_DEVTOOLS=ON \
       -DJPEGXL_FORCE_SYSTEM_HWY=ON -DJPEGXL_FORCE_SYSTEM_BROTLI=ON -DJPEGXL_FORCE_SYSTEM_LCMS2=ON \
       -DJPEGXL_ENABLE_SKCMS=OFF -DJPEGXL_ENABLE_JPEGLI=OFF -DJPEGXL_ENABLE_SJPEG=OFF \
       -DJPEGXL_ENABLE_OPENEXR=OFF -DJPEGXL_ENABLE_TCMALLOC=OFF -DJPEGXL_ENABLE_BENCHMARK=OFF \
       -DJPEGXL_ENABLE_EXAMPLES=OFF -DJPEGXL_ENABLE_MANPAGES=OFF -DJPEGXL_ENABLE_DOXYGEN=OFF \
       -DJPEGXL_ENABLE_JNI=OFF -DJPEGXL_ENABLE_PLUGINS=OFF -DJPEGXL_ENABLE_VIEWERS=OFF \
    && cmake --build /tmp/libjxl/build --target ssimulacra2 \
    && cp /tmp/libjxl/build/tools/ssimulacra2 /usr/local/bin/ssimulacra2 \
    && rm -rf /tmp/libjxl
ENV SSIMULACRA2_TAG=$LIBJXL_TAG
RUN ffmpeg -hide_banner -version | head -n 1 && dpkg-query -W 'libzimg*' \
    && ffmpeg -hide_banner -filters | grep -w zscale && test -x /usr/local/bin/ssimulacra2

# The gate (ci.yml `gate`): the oracle plus the gate binary and script. The workflow runs it with
# `docker run`, so a BuildKit cache hit cannot skip the gate.
FROM oracle AS gate
COPY --from=gate-bin /out/gate /usr/local/bin/gate
COPY tests/gate/gate.sh /usr/local/bin/gate.sh
USER nobody
CMD ["bash", "/usr/local/bin/gate.sh"]

# The bench (bench.yml, docs/benchmarks.md): examples/bench.rs, built here, run in the trixie
# `bench` stage with the gate's ffmpeg and zscale (zimg 3.0.5). No ssimulacra2, so the bench does
# not wait for libjxl. The workflow runs it with `docker run`, so a BuildKit cache hit cannot
# skip the timing.
FROM src AS bench-bin
RUN --mount=type=cache,id=yuvscale-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo build --locked --release --example bench \
    && mkdir -p /out && cp target/release/examples/bench /out/bench

FROM debian:trixie AS bench
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN ffmpeg -hide_banner -version | head -n 1 && dpkg-query -W 'libzimg*' \
    && ffmpeg -hide_banner -filters | grep -w zscale
COPY --from=bench-bin /out/bench /usr/local/bin/bench
USER nobody
CMD ["bench"]

# Fuzzing (fuzz.yml): nightly, cargo-fuzz and the fuzz crate's dependencies (libfuzzer-sys) are
# fetched before `COPY . .`, from the manifests and lockfiles with stub sources, so a new commit
# fetches nothing. The workflow runs the image with `docker run`, so a BuildKit cache hit cannot
# skip the fuzzing.
FROM toolchain AS fuzz-tools
RUN rustup toolchain install nightly --profile minimal \
    && CARGO_NET_OFFLINE=false cargo install cargo-fuzz --locked --version 0.13.1
COPY Cargo.toml Cargo.lock ./
COPY tests/fuzz/Cargo.toml tests/fuzz/Cargo.lock tests/fuzz/
RUN mkdir -p src examples tests/fuzz/fuzz_targets && touch src/lib.rs \
    && echo 'fn main() {}' > examples/gate.rs \
    && for t in $(sed -n 's#^path = "fuzz_targets/\(.*\)\.rs"$#\1#p' tests/fuzz/Cargo.toml); do echo 'fn main() {}' > tests/fuzz/fuzz_targets/$t.rs; done \
    && CARGO_NET_OFFLINE=false cargo fetch --locked --manifest-path tests/fuzz/Cargo.toml

FROM fuzz-tools AS fuzz
COPY . .
RUN cargo +nightly fuzz build --fuzz-dir tests/fuzz -a
