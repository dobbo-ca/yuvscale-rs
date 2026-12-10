# CI image: every check runs inside this Dockerfile, so CI and a local `docker buildx build` run the
# same steps. The crate has no dependencies, so nothing is fetched; CARGO_NET_OFFLINE keeps it so.
FROM rust:1.99.1-bookworm AS toolchain
RUN rustup component add rustfmt clippy
WORKDIR /src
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
RUN --mount=type=cache,id=yuvscale-target,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + && cargo test --locked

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
CMD ["bash", "/usr/local/bin/gate.sh"]
