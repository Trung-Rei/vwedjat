# The smallest image that runs vwedjat: the release build, and only the libraries it loads.
#
#   docker build -t vwedjat .                        # CPU, x64 or arm64
#   docker build -t vwedjat:cuda --target cuda .     # NVIDIA GPU, x64
#
#   docker run --rm -p 8080:8080 -v ~/.cache/huggingface:/root/.cache/huggingface \
#       vwedjat serve --host 0.0.0.0 --model dotieuthien/zipformer-en
#
# On a GPU: add --gpus all (needs the NVIDIA Container Toolkit) and use vwedjat:cuda.

# ---- build: CPU
# Debian 13, as the runtime below: a binary needs a glibc no older than its build's, and
# ggml's newest ARM variants need GCC 14.
FROM debian:13-slim AS build-cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git libssl-dev ninja-build
WORKDIR /src
COPY . .
# The runtime image has OpenSSL: no need for the preset's static copy.
RUN cmake --preset release-linux-x64 -G Ninja -DVWEDJAT_BUILD_TESTS=OFF -DOPENSSL_USE_STATIC_LIBS=OFF \
    && cmake --build --preset release-linux-x64 \
    && mkdir /app && cp -P build/release-linux-x64/bin/vwedjat build/release-linux-x64/bin/*.so* /app/ \
    && strip --strip-unneeded /app/vwedjat /app/*.so \
    && cp -R LICENSE licenses /app/

# ---- build: CUDA, in the container the release packages are built in
FROM nvidia/cuda:12.6.3-devel-ubuntu22.04 AS build-cuda
ARG CMAKE_VERSION=3.31.6
# Turing to Hopper. One architecture, e.g. 89 for an RTX 40 card, builds faster and smaller.
ARG CUDA_ARCHITECTURES="75;80;86;89;90-virtual"
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git libssl-dev ninja-build \
    && curl -fsSL https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-x86_64.tar.gz \
        | tar xz -C /usr/local --strip-components=1
WORKDIR /src
COPY . .
RUN cmake --preset release-linux-x64-cuda -G Ninja -DVWEDJAT_BUILD_TESTS=OFF \
        "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}" \
    && cmake --build --preset release-linux-x64-cuda \
    && mkdir /app && cp -P build/release-linux-x64-cuda/bin/vwedjat build/release-linux-x64-cuda/bin/*.so* /app/ \
    && strip --strip-unneeded /app/vwedjat /app/*.so \
    && cp -L /usr/local/cuda/lib64/libcudart.so.12 /usr/local/cuda/lib64/libcublas.so.12 \
             /usr/local/cuda/lib64/libcublasLt.so.12 /app/ \
    && cp -R LICENSE licenses /app/

# ---- run: CUDA. The driver's libraries come from the host. Not distroless: the container
# toolkit registers them with the image's ldconfig.
FROM debian:12-slim AS cuda
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
# Every connection has a thread, and glibc gives threads heaps of their own that keep the memory
# of past uploads. Four are enough: less memory at many connections, the same speed.
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt MALLOC_ARENA_MAX=4
COPY --from=build-cuda /app /app
EXPOSE 8080
ENTRYPOINT ["/app/vwedjat"]

# ---- run: CPU, the default. glibc, libstdc++, libgomp, OpenSSL and the CA certificates; no shell.
FROM gcr.io/distroless/cc-debian13 AS cpu
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt MALLOC_ARENA_MAX=4
COPY --from=build-cpu /app /app
EXPOSE 8080
ENTRYPOINT ["/app/vwedjat"]
