# upstream llama.cpp (ggerganov/llama.cpp), with CUDA - llama-server only.
#
# The image clones the source itself, so no local checkout is needed. The build
# context is this repo (see the build section of docker-compose.yml), and only
# the Dockerfile is read from it:
#
#     docker build -t llama-chat:cuda \
#         -f Dockerfile --build-arg CUDA_DOCKER_ARCH=86 \
#         --build-arg LLAMA_CPP_REF=8c2134a8755d8a9792af513dab20282affe903e4 .
#
# The chat UI in this stack is Open WebUI, not the embedded one.

ARG UBUNTU_VERSION=22.04
# Keep this in the same driver generation as the host (host: CUDA 12.6, driver 580).
ARG CUDA_VERSION=12.6.3
ARG GCC_VERSION=11

# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS build

ARG GCC_VERSION
# CUDA compute capability to compile for: 86 = RTX 3060 (Ampere).
# Leave it as "default" to build every supported arch - that takes hours.
ARG CUDA_DOCKER_ARCH=86
# ON  = tune the CPU backend for the machine that builds the image. Fastest, but
#       the image then only runs on a CPU with the same instruction set.
# OFF = generic build; enable what you know you have with GGML_AVX2, GGML_AVX512,
#       GGML_F16C, GGML_FMA, GGML_BMI2.
ARG GGML_NATIVE_BUILD=ON
# Keep OFF on AMD Zen 4 (Ryzen 7000): it has AVX512-VNNI but no VEX AVX-VNNI, so
# AVX-VNNI codegen emits vpdpbusd instructions the CPU rejects with SIGILL.
ARG GGML_AVX_VNNI_BUILD=OFF
# upstream llama.cpp ref to fetch: a commit hash, a release tag (b11612) or a
# branch. Overridable via LLAMA_CPP_REF.
ARG LLAMA_CPP_REF=8c2134a8755d8a9792af513dab20282affe903e4

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc-${GCC_VERSION} g++-${GCC_VERSION} build-essential cmake git \
        libcurl4-openssl-dev libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV CC=gcc-${GCC_VERSION} \
    CXX=g++-${GCC_VERSION} \
    CUDAHOSTCXX=g++-${GCC_VERSION}

WORKDIR /src

# Fetch just the pinned ref. fetch-by-ref takes a commit, tag or branch (unlike
# --branch, which rejects a bare hash), and --depth 1 keeps the download small.
RUN git init -q . \
    && git remote add origin https://github.com/ggerganov/llama.cpp.git \
    && git fetch -q --depth 1 origin "${LLAMA_CPP_REF}" \
    && git checkout -q FETCH_HEAD \
    && rm -rf .git

# LLAMA_BUILD_UI=OFF: this stack serves Open WebUI, so skip the node UI build.
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DGGML_NATIVE=${GGML_NATIVE_BUILD} \
        -DGGML_AVX_VNNI=${GGML_AVX_VNNI_BUILD} \
        -DCMAKE_CUDA_ARCHITECTURES=${CUDA_DOCKER_ARCH} \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_UI=OFF \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build --config Release -j "$(nproc)"

# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

# curl: healthcheck + handy for poking the API. libcurl4: needed by llama-server.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libcurl4 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Shared libraries: ggml, ggml-cpu, ggml-cuda (dlopened at runtime), llama, mtmd.
COPY --from=build /src/build/bin/*.so* /app/
COPY --from=build /src/build/bin/llama-server /src/build/bin/llama-cli /app/

ENV LLAMA_ARG_HOST=0.0.0.0

EXPOSE 8080

ENTRYPOINT ["/app/llama-server"]
