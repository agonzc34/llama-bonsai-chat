# llama-chat stack

upstream llama.cpp (ggerganov/llama.cpp) built with CUDA, serving
`MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf` (vision included, via an mmproj projector),
with Open WebUI in front of it.

    llama-bonsai-chat/
      Dockerfile           CUDA build of llama.cpp, produces llama-server
      docker-compose.yml   llama + open-webui + firecrawl (7 services)
      .env                 model, ports, -ngl, CUDA arch
      models/              .gguf files, bind-mounted read-only
      README.md

The build context for the image is the source tree at `../llama.cpp`
(adjust `context:` in docker-compose.yml if yours lives elsewhere).

## Quick start

1. Put the model and its vision projector in `models/` (a hard link works if
   they already exist elsewhere on the same filesystem):

       hf download openbmb/MiniCPM-V-4.7-35B-A3B-gguf \
           MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf mmproj-model-f16-4x.gguf \
           --local-dir models

   That is ~22 GB, not tracked by git. Any quant from that repo works; set
   `MODEL_FILE` in `.env` to whatever you download.

2. Build and start:

       docker compose up -d --build

   First build compiles the CPU backend plus the CUDA kernels for one
   architecture: about 3 minutes on this 12-core box, and the image is 3.2 GB.
   Building several CUDA architectures or the embedded UI multiplies that.
   Later builds reuse the layer cache and only rebuild what changed.

3. Open http://localhost:3000 and create the first account - it becomes admin.
   The OpenAI-compatible API is on http://localhost:8080 as well.

## Using CUDA in the llama.cpp container

You install nothing CUDA-related in the container. The image is built on the
official NVIDIA base images and takes the driver from the host at start time.

On the host you need two things:

  - a working driver, i.e. `nvidia-smi` prints your GPU
  - `nvidia-container-toolkit`, and the Docker daemon configured to use it

This machine already has both: driver 580.178.04, toolkit 1.20.1, and
/etc/docker/daemon.json contains

    { "runtimes": { "nvidia": { "path": "nvidia-container-runtime", "args": [] } } }

On a fresh machine:

    sudo apt-get install -y nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker

How the GPU reaches the container: the toolkit injects the driver's
`libcuda.so.1` and the device nodes when the container starts, so the host
driver decides which CUDA versions you may run inside the image (driver 580
covers CUDA 12.x and 13.x). Compose asks for it with

    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

which is the compose spelling of `docker run --gpus all`. The equivalent
one-off command:

    docker run --rm --gpus all llama-chat:cuda -m /models/<model> -ngl 99

Verify from inside a container:

    docker compose exec llama nvidia-smi

That is the real proof, because the driver is injected from the host: if
nvidia-smi works in there, CUDA works. Watch the host's `nvidia-smi` while the
container loads too. This model is far too large to fit in VRAM, so expect only
part of it on the GPU (see `--n-cpu-moe` below).

upstream llama.cpp logs each layer it offloads and a `load_tensors: offloaded N/M
layers to GPU` line, so the server log is the first place to look; `nvidia-smi`
confirms the VRAM actually in use.

### --n-gpu-layers and --n-cpu-moe

`-ngl` is the number of layers to run on the GPU, not megabytes; `-ngl 99`
offloads every layer it can. The Q4_K_M weights are ~21 GB and this box has a
12 GB GPU, so a plain `-ngl 99` will not fit and the load fails.

MiniCPM-V-4.7-35B-A3B is a Mixture-of-Experts model (40 layers, 256 experts, ~3B
active), and llama.cpp can split it by tensor instead of by layer: `--n-cpu-moe N`
keeps the expert weights of the first N layers on the CPU while the attention and
dense parts of every layer stay on the GPU. `N_CPU_MOE=0` puts every expert on the
GPU; `99` keeps them all on the CPU.

The weights break down (Q4_K_M) as: embeddings/output 0.65 GiB, attention + dense
+ norms 0.88 GiB across all layers, a KV cache of 2.50 GiB at 32k context, and the
expert tensors 18.2 GiB - 0.45 GiB per layer. So the GPU spends a fixed ~4.0 GiB
before a single expert is offloaded, and `N_CPU_MOE` trades that 0.45 GiB-per-layer
expert slice against the VRAM budget. Measured on this box (32k ctx, mmproj):

| GPU target | `N_CPU_MOE` | VRAM used |
|------------|-------------|-----------|
| 12 GB      | 24          | 11.3 GiB  |
| 8 GB       | 33 (default)|  7.4 GiB  |
| 6 GB       | 37          |  5.5 GiB  |

Lower `N_CPU_MOE` by 1 per ~0.45 GiB of headroom you want (a card that also drives
a display needs some), or raise it to free VRAM. The KV cache is the other big
lever: halving `CTX_SIZE` to 16384 frees about 1.25 GiB, which is ~3 more expert
layers on the GPU.

### Choosing the GPU

    environment:
      CUDA_VISIBLE_DEVICES: "0"

### CUDA architecture

`CUDA_ARCH` in `.env` must include your GPU's compute capability, otherwise
CUDA finds no usable kernel image and falls back to CPU. 3060 -> 86.

    ./detect-cuda-arch.sh          # prints 86 on this machine
    ./detect-cuda-arch.sh --set    # writes CUDA_ARCH=86 into .env

Any of these give the same answer: `nvidia-smi --query-gpu=compute_cap`,
`cudaDeviceGetAttribute(cudaDevAttrComputeCapabilityMajor/Minor)` in the CUDA
runtime API, `torch.cuda.get_device_capability()`, or `nvcc -arch=native`
(which the `--dryrun` flag will print out without compiling).

The arch is pinned at build time on purpose: `docker build` has no GPU attached
(the driver is only injected into a running container that reserved a GPU), and
ggml's own "native" fallback then produces garbage archs - its
`ggml/src/ggml-cuda/CMakeLists.txt` says so in a comment. Several GPUs:
`CUDA_ARCH="86;89"`.

### CPU flags

The image builds the CPU backend with `-march=native` and AVX-VNNI disabled
(`GGML_AVX_VNNI_BUILD=OFF`). Do not turn AVX-VNNI on for this machine: this
Ryzen 9 7900X (Zen 4) has AVX512-VNNI but no VEX AVX-VNNI, so a VEX-encoded
`vpdpbusd` raises SIGILL, and it only shows up when some layer runs on the CPU.

`GGML_NATIVE_BUILD=ON` ties the image to the CPU of the machine that builds it.
Set it to `OFF` (and pick features explicitly) when the same image has to run
on a different CPU.

## Common operations

    docker compose logs -f llama          # server log
    docker compose restart llama
    docker compose down                   # stop, keeps the Open WebUI volume
    docker compose up -d --build          # rebuild after changing LLAMA_CPP_REF
    docker compose exec llama nvidia-smi
    docker compose exec llama llama-cli -m /models/<model> -ngl 0 -p hi -n 16

The llama image clones llama.cpp at build time, so moving to a newer upstream is
a one-liner: set `LLAMA_CPP_REF` in `.env` (a tag, branch or commit) and run
`docker compose up -d --build`. Nothing needs to be checked out next to this repo.

Changing the model: drop the `.gguf` into `models/`, set `MODEL_FILE` and
`MODEL_ALIAS` in `.env`, `docker compose up -d`. The alias is what Open WebUI
puts in its model picker; without it the model id is the full path inside the
container (`/models/...`).

## Vision

MiniCPM-V takes images as well as text. The compose command passes
`--mmproj /models/${MMPROJ_FILE}`, which loads the vision projector next to the
language model, so uploads in Open WebUI work. If the model does not show an
image button, enable the model's Vision capability in Open WebUI (Admin ->
Models, or the capability toggle in the model's settings) - Open WebUI does not
always auto-detect it for an arbitrary OpenAI-compatible endpoint. Set
`MMPROJ_FILE=` empty to run the model as text-only.

## Chatbot features

Configured in docker-compose.yml (open-webui service) and verified against the
running stack:

- Internet search: ENABLE_WEB_SEARCH + WEB_SEARCH_ENGINE=firecrawl, served by
  firecrawl-api inside this same compose. No API key, no rate limit, nothing
  leaves the machine, and it publishes no host port, so it cannot clash with any
  other firecrawl stack on the host.
- Page reading: WEB_LOADER_ENGINE=firecrawl, so "summarise this URL" and the
  expansion of search results go through the same local service.
- Search cost kept low: WEB_SEARCH_RESULT_COUNT=3 and
  BYPASS_EMBEDDING_AND_RETRIEVAL=true, so results are pasted into the prompt
  instead of being embedded and retrieved again.
- Documents / RAG: RAG_EMBEDDING_ENGINE empty with intfloat/multilingual-e5-small
  and the query/passage prefixes e5 expects, on the CPU. It is multilingual:
  a Spanish question scores 0.87 against an English passage and 0.76 against an
  unrelated one, so cross-lingual retrieval works.
- Long chats: ENABLE_CONTEXT_COMPACTION with a 20000-token threshold. The
  server has one 32k context shared by 4 slots, so a chat has to be compacted
  before it overflows.
- Fewer round trips: title generation on, follow-up suggestions and auto-tags
  off. Every background call costs seconds on a single GPU. Note the 0.11.x
  split: the chat UI decides which background tasks to request, from per-user
  interface settings, so ENABLE_FOLLOW_UP_GENERATION on its own does nothing to
  the UI - DEFAULT_INTERFACE_SETTINGS with autoFollowUps/autoTags false is the
  switch that actually removes them.
- Model preset: DEFAULT_MODELS and DEFAULT_MODEL_PARAMS (max_tokens 4096, since
  the reasoning this model emits counts against it).

Deliberately not enabled: image generation (no VRAM left), hybrid search and
rerankers (a second model plus embeddings for everything), a separate small
model for titles/compaction, subagents and channels.

Optional, one line each in the compose file:

- Image input: on. See the Vision section above (mmproj + the model's Vision
  capability).
- Code execution: already enabled with the pyodide engine, which runs Python in
  the browser. Real Python with a filesystem needs a Jupyter container.
- Hardening: after creating the admin account, set ENABLE_SIGNUP=false. The
  llama server itself has no API key and allows every CORS origin - add
  --api-key to its command and the same value as OPENAI_API_KEY if the box is
  reachable from outside.

### Firecrawl services

Open WebUI's search and page reading are served by five containers that come up
with this stack: firecrawl-api (the HTTP API on :3002, internal only),
firecrawl-playwright (renders pages), firecrawl-rabbitmq (queue), firecrawl-redis
(rate limiting and cache) and firecrawl-postgres (queue state). The API, browser
and database images are pulled from ghcr.io (firecrawl/firecrawl,
firecrawl/playwright-service, firecrawl/nuq-postgres), so no firecrawl source
checkout is needed.

They are internal on purpose: no host port is published, which keeps them clear
of any other firecrawl stack. To poke the API from the host, uncomment the
`ports:` block on firecrawl-api in docker-compose.yml and pick a free port (3002
is taken).

Queue state in redis and postgres is deliberately not persisted - if a crawl is
in flight while the stack restarts, that job is lost, which is fine for search.

### Changing a setting later

Environment variables only seed the database. With ENABLE_PERSISTENT_CONFIG
True (the default) a stored row always wins, so editing the compose file has no
effect on a setting that is already stored. Either change it in Admin Settings,
or delete the row and restart:

    docker compose exec open-webui python3 -c "import sqlite3; c=sqlite3.connect('/app/backend/data/webui.db'); c.execute(\"delete from config where key='web.search.result_count'\"); c.commit()"
    docker compose restart open-webui

Setting ENABLE_PERSISTENT_CONFIG=false instead makes the environment
authoritative, at the price of UI changes not surviving a restart.

### Throughput budget

There are no measured numbers for this model yet: some experts are always on the
CPU (the default `N_CPU_MOE=33` leaves most of them there), so generation is
partly CPU-bound and prompt processing is slow - 20k tokens of context can take a
long while before the first word appears. That is why search results and RAG
chunks are kept small, and why anything calling the model in the background is
switched off. Moving experts to the GPU (lowering `N_CPU_MOE`) is the main lever.

## Windows / WSL2

Not tested on Windows - everything here was built and verified on Linux. What is
expected to work, and what needs attention:

- GPU access needs Docker Desktop on the WSL 2 backend, a current NVIDIA Windows
  driver (R495+, Pascal or newer) and `wsl --update`. Docker Desktop supplies the
  runtime, so no daemon.json editing. Do not install an NVIDIA Linux driver
  inside WSL: the Windows driver is stubbed in as libcuda.so and the CUDA
  toolkit's bundled driver can overwrite it. Check first with
  `docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu22.04 nvidia-smi`.
- Rebuild the image there, do not copy this one. GGML_NATIVE_BUILD=ON bakes in
  the instruction set of the machine that builds it, so an image built here can
  fault on a different CPU. Set CUDA_ARCH to that machine's GPU (86, 89, 120).
- Keep the project inside the WSL2 filesystem, not on /mnt/c: reading the ~21 GB
  GGUF across the Windows drive mount is slow. The models/ hardlink cannot cross
  filesystems either - copy the .gguf instead of `ln`.
- A CRLF checkout breaks detect-cuda-arch.sh (`\r: command not found`). Use
  `git config --global core.autocrlf input`, or clone inside WSL.
- WSL2 takes about half the host RAM by default and this stack is heavy (model,
  Open WebUI, Firecrawl's Postgres/RabbitMQ/Redis/Playwright). Cap it in
  %UserProfile%\.wslconfig: `[wsl2]` with `memory=12GB` and `processors=8`.
- Port 3000 is sometimes inside a Hyper-V reserved range; `netsh int ipv4 show
  excludedportrange protocol=tcp` shows it, and WEBUI_PORT in .env moves it.
- Without an NVIDIA GPU, drop the `deploy:` block on the llama service and set
  N_GPU_LAYERS=0. It runs, at roughly 5 tok/s instead of 31.

## Troubleshooting

- `could not select device driver "" with capabilities: [[gpu]]` - the toolkit
  or the daemon runtime is missing. Install nvidia-container-toolkit, run
  `nvidia-ctk runtime configure --runtime=docker`, restart docker.
- `CUDA error: no kernel image is available for execution on the device` - the
  image was built for the wrong `CUDA_ARCH`; rebuild with the right one.
- Server runs but throughput looks like CPU - check `-ngl`. `docker compose
  exec llama nvidia-smi` must work and VRAM must be several GB.
- `Illegal instruction` (SIGILL) right after "loading model" - CPU backend
  built with AVX-VNNI. Rebuild the image; see the CPU flags section.
- Container never becomes healthy - wrong `MODEL_FILE`, or the context size
  does not fit in VRAM. Check `docker compose logs llama`.
