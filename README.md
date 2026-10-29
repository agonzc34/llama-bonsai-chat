# llama-bonsai chat stack

Ollama (`ollama/ollama:0.40.13`) serving Prism ML's `bonsai-2:27b` — ternary
`qwen35`, 26.9B parameters, vision projector — with Open WebUI in front and
Firecrawl for web search. No build step: both images come from their registries.

    llama-bonsai-chat/
      docker-compose.yml   ollama + ollama-init + open-webui + firecrawl (8 services)
      .env                 model, ports, context window
      models/              PQ2_0 gguf files - unused by this stack, see below
      README.md

## Quick start

    docker compose up -d

That pulls the Ollama image, starts the server, and the one-shot `ollama-init`
service pulls the 8.3 GB `bonsai-2:27b` into the `ollama-data` volume. The pull
is a no-op on later starts, so this is still the only command. Then open
http://localhost:3000 and create the first account (it becomes admin). The
Ollama API is on http://localhost:11435 (port 11434 is reserved for a native
Ollama on this box; `OLLAMA_PORT` in `.env` moves it), with the
OpenAI-compatible endpoint at `/v1`.

Watch the pull the first time:

    docker compose logs -f ollama-init

## Why the model comes from the Ollama library

The `models/` directory holds `Ternary-Bonsai-2-27B-PQ2_0.gguf`, which only
runs in Prism ML's llama.cpp fork: `PQ2_0` (ggml type 142) and the Hadamard
activation runtime are not in upstream llama.cpp, so Ollama rejects the file.
Prism ML publishes an official Ollama build instead:

    bonsai-2:27b     8.3 GB     qwen35, Q2_0 weights, Q8_0 vision projector
                              256K context, vision, thinking, tool calling

`ollama show bonsai-2:27b` prints the baked-in parameters — exactly the
sampling this stack wants: `temperature 1.0`, `top_p 0.95`, `top_k 20`,
`min_p 0.05`.
Do not duplicate them in `.env`; Ollama does not read sampling parameters from
the environment. Open WebUI still sends the same values per request through
`DEFAULT_MODEL_PARAMS`, plus `max_tokens 4096` (the reasoning the model emits
counts against it).

The old `.gguf` files in `models/` are untouched but unused; delete them if the
~8.5 GB matters.

## Model settings

`.env` has the only knob that is not in the model itself:

    OLLAMA_MODEL=bonsai-2:27b
    CTX_SIZE=65536            # -> OLLAMA_CONTEXT_LENGTH
    OLLAMA_PORT=11435
    WEBUI_PORT=3000

`CTX_SIZE` is the context window for the one slot (`OLLAMA_NUM_PARALLEL=1`), the
same 64k the old llama-server ran. The model supports up to 256K, but 64k of KV
cache plus the weights overflows a 12 GB card: here Ollama keeps 80% of the
layers on the GPU and the rest on the CPU (13 GB total, 11 GiB VRAM). Raise it
in `.env` if you have a bigger GPU.

GPU layers are not a setting: Ollama measures free VRAM at load time and puts
as many layers on the GPU as fit, the rest on the CPU. There is no `-ngl`
equivalent to tune. Check what it decided:

    docker compose exec ollama ollama ps
    # NAME            SIZE     PROCESSOR          CONTEXT
    # bonsai-2:27b    13 GB    20%/80% CPU/GPU    65536

`PROCESSOR` showing a split means the model did not fit; lower `CTX_SIZE`, or
free VRAM. Throughput follows that split — measured on this RTX 3060 at the
20/80 split and 64k: ~19 tokens/s, against ~31 with everything on the GPU.

If you need to steer the split by hand, there is no `OLLAMA_NUM_GPU`: Ollama
schedules layers itself. Two real knobs:

- `OLLAMA_GPU_OVERHEAD` (commented in `.env`) reserves bytes of VRAM per GPU,
  which pushes more layers to the CPU. Good for leaving room for another
  process; it is not a layer count.
- `num_gpu` is the exact per-model layer count. Set it in Open WebUI's model
  advanced parameters, or in a Modelfile (`PARAMETER num_gpu 33` + `ollama
  create`). Open WebUI's setting is stored in its database and seeds from
  `DEFAULT_MODEL_PARAMS` if you add it there.

## GPU access

Nothing CUDA-related is installed in the container. The `ollama/ollama` image
bundles the CUDA runtime and takes the driver from the host at start time.

On the host you need a working driver (`nvidia-smi` prints your GPU) and
`nvidia-container-toolkit` configured for Docker:

    sudo apt-get install -y nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker

Compose asks for the GPU with the usual block:

    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

which is the compose spelling of `docker run --gpus all`. To pin one card on a
multi-GPU host, uncomment `CUDA_VISIBLE_DEVICES` in the ollama service.

Verify from inside a container — this is the real proof, because the driver is
injected from the host:

    docker compose exec ollama nvidia-smi

If `nvidia-smi` works there, CUDA works. `ollama ps` then shows whether the
model actually landed on the GPU.

## Common operations

    docker compose logs -f ollama          # server log
    docker compose logs -f ollama-init     # first-run pull
    docker compose restart ollama
    docker compose down                    # keeps ollama-data and open-webui-data
    docker compose exec ollama ollama list
    docker compose exec ollama ollama ps
    docker compose exec ollama ollama run bonsai-2:27b "hola"

Changing the model: set `OLLAMA_MODEL` in `.env` (any library name or tag), then
`docker compose up -d` — `ollama-init` pulls the new one. Open WebUI picks it up
from `DEFAULT_MODELS`.

## Chatbot features

Configured in docker-compose.yml (open-webui service) and verified against the
running stack:

- Internet search: ENABLE_WEB_SEARCH + WEB_SEARCH_ENGINE=firecrawl, served by
  firecrawl-api inside this same compose. No API key, no rate limit, nothing
  leaves the machine, and it publishes no host port, so it cannot clash with the
  separate firecrawl stack in ../firecrawl (which this stack leaves alone).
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
  server has one 64k context for the one slot, so a chat has to be compacted
  before it overflows.
- Fewer round trips: title generation on, follow-up suggestions and auto-tags
  off. Every background call costs seconds on a single GPU. Note the 0.11.x
  split: the chat UI decides which background tasks to request, from per-user
  interface settings, so ENABLE_FOLLOW_UP_GENERATION on its own does nothing to
  the UI - DEFAULT_INTERFACE_SETTINGS with autoFollowUps/autoTags false is the
  switch that actually removes them.
- Model preset: DEFAULT_MODELS and DEFAULT_MODEL_PARAMS (max_tokens 4096).

Deliberately not enabled: image generation (no VRAM left), hybrid search and
rerankers (a second model plus embeddings for everything), a separate small
model for titles/compaction, subagents and channels.

Optional, one line each in the compose file:

- Code execution: already enabled with the pyodide engine, which runs Python in
  the browser. Real Python with a filesystem needs a Jupyter container.
- Hardening: after creating the admin account, set ENABLE_SIGNUP=false. Ollama
  itself has no API key: it is bound on the host port and, like any Ollama
  server, accepts every request it receives. Keep `OLLAMA_PORT` unpublished (or
  firewall it) if the box is reachable from outside.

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

## Disk

- `ollama-data` volume: ~9 GB (model + projector + manifest).
- `open-webui-data` volume: chats, uploads, embedding cache.
- `models/`: ~8.5 GB of old PQ2_0 GGUF, unused by this stack.

## Windows / WSL2

Not tested on Windows - everything here was built and verified on Linux. What is
expected to work, and what needs attention:

- GPU access needs Docker Desktop on the WSL 2 backend, a current NVIDIA Windows
  driver (R495+, Pascal or newer) and `wsl --update`. Docker Desktop supplies the
  runtime, so no daemon.json editing. Do not install an NVIDIA Linux driver
  inside WSL: the Windows driver is stubbed in as libcuda.so and the CUDA
  toolkit's bundled driver can overwrite it. Check first with
  `docker run --rm --gpus all ollama/ollama:0.40.13 nvidia-smi`.
- Keep the project inside the WSL2 filesystem, not on /mnt/c: the Ollama volume
  and its 8.3 GB model should not live on the Windows drive mount.
- WSL2 takes about half the host RAM by default and this stack is heavy (model,
  Open WebUI, Firecrawl's Postgres/RabbitMQ/Redis/Playwright). Cap it in
  %UserProfile%\.wslconfig: `[wsl2]` with `memory=12GB` and `processors=8`.
- Port 3000 is sometimes inside a Hyper-V reserved range; `netsh int ipv4 show
  excludedportrange protocol=tcp` shows it, and WEBUI_PORT in .env moves it.
- Without an NVIDIA GPU, drop the `deploy:` block on the ollama service. Ollama
  runs on the CPU, at a few tokens/s instead of tens.

## Troubleshooting

- `pull model manifest: file does not exist` in `ollama-init` - the tag in
  `OLLAMA_MODEL` is wrong; check https://ollama.com/library/bonsai-2.
- `ollama-init` exited without pulling - `docker compose up ollama-init` reruns
  it; check `docker compose logs ollama-init`.
- Server runs but throughput looks like CPU - `docker compose exec ollama
  ollama ps` shows the GPU/CPU split; `nvidia-smi` must work inside the
  container. A partial split means the context/VRAM budget is too tight.
- Open WebUI lists no models - `ollama list` must show `bonsai-2:27b`, and
  `OLLAMA_BASE_URL` must be `http://ollama:11434` (service name, not localhost).
- Container never becomes healthy - check `docker compose logs ollama`; the
  context size may not fit in VRAM.
- Firecrawl's RabbitMQ shows unhealthy right after a cold start - its
  healthcheck has a 5 s timeout and can lose the race while everything boots.
  It turns healthy on the next check; `docker compose up -d` again resumes the
  services that were held back.
