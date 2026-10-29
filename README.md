# llama-bonsai chat stack

Ollama (`ollama/ollama:0.40.13`) serving Prism ML's `bonsai-2:27b` — ternary `qwen35`, 26.9B parameters, vision projector — with Open WebUI in front and Firecrawl for web search. No build step: both images come from their registries.

    llama-bonsai-chat/
      docker-compose.yml   ollama + ollama-init + open-webui + firecrawl (8 services)
      .env                 model, ports, context window
      models/              PQ2_0 gguf files - unused by this stack (see docs/model.md)
      docs/
        gpu.md             CUDA, NVIDIA Container Toolkit, GPU layers
        model.md           model choice, context, sampling, switching models
        chatbot.md         Open WebUI features, Firecrawl, stored settings
        troubleshooting.md failures and Windows / WSL2
      README.md

## Quick start

    docker compose up -d

That pulls the Ollama image, starts the server, and the one-shot `ollama-init` service pulls the 8.3 GB `bonsai-2:27b` into the `ollama-data` volume. The pull is a no-op on later starts. Then open http://localhost:3000 and create the first account (it becomes admin).

- Ollama API: http://localhost:11435 (port 11434 is reserved for a native Ollama on this box; `OLLAMA_PORT` in `.env` moves it)
- OpenAI-compatible API: http://localhost:11435/v1
- Open WebUI: http://localhost:3000

Watch the first pull:

    docker compose logs -f ollama-init

## Documentation

- [docs/gpu.md](docs/gpu.md) — NVIDIA Container Toolkit install, GPU reservation, layer split
- [docs/model.md](docs/model.md) — `bonsai-2:27b`, context, sampling, changing models
- [docs/chatbot.md](docs/chatbot.md) — search, RAG, background tasks, Firecrawl
- [docs/troubleshooting.md](docs/troubleshooting.md) — failures, Windows / WSL2

## Common operations

    docker compose logs -f ollama          # server log
    docker compose logs -f ollama-init     # first-run pull
    docker compose restart ollama
    docker compose down                    # keeps ollama-data and open-webui-data
    docker compose exec ollama ollama list
    docker compose exec ollama ollama ps
    docker compose exec ollama ollama run bonsai-2:27b "hola"

## Disk

- `ollama-data` volume: ~9 GB (model + projector + manifest).
- `open-webui-data` volume: chats, uploads, embedding cache.
- `models/`: ~8.5 GB of PQ2_0 GGUF, unused by this stack.
