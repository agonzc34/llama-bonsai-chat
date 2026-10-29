# Model and settings

## Why `bonsai-2:27b` comes from the Ollama library

The `models/` directory holds `Ternary-Bonsai-2-27B-PQ2_0.gguf`, which only runs in Prism ML's llama.cpp fork: `PQ2_0` (ggml type 142) and the Hadamard activation runtime are not in upstream llama.cpp, so Ollama rejects the file. Prism ML publishes an official Ollama build instead:

    bonsai-2:27b     8.3 GB     qwen35, Q2_0 weights, Q8_0 vision projector
                              256K context, vision, thinking, tool calling

The `.gguf` files in `models/` are untouched but unused; delete them if the ~8.5 GB matters.

## Sampling

`ollama show bonsai-2:27b` prints the baked-in parameters — exactly the sampling this stack wants: `temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0.05`.

Do not duplicate them in `.env`; Ollama does not read sampling parameters from the environment. Open WebUI sends the same values per request through `DEFAULT_MODEL_PARAMS`, plus `max_tokens 4096` (the reasoning the model emits counts against it).

## `.env` knobs

`.env` has the only settings that are not in the model itself:

    OLLAMA_MODEL=bonsai-2:27b
    CTX_SIZE=65536            # -> OLLAMA_CONTEXT_LENGTH
    OLLAMA_PORT=11435
    WEBUI_PORT=3000

`OLLAMA_NUM_PARALLEL=1` and `OLLAMA_KEEP_ALIVE=-1` live in the compose file: one slot, and the model stays loaded between chats.

## Context window

`CTX_SIZE` is the context window for the one slot, the same 64k the previous llama-server ran. The model supports up to 256K, but 64k of KV cache plus the weights overflows a 12 GB card: here Ollama keeps 80% of the layers on the GPU and the rest on the CPU (13 GB total, 11 GiB VRAM). Raise it in `.env` if you have a bigger GPU.

GPU layers are automatic; see [gpu.md](gpu.md) for the split, `ollama ps`, `OLLAMA_GPU_OVERHEAD` and `num_gpu`.

## Switching models

Set `OLLAMA_MODEL` in `.env` to any library name or tag, then:

    docker compose up -d

`ollama-init` pulls the new model, and Open WebUI picks it up from `DEFAULT_MODELS`. Any model works, but the rest of this stack (64k context, vision, compaction threshold) is tuned for `bonsai-2:27b`.
