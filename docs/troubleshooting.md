# Troubleshooting

- `pull model manifest: file does not exist` in `ollama-init` - the tag in `OLLAMA_MODEL` is wrong; check https://ollama.com/library/bonsai-2.
- `ollama-init` exited without pulling - `docker compose up ollama-init` reruns it; check `docker compose logs ollama-init`.
- `could not select device driver "" with capabilities: [[gpu]]` - the NVIDIA Container Toolkit is missing or Docker was not configured for it. Follow [gpu.md](gpu.md#install-the-nvidia-container-toolkit).
- Server runs but throughput looks like CPU - `docker compose exec ollama ollama ps` shows the GPU/CPU split; `nvidia-smi` must work inside the container. A partial split means the context/VRAM budget is too tight.
- Open WebUI lists no models - `ollama list` must show `bonsai-2:27b`, and `OLLAMA_BASE_URL` must be `http://ollama:11434` (service name, not localhost).
- Container never becomes healthy - check `docker compose logs ollama`; the context size may not fit in VRAM.
- Firecrawl's RabbitMQ shows unhealthy right after a cold start - its healthcheck has a 5 s timeout and can lose the race while everything boots. It turns healthy on the next check; `docker compose up -d` again resumes the services that were held back.

## Windows / WSL2

Not tested on Windows - everything here was built and verified on Linux. What is expected to work, and what needs attention:

- GPU access needs Docker Desktop on the WSL 2 backend, a current NVIDIA Windows driver (R495+, Pascal or newer) and `wsl --update`. Docker Desktop supplies the runtime, so no daemon.json editing and no NVIDIA Container Toolkit install inside WSL. Do not install an NVIDIA Linux driver there either: the Windows driver is stubbed in as libcuda.so and the CUDA toolkit's bundled driver can overwrite it. Check first with `docker run --rm --gpus all ollama/ollama:0.40.13 nvidia-smi`.
- Keep the project inside the WSL2 filesystem, not on /mnt/c: the Ollama volume and its 8.3 GB model should not live on the Windows drive mount.
- WSL2 takes about half the host RAM by default and this stack is heavy (model, Open WebUI, Firecrawl's Postgres/RabbitMQ/Redis/Playwright). Cap it in %UserProfile%\.wslconfig: `[wsl2]` with `memory=12GB` and `processors=8`.
- Port 3000 is sometimes inside a Hyper-V reserved range; `netsh int ipv4 show excludedportrange protocol=tcp` shows it, and WEBUI_PORT in .env moves it.
- Without an NVIDIA GPU, drop the `deploy:` block on the ollama service. Ollama runs on the CPU, at a few tokens/s instead of tens.
