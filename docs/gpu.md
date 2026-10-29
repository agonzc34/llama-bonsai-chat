# GPU and CUDA

Nothing CUDA-related is installed in the container. The `ollama/ollama` image bundles the CUDA runtime and takes the driver from the host at start time, so the host needs a working driver (`nvidia-smi` prints your GPU) plus the NVIDIA Container Toolkit configured for Docker.

## Install the NVIDIA Container Toolkit

The commands below are the ones on the [Ollama Docker image page](https://hub.docker.com/r/ollama/ollama), which follow the [official install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

### Apt (Debian / Ubuntu)

Configure the repository:

    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
    sudo apt-get update

Install the packages:

    sudo apt-get install -y nvidia-container-toolkit

### Yum / Dnf (RHEL / Fedora)

Configure the repository:

    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo \
        | sudo tee /etc/yum.repos.d/nvidia-container-toolkit.repo

Install the packages:

    sudo yum install -y nvidia-container-toolkit

### Configure Docker to use the NVIDIA driver

    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker

## GPU reservation

Compose asks for the GPU with the usual block on the `ollama` service:

    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

That is the compose spelling of `docker run --gpus=all`. To pin one card on a multi-GPU host, uncomment `CUDA_VISIBLE_DEVICES` in the ollama service:

    environment:
      CUDA_VISIBLE_DEVICES: "0"

## Verify

Check from inside the container — the real proof, because the driver is injected from the host:

    docker compose exec ollama nvidia-smi

If `nvidia-smi` works there, CUDA works. `ollama ps` then shows whether the model actually landed on the GPU.

## GPU layers

Ollama has no `-ngl` equivalent: it measures free VRAM at load time and puts as many layers on the GPU as fit, the rest on the CPU.

    docker compose exec ollama ollama ps
    # NAME            SIZE     PROCESSOR          CONTEXT
    # bonsai-2:27b    13 GB    20%/80% CPU/GPU    65536

`PROCESSOR` showing a split means the model did not fit; lower `CTX_SIZE` (see [model.md](model.md)), or free VRAM. Throughput follows that split — measured on this RTX 3060 at the 20/80 split and 64k: ~19 tokens/s, against ~31 with everything on the GPU.

If you need to steer the split by hand, there is no `OLLAMA_NUM_GPU`: Ollama schedules layers itself. Two real knobs:

- `OLLAMA_GPU_OVERHEAD` (commented in `.env`) reserves bytes of VRAM per GPU, which pushes more layers to the CPU. Good for leaving room for another process; it is not a layer count.
- `num_gpu` is the exact per-model layer count. Set it in Open WebUI's model advanced parameters, or in a Modelfile (`PARAMETER num_gpu 33` + `ollama create`). Open WebUI's setting is stored in its database and seeds from `DEFAULT_MODEL_PARAMS` if you add it there.

## CPU-only

Drop the `deploy:` block from the `ollama` service. The model runs entirely on the CPU, at a few tokens/s instead of tens.
