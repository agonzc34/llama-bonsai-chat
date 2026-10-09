#!/bin/bash
# Print the CUDA compute capability of the local GPU as the value
# CMAKE_CUDA_ARCHITECTURES expects (8.6 -> 86).
#
#   ./detect-cuda-arch.sh            # print it
#   ./detect-cuda-arch.sh --set      # also write CUDA_ARCH=... into .env
#
# All GPUs are listed. A build must cover every GPU you intend to run on:
# then set CUDA_ARCH="86;89" in .env.
set -u
cd "$(dirname "$0")"

caps=""
if command -v nvidia-smi >/dev/null 2>&1; then
    caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)
fi

if [ -z "$caps" ]; then
    echo "no GPU visible (driver missing, or no --gpus / device reservation)" >&2
    exit 1
fi

# 8.6 -> 86 ; keep one entry per GPU, drop duplicates
arch=$(echo "$caps" | tr -d '.' | tr -d ' ' | sort -u | paste -sd';')

echo "$arch"

if [ "${1:-}" = "--set" ]; then
    if [ -f .env ]; then
        if grep -q '^CUDA_ARCH=' .env; then
            sed -i "s/^CUDA_ARCH=.*/CUDA_ARCH=$arch/" .env
        else
            echo "CUDA_ARCH=$arch" >> .env
        fi
        echo "wrote CUDA_ARCH=$arch to .env" >&2
        echo "now rebuild: docker compose up -d --build" >&2
    else
        echo ".env not found in $(pwd)" >&2
        exit 1
    fi
fi
