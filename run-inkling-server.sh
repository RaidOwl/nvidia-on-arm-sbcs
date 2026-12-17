#!/bin/bash
export LD_LIBRARY_PATH=/home/raidowl/llama.cpp/build/bin
M=/mnt/network-models/hf-archive/Inkling-2-Mini-ggml-org/Inkling-2-Mini-IQ4_NL.gguf
exec /home/raidowl/llama.cpp/build/bin/llama-server \
  -m "$M" \
  -ngl 99 \
  -c 65536 \
  --host 0.0.0.0 \
  --port 8080 \
  --alias inkling2-mini \
  --jinja \
  --no-warmup
