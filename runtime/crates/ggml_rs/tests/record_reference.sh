#!/usr/bin/env bash
# Records the reference token IDs hard-coded in tests/model.rs, using llama.cpp as the known-good
# implementation. Only needed when changing a prompt or a model; the tests themselves don't need
# llama.cpp.
#
# Usage: tests/record_reference.sh <model.gguf> "<user message>" <n_tokens>
# Needs llama.cpp on PATH (`brew install llama.cpp`; the fixtures were recorded with 1.1.0).
#
# Prints the prompt's token IDs (the chat-formatted message, tokenized by llama.cpp) and the first
# <n_tokens> tokens llama.cpp generates greedily on the CPU. Generation stops early if the model
# produces end-of-sequence, just like the model would.
set -euo pipefail

model=$1
message=$2
n_tokens=$3
port=${PORT:-8089}

# SmolLM2's chat template for one user turn, ready for the assistant's reply.
prompt=$'<|im_start|>user\n'"$message"$'<|im_end|>\n<|im_start|>assistant\n'
prompt_ids=$(llama-tokenize -m "$model" -p "$prompt" --ids --no-bos --log-disable 2>/dev/null | tail -1)
echo "prompt:   $prompt_ids"

# CPU only (-ngl 0) and no flash attention, so llama.cpp does the same math as ggml_rs.
llama-server -m "$model" --port "$port" -ngl 0 -fa off -c 512 --log-disable >/dev/null 2>&1 &
server=$!
trap 'kill $server 2>/dev/null' EXIT
until curl -sf "localhost:$port/health" >/dev/null; do sleep 0.5; done

# Greedy decoding: top_k = 1 is the only sampler, so llama.cpp always takes the top token.
curl -s "localhost:$port/completion" -d "{
  \"prompt\": $prompt_ids, \"n_predict\": $n_tokens,
  \"samplers\": [\"top_k\"], \"top_k\": 1, \"temperature\": 0,
  \"return_tokens\": true, \"cache_prompt\": false
}" | python3 -c 'import json, sys
d = json.load(sys.stdin)
print("expected:", d["tokens"])
print("text:    ", repr(d["content"]))'
