# --port 8001 because FastAPI uses vLLM's default port 8000.
# The api-key must match VLLM_API_KEY in the repo's .env.
vllm serve "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
  --api-key "your_secret_token" \
  --gpu-memory-utilization 0.5 \
  --port 8001
