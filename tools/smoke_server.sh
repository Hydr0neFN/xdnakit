#!/bin/bash
# smoke_server.sh MODEL_DIR IMAGE [PORT] [python]: start the server (CPU backend), call every endpoint once, stop it.
# Prints status codes and the first bytes of each answer. Needs torch + transformers + fastapi + uvicorn.
M=${1:?model dir}; I=${2:?image file}; P=${3:-18099}; PY=${4:-python3}
cd "$(dirname "$0")/.."
nice -n 10 "$PY" -m server --model-dir "$M" --port "$P" --threads 3 > /tmp/smoke_server.$$.log 2>&1 &
S=$!
for _ in $(seq 60); do curl -sf "localhost:$P/health" > /dev/null && break; sleep 1; done
echo "GET /health:"; curl -s "localhost:$P/health"; echo
echo "GET /v1/models:"; curl -s "localhost:$P/v1/models"; echo
echo "POST /v1/layout (raw image):"; curl -s -w ' http=%{http_code}\n' -H "Content-Type: image/png" --data-binary @"$I" "localhost:$P/v1/layout" | cut -c1-600
echo "POST /v1/ocr:"; curl -s -w ' http=%{http_code}\n' -X POST "localhost:$P/v1/ocr"
echo "server RSS kB: $(ps -o rss= -p $S)"
kill $S; wait $S 2>/dev/null; tail -2 /tmp/smoke_server.$$.log
