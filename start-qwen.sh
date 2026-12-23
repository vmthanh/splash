#!/usr/bin/env bash
# Start Splash with Qwen3.6-35B-A3B on a 16 GB Mac and open its chat page.
#
#   ./start-qwen.sh                        8K context, 9G memory, port 8000
#   CONTEXT=16K ./start-qwen.sh            longer chats
#   MEMORY=8G ./start-qwen.sh              if it says "not enough free memory"
#   PORT=8001 ./start-qwen.sh              another port
#   OPEN=0 ./start-qwen.sh                 do not open the browser
#
# Further arguments go to `splash serve`. Stop with Ctrl+C.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

MODEL=${MODEL:-unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL}
CONTEXT=${CONTEXT:-8K}
MEMORY=${MEMORY:-9G}
PORT=${PORT:-8000}
OPEN=${OPEN:-1}
URL="http://127.0.0.1:$PORT"

# The build also runs python3, which must be 3.12 or later.
if [[ -x .venv/bin/python ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
fi

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is in use. Stop that program, or run: PORT=8001 $0" >&2
  exit 1
fi

# Open the chat page once the server answers; give up if it stops first.
if [[ $OPEN == 1 ]]; then
  server=$$
  (
    while kill -0 "$server" 2>/dev/null; do
      if curl -sf -m 2 -o /dev/null "$URL/v1/models"; then
        open "$URL"
        break
      fi
      sleep 1
    done
  ) &
fi

# One concurrent request turns on the faster expert streaming on M1 and M2.
exec ./splash serve \
  --model "$MODEL" \
  --language-only \
  --max-concurrent-requests 1 \
  --max-context "$CONTEXT" \
  --max-memory "$MEMORY" \
  --port "$PORT" \
  "$@"
