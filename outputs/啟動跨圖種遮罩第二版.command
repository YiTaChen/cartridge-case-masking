#!/bin/zsh
set -eu
folder="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ -f "$folder/work/mm_next/app/serve.py" ]]; then
  workspace="$folder"
else
  workspace="$(cd -- "$folder/.." && pwd)"
fi
program="$workspace/work/mm_next/app/serve.py"
python="$workspace/work/model_venv/bin/python"
if [[ ! -x "$python" ]]; then
  python="$workspace/.venv/bin/python"
fi
if [[ ! -f "$program" || ! -x "$python" ]]; then
  printf '%s\n' '找不到第二版程式或 Python 環境。請先解壓程式包，並依 README 安裝。'
  exit 1
fi
if [[ -d "$workspace/work/gray_uplift/torch_deps" ]]; then
  export PYTHONPATH="$workspace/work/gray_uplift/torch_deps${PYTHONPATH:+:$PYTHONPATH}"
fi
if ! command -v node >/dev/null 2>&1; then
  printf '%s\n' '找不到 Node.js。請依 README 安裝後重試。'
  exit 1
fi
scratch="$(mktemp -d -t mask-v2)"
pid=""
trap 'if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi; rm -rf -- "$scratch"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cd -- "$workspace"
"$python" "$program" --port 0 --ready-file "$scratch/url" &
pid=$!
for iteration in {1..60}; do
  if [[ -s "$scratch/url" ]]; then
    url="$(cat "$scratch/url")"
    open -a 'Google Chrome' "$url"
    wait "$pid"
    exit 0
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid"
    exit 1
  fi
  sleep .25
done
printf '%s\n' '第二版啟動超時。請查看本視窗的程式訊息。'
exit 1
