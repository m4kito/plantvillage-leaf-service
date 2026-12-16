#!/bin/zsh
set -e
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  if ! command -v python3.12 >/dev/null; then
    echo "Для первого запуска установите Python 3.12."
    read -r "?Нажмите Enter для выхода "
    exit 1
  fi
  python3.12 -m venv .venv
fi
if ! .venv/bin/python -c 'import numpy, PIL, onnxruntime' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r runtime.txt
fi
exec .venv/bin/python app.py --port 8765 --reuse --open
