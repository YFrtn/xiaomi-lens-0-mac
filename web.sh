#!/bin/bash
# Веб-демо Xiaomi-Lens-0: откроется в браузере на http://127.0.0.1:7860
unset PYTHONPATH PYTHONHOME
cd "$(dirname "$0")"
PYTORCH_ENABLE_MPS_FALLBACK=1 exec .venv/bin/python app_mac.py "$@"
