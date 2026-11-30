#!/bin/bash
# Xiaomi-Lens-0 on Mac (Apple GPU / MPS), command line. Unofficial.
# Использование / Usage:
#   ./run.sh <photo> "<what to find, in English>" [output.jpg]
# Пример / Example:
#   ./run.sh photo.jpg "red car"
unset PYTHONPATH PYTHONHOME
cd "$(dirname "$0")"
IMG="$1"; WHAT="$2"; OUT="${3:-${IMG%.*}_lens.jpg}"
if [ -z "$IMG" ] || [ -z "$WHAT" ]; then
  echo "Usage: ./run.sh <photo> \"<what to find, in English>\" [output.jpg]"; exit 1
fi
# Local weights if present, otherwise download from Hugging Face on first run.
CKPT="${LENS_CHECKPOINT:-checkpoints/Xiaomi-Lens-0}"
[ -d "$CKPT" ] || CKPT="xiaomi-research/Xiaomi-Lens-0"
PYTORCH_ENABLE_MPS_FALLBACK=1 exec .venv/bin/python infer.py \
  --checkpoint "$CKPT" \
  --image "$IMG" \
  --text "Locate all instances in the image that match the description \"$WHAT\". Report bbox coordinates and masks." \
  --output "$OUT" --draw-bbox
