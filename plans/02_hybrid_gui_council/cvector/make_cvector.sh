#!/usr/bin/env bash
set -euo pipefail
DRY_RUN=1
METHOD=pca
MODEL=BRAIN.gguf
OUT=cvec.gguf
POSITIVE=cvector/data/positive.txt
NEGATIVE=cvector/data/negative.txt
GENERATOR=llama-cvector-generator
while (($#)); do
  case "$1" in
    -h|--help)
      echo "Usage: $0 [--dry-run|--execute] [--method pca|mean] [--model GGUF] [--output GGUF]"
      echo "          [--positive FILE] [--negative FILE] [--generator BIN]"
      echo "Dry-run (default) prints the llama-cvector-generator command; --execute runs it."
      exit 0 ;;
    --execute) DRY_RUN=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --method) METHOD=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --output) OUT=$2; shift 2 ;;
    --positive) POSITIVE=$2; shift 2 ;;
    --negative) NEGATIVE=$2; shift 2 ;;
    --generator) GENERATOR=$2; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$METHOD" == pca || "$METHOD" == mean ]] || { echo 'method must be pca or mean' >&2; exit 2; }
cmd=("$GENERATOR" -m "$MODEL" --positive-file "$POSITIVE" --negative-file "$NEGATIVE" -o "$OUT" --method "$METHOD" -ngl 99)
if [[ "$METHOD" == pca ]]; then cmd+=(--pca-batch 100 --pca-iter 1000); fi
if ((DRY_RUN)); then printf '%q ' "${cmd[@]}"; printf '\n'; else "${cmd[@]}"; fi
