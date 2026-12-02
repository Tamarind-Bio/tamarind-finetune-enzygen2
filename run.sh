#!/bin/bash
# Runs under set -u: every declared input needs a ${VAR:-default} fallback if you read it here.
# This tool has no @tm decorators (its finetune block is written by hand in config.json), so the SDK cannot switch to prediction mode
# from inside train.py: this script does it when the platform sets TAMARIND_MODE=predict.
set -euo pipefail
cd /app
if [ "${TAMARIND_MODE:-}" = "predict" ]; then
    exec python -m tamarind.finetune predict
fi
exec python train.py
