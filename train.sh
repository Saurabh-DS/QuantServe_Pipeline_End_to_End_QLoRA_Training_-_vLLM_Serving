#!/usr/bin/env bash
# ============================================================
# train.sh -- Safe training launcher for 8 GB VRAM systems
#
# Stops the vLLM serve container first (frees ~6 GB VRAM),
# runs training, then restarts serve automatically.
#
# Usage:
#   chmod +x train.sh
#   ./train.sh
# ============================================================

set -euo pipefail

echo "============================================================"
echo "  QuantServe | Training Launcher"
echo "  Note: serve container will be stopped during training"
echo "============================================================"
echo ""

# -- Step 1: Stop serve to free VRAM --------------------------
echo "[1/3] Stopping vLLM serve container..."
docker compose stop serve 2>/dev/null && echo "  [OK] serve stopped" || echo "  [INFO] serve was not running"
echo ""

# -- Step 2: Run training -------------------------------------
echo "[2/3] Launching training..."
echo "      Monitor in another terminal: docker compose --profile train logs -f train"
echo ""
docker compose --profile train run --rm train
TRAIN_EXIT=$?
echo ""

# -- Step 3: Restart serve ------------------------------------
echo "[3/3] Restarting vLLM serve container (picking up latest config)..."
docker compose up -d serve          # up -d re-reads docker-compose.yml; restart does NOT
echo "  [OK] serve restarting (takes ~60s to load model)"

echo ""
echo "============================================================"
if [ $TRAIN_EXIT -eq 0 ]; then
  echo "  [DONE] Training complete. Adapter at: ./models/fine_tuned_lora/"
  echo "         Refresh the dashboard Training tab to see the loss curve."
else
  echo "  [FAIL] Training exited with code $TRAIN_EXIT."
  echo "         Run: docker compose --profile train logs train"
fi
echo "============================================================"
