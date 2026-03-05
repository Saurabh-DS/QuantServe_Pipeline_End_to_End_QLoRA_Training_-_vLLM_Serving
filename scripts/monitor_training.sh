#!/usr/bin/env bash
# ============================================================
# monitor_training.sh -- Live training log monitor
# Works with both persistent and ephemeral (--rm) containers.
#
# Usage (run in a separate terminal WHILE training is running):
#   chmod +x scripts/monitor_training.sh
#   ./scripts/monitor_training.sh
# ============================================================

set -uo pipefail

LOSS_LOG="./runs/training_loss.log"

echo "============================================================"
echo "  QuantServe | Training Monitor"
echo "  Loss log  : $LOSS_LOG"
echo "  Waiting for training container to start..."
echo "============================================================"
echo ""

# Wait for the train service container to appear
while true; do
    CONTAINER_ID=$(docker compose --profile train ps -q train 2>/dev/null | head -1)
    if [ -n "$CONTAINER_ID" ]; then
        echo "  Container found: $CONTAINER_ID"
        break
    fi
    echo "  Waiting for training container..."
    sleep 3
done

echo "  Streaming logs... (Ctrl+C to stop)"
echo ""

# Stream logs, colour-code key lines
docker compose --profile train logs -f train 2>&1 | while IFS= read -r line; do
    if echo "$line" | grep -qE "'loss':|\"loss\":|loss =|Loss:"; then
        echo -e "\033[32m$line\033[0m"   # green  = loss
        echo "$line" | sed 's/\x1B\[[0-9;]*[mK]//g' >> "$LOSS_LOG"
    elif echo "$line" | grep -qE "ERROR|Error|Traceback|exception"; then
        echo -e "\033[31m$line\033[0m"   # red    = error
    elif echo "$line" | grep -qE "epoch|Epoch|step [0-9]|Saving|saved|Adapter"; then
        echo -e "\033[34m$line\033[0m"   # blue   = progress
    else
        echo "$line"
    fi
done
