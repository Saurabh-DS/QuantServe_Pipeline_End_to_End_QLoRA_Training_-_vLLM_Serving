#!/usr/bin/env bash
# ============================================================
# monitor_gpu.sh -- Live GPU VRAM & utilisation monitor
#
# Usage:
#   chmod +x scripts/monitor_gpu.sh
#   ./scripts/monitor_gpu.sh          # refresh every 2s
#   ./scripts/monitor_gpu.sh 5        # refresh every 5s
# ============================================================

INTERVAL=${1:-2}

echo "============================================================"
echo "  QuantServe | GPU Monitor   (Ctrl+C to stop)"
echo "  Refresh interval: ${INTERVAL}s"
echo "============================================================"
echo ""

while true; do
    clear
    echo "  $(date '+%H:%M:%S')  |  QuantServe GPU Monitor"
    echo "============================================================"

    # nvidia-smi summary
    nvidia-smi \
        --query-gpu=name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
        --format=csv,noheader,nounits \
    | awk -F',' '{
        printf "  GPU      : %s\n",  $1
        printf "  Temp     : %s C\n", $2
        printf "  GPU Util : %s%%\n", $3
        printf "  Mem Util : %s%%\n", $4
        printf "  VRAM     : %s / %s MB\n", $5, $6
        printf "  Power    : %s W\n",  $7
    }'

    echo ""
    echo "============================================================"

    # Show which containers are using the GPU
    echo "  Container GPU Processes:"
    nvidia-smi --query-compute-apps=pid,used_memory,name \
        --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' '{printf "    PID %-8s  VRAM %-6s MB  %s\n", $1, $2, $3}' \
    || echo "    (none)"

    echo ""
    sleep "$INTERVAL"
done
