#!/usr/bin/env bash
# ============================================================
# monitor_services.sh -- QuantServe service health dashboard
#
# Checks:
#   1. Docker container status (serve, dashboard)
#   2. vLLM /health endpoint
#   3. vLLM /v1/models endpoint (lists loaded models + LoRA)
#   4. Streamlit ping
#   5. Adapter file presence
#
# Usage:
#   chmod +x scripts/monitor_services.sh
#   ./scripts/monitor_services.sh          # one-shot
#   watch -n 10 ./scripts/monitor_services.sh  # every 10s
# ============================================================

set -uo pipefail

VLLM_URL="${VLLM_BASE_URL:-http://localhost:8000}"
STREAMLIT_URL="http://localhost:8501"
ADAPTER_PATH="./models/fine_tuned_lora/adapter_config.json"

ok()   { echo "  [OK]   $1"; }
fail() { echo "  [FAIL] $1"; }
warn() { echo "  [WARN] $1"; }

echo ""
echo "============================================================"
echo "  QuantServe | Service Health Check  $(date '+%H:%M:%S')"
echo "============================================================"
echo ""

# -- 1. Container status --------------------------------------
echo "  [Containers]"
for name in quantserve-serve quantserve-dashboard; do
    status=$(docker inspect -f '{{.State.Status}}' "$name" 2>/dev/null || echo "not found")
    if [ "$status" = "running" ]; then
        ok "$name  ->  $status"
    else
        fail "$name  ->  $status"
    fi
done
echo ""

# -- 2. vLLM /health ------------------------------------------
echo "  [vLLM Server]"
http_code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "$VLLM_URL/health" 2>/dev/null || echo "000")
if [ "$http_code" = "200" ]; then
    ok "Health check  ->  HTTP $http_code"
else
    fail "Health check  ->  HTTP $http_code  (server not ready)"
fi

# -- 3. /v1/models --------------------------------------------
models_resp=$(curl -s --max-time 5 "$VLLM_URL/v1/models" 2>/dev/null || echo "")
if echo "$models_resp" | grep -q '"id"'; then
    model_ids=$(echo "$models_resp" | python3 -c "
import sys, json
data = json.load(sys.stdin)
for m in data.get('data', []):
    print('    -', m['id'])
" 2>/dev/null || echo "    (parse error)")
    ok "Models endpoint  ->  loaded:"
    echo "$model_ids"
else
    fail "Models endpoint  ->  no response or not ready"
fi
echo ""

# -- 4. Streamlit ---------------------------------------------
echo "  [Streamlit Dashboard]"
st_code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "$STREAMLIT_URL" 2>/dev/null || echo "000")
if [ "$st_code" = "200" ]; then
    ok "Dashboard  ->  HTTP $st_code  ($STREAMLIT_URL)"
else
    fail "Dashboard  ->  HTTP $st_code"
fi
echo ""

# -- 5. LoRA adapter ------------------------------------------
echo "  [Fine-Tuned LoRA Adapter]"
if [ -f "$ADAPTER_PATH" ]; then
    base=$(python3 -c "import json; c=json.load(open('$ADAPTER_PATH')); print(c.get('base_model_name_or_path','?'))" 2>/dev/null || echo "?")
    r=$(python3 -c "import json; c=json.load(open('$ADAPTER_PATH')); print(c.get('r','?'))" 2>/dev/null || echo "?")
    ok "Adapter found  ->  base: $base  rank: $r"
else
    warn "Adapter not found at $ADAPTER_PATH  (training not yet run)"
fi

echo ""
echo "============================================================"
echo ""
