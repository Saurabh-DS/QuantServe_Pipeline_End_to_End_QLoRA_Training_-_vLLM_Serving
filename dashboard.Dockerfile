# ============================================================
# QuantServe-8G | Dashboard Container
# ============================================================
# Optimized python:3.11-slim image for the Streamlit dashboard.
#
# Design decisions:
#   - python:3.11-slim (not full python:3.11) removes test suites,
#     man pages, and doc files — saves ~150MB.
#   - deepeval is NOT installed here; it lives in eval/ which is
#     run separately. Removing it saves ~400MB of transitive deps.
#   - nvidia-ml-py is kept for live VRAM telemetry in the sidebar.
#   - pandas is added for the Training tab loss curve chart.
#   - No CUDA, torch, or transformers — this container does zero
#     GPU compute; it only calls the vLLM REST API.
# ============================================================

FROM python:3.11-slim

WORKDIR /app

# Install only what the dashboard actually needs
RUN pip install --no-cache-dir \
    "streamlit>=1.30.0"       \
    "openai>=1.12.0"          \
    "nvidia-ml-py>=12.535.133" \
    "pandas>=2.0.0"

# Expose Streamlit port
EXPOSE 8501

CMD ["streamlit", "run", "ui/comparison_dashboard.py", \
    "--server.port", "8501", \
    "--server.address", "0.0.0.0", \
    "--server.headless", "true"]
