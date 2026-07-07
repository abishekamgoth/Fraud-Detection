# --- Base image -------------------------------------------------------
FROM python:3.11-slim AS base

WORKDIR /app

# System deps needed by lightgbm/catboost/xgboost wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

EXPOSE 8000

# Default: serve the FastAPI app. Override CMD for the Streamlit
# dashboard service (see docker-compose.yml).
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
