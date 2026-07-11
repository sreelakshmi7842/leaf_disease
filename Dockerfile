# syntax=docker/dockerfile:1
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements-api.txt .
RUN pip install --prefix=/install --no-cache-dir -r requirements-api.txt

FROM python:3.11-slim AS runtime
# Install curl for HEALTHCHECK dependency
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /install /usr/local
COPY app/ app/
COPY src/ src/
COPY models/ models/

ENV MODEL_PATH=/app/models/checkpoints/leafcnn_20260628_acc_0.992.pth \
    CLASS_NAMES_PATH=/app/models/class_names.json \
    DISEASE_THRESHOLD=0.35

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
