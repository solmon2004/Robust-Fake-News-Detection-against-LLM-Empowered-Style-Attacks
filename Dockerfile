FROM node:22-alpine AS web-build
WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models/unified_lun_pf \
    ORT_INTRA_THREADS=1 \
    PYTHONPATH=/app/src

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install \
    "fastapi>=0.111,<1.0" \
    "uvicorn[standard]>=0.30,<1.0" \
    "onnxruntime>=1.18,<2.0" \
    "tokenizers>=0.20,<1.0" \
    "numpy>=1.26,<3.0" \
    "pydantic>=2.7,<3.0"

COPY src/ /app/src/
COPY --from=web-build /web/dist /app/web/dist

ARG MODEL_RELEASE_URL=https://github.com/solmon2004/Robust-Fake-News-Detection-against-LLM-Empowered-Style-Attacks/releases/download/v1.0.0
RUN mkdir -p "${MODEL_DIR}/eval_out" \
    && curl -fsSL "${MODEL_RELEASE_URL}/encoder_int8.onnx" -o "${MODEL_DIR}/encoder_int8.onnx" \
    && curl -fsSL "${MODEL_RELEASE_URL}/head_weights.npz" -o "${MODEL_DIR}/head_weights.npz" \
    && curl -fsSL "${MODEL_RELEASE_URL}/tokenizer.json" -o "${MODEL_DIR}/tokenizer.json" \
    && curl -fsSL "${MODEL_RELEASE_URL}/serving_meta.json" -o "${MODEL_DIR}/serving_meta.json" \
    && (curl -fsSL "${MODEL_RELEASE_URL}/eval_report.json" -o "${MODEL_DIR}/eval_out/eval_report.json" || true)

EXPOSE 8000
CMD ["sh", "-c", "uvicorn fakenews.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
