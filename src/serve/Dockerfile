# Build from the project root:
#   docker build -f src/serve/Dockerfile -t loan-default-api .
# Serving image (W10 skeleton). Same base image and the same hashed lock
# file as the training image in the root Dockerfile (W04 golden rule:
# training container = serving container — no skew from different package
# versions).
FROM python:3.12-slim

ENV PYTHONHASHSEED=42 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes -r requirements.lock

COPY src/ src/
COPY params.yaml .

EXPOSE 8000
CMD ["uvicorn", "src.serve.main:app", "--host", "0.0.0.0", "--port", "8000"]
