# ---- Frontend ----
FROM node:20-alpine AS web
WORKDIR /web
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- Application ----
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt requirements-llm.txt ./
RUN pip install -r requirements.txt && pip install -r requirements-llm.txt --index-url https://download.pytorch.org/whl/cpu \
    && pip install kagglehub==0.3.5
COPY atelier ./atelier
COPY data/plant ./data/plant
COPY corpus ./corpus
COPY docs ./docs
COPY scripts ./scripts
COPY README.md ./
COPY --from=web /web/dist ./frontend/dist
RUN mkdir -p data/raw models logs runs
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health')"
CMD ["sh", "-c", "python scripts/bootstrap.py && uvicorn atelier.api.app:app --host 0.0.0.0 --port 8000"]
