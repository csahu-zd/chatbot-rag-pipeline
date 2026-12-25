FROM python:3.11-slim
WORKDIR /lab
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.6,<2.9" \
    && pip install --no-cache-dir ".[documents,local-hf,langgraph,langchain]"
ENV DATABASE_PATH=/data/lab.sqlite3 DEBUG=false
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
