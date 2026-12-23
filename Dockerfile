FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ARTIFACTS=/app/artifacts
COPY pyproject.toml README.md ./
COPY driftwatch ./driftwatch
RUN pip install --no-cache-dir ".[serve]" \
 && python -m driftwatch.train --dataset digits --model logreg --out /app/artifacts \
 && useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "driftwatch.service:app", "--host", "0.0.0.0", "--port", "8000"]
