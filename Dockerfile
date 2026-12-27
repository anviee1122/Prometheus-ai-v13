FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m appuser && mkdir -p /data && chown appuser /data
COPY *.py ./
COPY static ./static
COPY assets ./assets
USER appuser
ENV PROMETHEUS_MONGO_MOCK=1
EXPOSE 8010
CMD ["sh","-c","python -m uvicorn main:app --host 0.0.0.0 --port ${PORT:-8010}"]
