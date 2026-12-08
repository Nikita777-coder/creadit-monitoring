FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir "prometheus-client>=0.21"
COPY src/metrics_server.py src/prometheus_export.py /app/
EXPOSE 8000
CMD ["python", "metrics_server.py"]
