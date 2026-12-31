# Build the validated release before assembling the serving-only runtime.
FROM python:3.12-slim AS builder
WORKDIR /build
COPY gpa_predictor/ gpa_predictor/
COPY dashboard/ dashboard/
COPY docs/V2/statistics.json docs/V2/statistics.json
COPY docs/V3/experiments.json docs/V3/experiments.json
COPY docs/V4/audit.json docs/V4/audit.json
COPY student_performance.csv .
RUN python -m gpa_predictor.release --output /release

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY gpa_predictor/ gpa_predictor/
COPY dashboard/ dashboard/
COPY --from=builder /release/ /app/release/
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/healthz',timeout=2).close()"
CMD ["python","-m","gpa_predictor.service","--release","/app/release","--server","waitress","--host","0.0.0.0","--port","8765"]
