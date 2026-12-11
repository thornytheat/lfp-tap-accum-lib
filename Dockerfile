FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    LFP_TAP_DB=/data/cathode_ledger.sqlite3

WORKDIR /app

COPY config /app/config
COPY src /app/src
COPY tests /app/tests

RUN mkdir -p /data

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"

CMD ["python3", "-m", "lfp_tap_accum", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/data/cathode_ledger.sqlite3"]
