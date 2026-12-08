FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    bubblewrap \
    curl \
    gcc \
    libpq-dev \
    passwd \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 orbit \
    && useradd --system --uid 10001 --gid orbit --create-home --home-dir /home/orbit --shell /usr/sbin/nologin orbit

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=orbit:orbit . .

RUN chown -R orbit:orbit /app /home/orbit\n\nUSER orbit\n\nEXPOSE 8000

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
