# syntax=docker/dockerfile:1
FROM python:3.11-slim

# Avoid Python writing .pyc files and force stdout to flush
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install deps first so the layer is cached
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then the source
COPY src/ ./src/

# The container is responsible for downloading the dataset on first run.
# (data/raw/ is gitignored, so we don't COPY it in.)
RUN mkdir -p data/raw results

CMD ["python", "-m", "src.main"]
