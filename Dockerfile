# Crypto Economics & Trading Research Platform
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for numerical computing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files first for better layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .

# Create directories for outputs
RUN mkdir -p /app/outputs /app/data /app/logs

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Default command - run the main CLI
CMD ["python", "main.py", "--help"]
