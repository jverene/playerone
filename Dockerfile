# BladeMatch backend image (PRD §11).
# Local venv on macOS is the primary dev path; this image is for reproducible
# deployment. Python 3.11 per PRD §11.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY backend ./backend
COPY fixtures ./fixtures

RUN pip install --no-cache-dir -e ".[dev]"

ENV PYTHONPATH=/app/backend
ENV BLADEMATCH_DATA_DIR=/app/data
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
