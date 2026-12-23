# One image for every Python process: the API, the Celery worker and beat, the broker, and the
# migrations. Compose gives each its own command.
FROM python:slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY migrations ./migrations
COPY src ./src
RUN pip install --no-cache-dir .
