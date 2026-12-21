#!/bin/sh
# Bring the database schema up to date, then start the API.
set -e

alembic upgrade head

# One worker process on purpose: experiment runs execute in a background thread inside the
# API process, and run recovery at startup assumes a single process owns the run queue.
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 \
    --proxy-headers --forwarded-allow-ips="*"
