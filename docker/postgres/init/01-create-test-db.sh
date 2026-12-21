#!/bin/bash
# Runs once, on the first start of an empty data volume.
# Creates a separate database for pytest so tests never modify development data.
set -euo pipefail

if [ -n "${POSTGRES_TEST_DB:-}" ]; then
  psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
    -c "CREATE DATABASE \"${POSTGRES_TEST_DB}\" OWNER \"${POSTGRES_USER}\";"
fi
