#!/bin/bash
# Creates n8n's own user and database. Runs automatically only on an empty data folder.
set -e
psql -v ON_ERROR_STOP=1 -v pw="$N8N_DB_PASSWORD" --username "$POSTGRES_USER" --dbname postgres <<'EOSQL'
CREATE USER n8n WITH PASSWORD :'pw';
CREATE DATABASE n8n OWNER n8n;
EOSQL