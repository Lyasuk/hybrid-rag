#!/bin/bash
# One-off local Postgres setup for testing (the shipped path is docker-compose).
set -e
sudo -u postgres psql -v ON_ERROR_STOP=0 <<'SQL'
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'rag') THEN
    CREATE ROLE rag LOGIN PASSWORD 'rag';
  END IF;
END $$;
SELECT 'role ok';
SQL
sudo -u postgres psql -tc "SELECT 1 FROM pg_database WHERE datname='rag'" | grep -q 1 \
  || sudo -u postgres psql -c "CREATE DATABASE rag OWNER rag;"
sudo -u postgres psql -d rag -c "CREATE EXTENSION IF NOT EXISTS vector;"
echo "=== app-connection test (TCP scram) ==="
PGPASSWORD=rag psql -h localhost -U rag -d rag -c "SELECT extname, extversion FROM pg_extension WHERE extname='vector';"
