.PHONY: up down logs index search ask test eval install dev

# --- Docker (one command to run everything) -------------------------------
up:            ## start db + api, build index, serve on :8000
	docker compose up --build

down:
	docker compose down -v

logs:
	docker compose logs -f api

# --- Local (no Docker) ----------------------------------------------------
install:
	pip install -r requirements.txt

index:
	python -m app.cli index

search:       ## make search Q="your question"
	python -m app.cli search "$(Q)"

ask:          ## make ask Q="your question"
	python -m app.cli ask "$(Q)"

test:
	pytest -q

eval:
	python -m eval.eval

dev:          ## hot-reload API server
	uvicorn app.api:app --reload --port 8000
