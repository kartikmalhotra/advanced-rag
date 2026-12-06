# Advanced RAG · Knowledge Desk

A local-first, end-to-end retrieval augmented generation app. Add documents, ask questions in a chat UI, and inspect the passages behind each answer. It uses an OpenAI-compatible API, so the same app can connect to Ollama, LM Studio, or a hosted provider.

## What is included

- **Ingestion:** PDF, DOCX, TXT, Markdown, HTML, CSV, and JSON parsing; SHA-256 duplicate detection; size limits; paragraph-aware overlapping chunks; page/heading metadata.
- **Indexing:** configurable embedding model; SQLite persistence; FTS5 full-text index alongside stored dense vectors.
- **Retrieval:** semantic cosine search + keyword search combined with reciprocal-rank fusion; configurable candidate pool and result count; optional LLM reranking.
- **Answering:** chat-context query rewriting, source-only answer instructions, token-streamed responses, clickable source citations, abstention guidance, saved chat history.
- **Operations:** REST API, health and index stats, document/chat deletion, feedback capture, retrieval debug endpoint, retrieval evaluation runner, Docker Compose.

## Run locally with Ollama

Install Ollama, then pull one chat model and one embedding model. The embedding model must support the OpenAI-compatible `/v1/embeddings` endpoint.

```sh
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
ollama serve
```

In a second terminal:

```sh
cd advanced-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
cp .env.example .env
uvicorn rag.main:app --reload
```

Open <http://127.0.0.1:8000>. The `.env.example` values target Ollama. To use a hosted OpenAI-compatible provider, set `RAG_BASE_URL`, `RAG_API_KEY`, `RAG_CHAT_MODEL`, and `RAG_EMBED_MODEL` in `.env` before starting the app. Optionally set `RAG_FAST_CHAT_MODEL` to route query rewriting and reranking to a smaller, faster chat model; answers continue to use `RAG_CHAT_MODEL`. If the utility model call fails, the app retries it with the answer model. Keep your API key out of source control.

For a guided interview walkthrough with fictional sample policies and ready-made questions, see [`demo/README.md`](demo/README.md).

## Docker Compose

```sh
cd advanced-rag
docker compose up --build -d
docker compose exec ollama ollama pull qwen2.5:7b
docker compose exec ollama ollama pull nomic-embed-text
```

If you set `RAG_FAST_CHAT_MODEL`, also pull that model into the Ollama service.

The UI is at <http://127.0.0.1:8000>. Data is stored in the `rag-data` volume. Compose binds both services to localhost. For a hosted provider, set `RAG_BASE_URL`, `RAG_API_KEY`, and model names in an untracked `.env` file; Compose passes through `RAG_CHAT_MODEL`, `RAG_FAST_CHAT_MODEL`, and `RAG_EMBED_MODEL`.

## Private production deployment

The included production mode is for one trusted operator behind a trusted HTTPS reverse proxy. It adds HTTP Basic authentication, requires a password of at least 12 characters, disables the interactive API docs, runs the containerized app as an unprivileged user, and provides a database health check. The Compose ports remain bound to localhost so a reverse proxy on the host can reach the app without exposing Ollama or the app port directly.

Set these values in an untracked `.env` file before starting Compose:

```dotenv
RAG_ENV=production
RAG_AUTH_USER=operator
RAG_AUTH_PASSWORD=use-a-long-unique-secret-here
```

Then run `docker compose up --build -d`. For a domain with DNS pointing to this server and inbound ports 80 and 443 open, set `RAG_DOMAIN=rag.example.com` in `.env` and start the optional Caddy HTTPS proxy with `docker compose --profile https up --build -d`. Caddy obtains and renews certificates automatically; the app and Ollama ports remain private, and the proxy forwards requests to the app. For local-only use, leave the HTTPS profile off.

Back up the database with `bash scripts/backup.sh`. The script uses SQLite's online backup API, checks the copy, and saves it under `backups/` with restrictive file permissions. Schedule it daily with the host's scheduler; for cron, create the directory first and use `mkdir -p backups && chmod 700 backups && bash scripts/backup.sh`. Copy encrypted backups to separate storage. Backups contain chats and indexed document text; protect them like the source documents. Restore one with `bash scripts/restore.sh backups/rag-YYYYMMDDTHHMMSSZ.sqlite3`; it checks the database, saves a safety copy of the current database, and asks you to type `RESTORE` before replacing anything.

Requests that use a model are limited to `RAG_MAX_CONCURRENT_MODEL_JOBS` at a time. If the model stays busy beyond `RAG_MODEL_QUEUE_TIMEOUT_SECONDS`, the app returns HTTP 429 so the caller can retry. Request logs include a request ID, route, status, and duration, but not prompts or document text.

Run `bash scripts/check_deploy.sh` before a release. It checks Python and shell syntax, Compose configuration, builds the app image, and validates the Caddy config without starting the services. View runtime logs with `docker compose logs -f rag`.

This is not a multi-user service: all users share one login and one knowledge base. Public or team use needs an identity provider, per-user or per-team authorization, rate limits, monitored backups, and a deployment-specific security review. SQLite and in-process embedding search also limit scale.

## Model routing

The app uses a task-based router. `RAG_CHAT_MODEL` handles final answers. `RAG_FAST_CHAT_MODEL` can point to a smaller chat model for follow-up question rewriting and passage reranking. Leave it empty to use the answer model for every task. If the fast model fails, the app retries that task with the answer model. The embedding model remains separate as `RAG_EMBED_MODEL`.

The chat UI streams final answer tokens from providers that support OpenAI-compatible streaming. Query rewriting and reranking finish before answer tokens begin.

For Ollama, pull the model you choose and use its exact name in `.env`. The router chooses by task; it does not guess question complexity. If you later add LiteLLM or another OpenAI-compatible gateway, set `RAG_BASE_URL` to the gateway and configure these model names as its aliases.

## API map

| Route | Purpose |
| --- | --- |
| `GET /api/health` | App status, configured models, document/chunk counts |
| `GET /api/documents` / `POST /api/documents` | List and ingest files |
| `DELETE /api/documents/{id}` | Remove a document and its search index entries |
| `POST /api/ask` | Grounded answer; accepts `question`, optional `conversation_id`, `top_k`, `rerank` |
| `POST /api/ask/stream` | Same grounded answer flow, streamed as server-sent events |
| `POST /api/retrieve` | Inspect ranked retrieval candidates without generation |
| `GET /api/conversations` and `/api/conversations/{id}` | List and inspect saved chats |
| `DELETE /api/conversations/{id}` | Remove a chat |
| `POST /api/feedback` | Save a thumbs-up/down rating and note |
| `GET /api/settings` | Public retrieval/chunking settings and accepted file types |

Interactive API docs are at <http://127.0.0.1:8000/docs> in development mode. They are disabled in production mode.

## Configuration

See `.env.example`. `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP` are character counts. `RAG_CANDIDATE_K` controls how many results enter fusion/reranking; `RAG_TOP_K` controls final context size. Set `RAG_RERANK=false` to skip reranking. `RAG_FAST_CHAT_MODEL` selects the model for query rewriting and reranking; if empty, those tasks use `RAG_CHAT_MODEL`. Changing the embedding model requires re-ingesting documents because stored vectors come from the old model.

## Retrieval evaluation

Edit `evals/sample.jsonl` into your own labeled JSONL dataset. Each row has a `query` and `relevant_terms`: filename substrings or phrases that should appear in a relevant retrieved passage.

```sh
source .venv/bin/activate
python evals/run_eval.py evals/sample.jsonl --k 5
```

The runner reports hit rate@k and MRR@k and prints retrieved filenames per case. A hit means any `relevant_terms` string matched a retrieved filename or passage. The sample cases are templates and score meaningfully only after you add matching documents and replace the example labels with relevance labels reviewed against your own knowledge base. Track scores across changes; the template is not a quality guarantee.

## Answer and citation evaluation

Create a JSONL dataset with questions and phrases you expect in the answer and/or relevant evidence. For example:

```json
{"question":"What is the refund period?","expected_terms":["30 days"],"relevant_terms":["refund policy","30 days"]}
```

Run it against a development or staging app with the same knowledge base:

```sh
source .venv/bin/activate
python evals/answer_eval.py my-answer-cases.jsonl --url http://127.0.0.1:8000 --top-k 8
```

The report includes expected phrase coverage, whether a relevant passage was returned and cited, and whether each citation label points to a returned source. Phrase matching is case-insensitive but literal, so these are regression signals rather than semantic quality scores. Review answers and passages yourself. The script calls the answer API, uses the configured model, and deletes the temporary conversations it creates; use a development or staging database rather than a shared production workspace.

To measure retrieval API latency under concurrent requests against a running app:

```sh
source .venv/bin/activate
python scripts/benchmark_retrieval.py --requests 100 --concurrency 10
```

The benchmark sends warmup requests, then reports throughput, mean latency, p50/p95/p99 latency, and failures. It calls `/api/retrieve`, so timings include embedding-provider latency as well as search. Increase concurrency gradually; each request uses the configured model provider. For Basic Auth, set `RAG_BENCH_USER` and `RAG_BENCH_PASSWORD`, or pass `--username` and enter the password at the prompt.

## Design notes

SQLite and FTS5 keep the starter deployable without a separate vector database. Dense vectors are stored as JSON and scored in Python, which works well for a small personal knowledge base. For a larger corpus, move vectors to pgvector/Qdrant and add background indexing workers. The production-mode login is shared Basic Auth; it does not provide user isolation. Documents stay in the local SQLite index; source files are not retained after upload processing.
