# Orbit backend

FastAPI backend for Orbit's AI chat, independent Bots, MCP connectors, workspace tools, memory, and automations.

## Architecture

- **Agent runtime:** a Python ReAct loop in `agent.py`, using LangChain Core message/tool abstractions and OpenAI-compatible model clients.
- **MCP:** `langchain-mcp-adapters` and the MCP client provide remote tool discovery and execution. LangGraph is not part of the runtime.
- **API:** FastAPI and Uvicorn in `server.py`.
- **Persistence:** Neon-compatible PostgreSQL with versioned SQL migrations.
- **Memory:** PostgreSQL-backed memory with optional Neon pgvector semantic retrieval and optional Upstash Redis caching.
- **Background execution:** Python task and proactive engines; optional QStash delivery for durable scheduled dispatch.
- **Files:** local temporary workspace cache plus optional S3-compatible object storage for durable uploads and workspaces.
- **Security:** user-scoped sessions, encrypted integration credentials, approval gates, and audit records.

## Requirements

- Python 3.11
- PostgreSQL 14+ (Neon is supported)
- At least one OpenAI-compatible model provider
- Optional services: S3-compatible object storage, local FastEmbed embeddings for Neon pgvector, Upstash Redis, Upstash QStash, Tavily, and provider OAuth applications

## Local development

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   # Windows: .venv\\Scripts\\activate
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and configure at minimum:
   - `DATABASE_URL`
   - `API_KEY1`
   - `MODEL1`
   - `BASE_URL1` when not using the default OpenAI-compatible endpoint

3. Start the API:

   ```bash
   uvicorn server:app --host 0.0.0.0 --port 8000 --reload
   ```

4. Open `http://localhost:8000/docs` for the interactive API schema. The Vite frontend proxies API requests to `http://127.0.0.1:8000`.

The server applies SQL migrations at startup. Use a disposable local/test database for development and tests; never point destructive tests at production data.

## Important production configuration

- Keep `DATABASE_URL` stable and use a managed PostgreSQL database with backups.
- Set `INTEGRATION_ENCRYPTION_KEY` before enabling OAuth/MCP connections or encrypted approval checkpoints. Store a backup securely and preserve previous keys during rotations.
- Configure S3-compatible storage for durable workspace files and attachments. Without it, the local workspace is temporary and may be lost on service restart or redeploy.
- Configure `ORBIT_PUBLIC_URL` and a finite `ORBIT_PROVIDER_WEBHOOK_MAX_BYTES` before enabling provider event webhooks.
- Configure Redis and QStash only when those services are provisioned. Their absence disables the corresponding distributed cache/durable dispatch capabilities; it should not be mistaken for a configured queue.
- Set `COOKIE_SECURE=true` and an appropriate `COOKIE_SAMESITE` value when serving over HTTPS.
- Keep all API keys, OAuth client secrets, webhook signing secrets, and database credentials in the deployment provider's secret environment-variable store. Never commit them.
- The credential vault accepts only the current `enc:v2` format. Retired plaintext/legacy credential records are not migrated; reconnect affected provider accounts and recreate webhook or connector credentials before upgrading.
- New accounts do not inherit unowned conversations, global settings, or system-installed skills. Export any data you need before moving to this account-scoped model.

### Provider event setup

- **GitHub:** set `GITHUB_OAUTH_CLIENT_ID` and `GITHUB_OAUTH_CLIENT_SECRET`; configure the callback URL shown by the OAuth flow. Repository event routines require the requested repository and webhook permissions.
- **Gmail:** set the Google OAuth client credentials, create a Pub/Sub topic, grant Gmail permission to publish, and configure an authenticated push subscription for `/api/integrations/gmail/events`. The audience and service-account email must match the configured push subscription.
- **Slack:** configure the Slack OAuth app, signing secret, Event Subscriptions URL `/api/integrations/slack/events`, requested event subscriptions and scopes; set `SLACK_EVENTS_READY=true` only after Slack verifies the request URL.

Provider credentials are optional until the associated integration is enabled. See `.env.example` for the full variable list.

## Tests and CI

Run the complete application test suite against a dedicated PostgreSQL test database:

```bash
python -m pip install -r requirements.txt pytest pytest-asyncio
TEST_DATABASE_URL=postgresql://orbit:orbit_test_password@localhost:5432/orbit_test python -m pytest -q -rs test_*.py tests
```

The GitHub Actions backend workflow provisions PostgreSQL, checks Python compilation, verifies that the MCP adapter is present and LangGraph is absent, then runs the application test suite. The workflow intentionally excludes bundled agent skill examples under `.agents/`.

Before release, also perform authenticated smoke tests against the deployed service and provider sandboxes. Automated tests with mocked provider responses do not prove that production OAuth apps, webhooks, Pub/Sub subscriptions, billing, or external credentials are configured correctly.

## Deployment

The repository includes a Dockerfile that starts `uvicorn server:app`. Render currently deploys the `main` branch using that Dockerfile. Set the production variables in the Render service Environment page, then confirm the deployment, `/health` endpoint, database migration logs, and integration callbacks after a release.

## Useful endpoints

- `/health` — service health
- `/docs` — OpenAPI UI
- `/api/bots` — named Bot profiles
- `/api/marketplace` — skills and connectors
- `/api/routines` — scheduled and event-triggered routines
- `/api/approvals` — pending and historical approvals
- `/threads/{thread_id}/workspace/files` — thread workspace files
