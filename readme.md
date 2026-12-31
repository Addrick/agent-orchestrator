# agent-orchestrator

An asynchronous Python platform used internally to run LLM agents across Discord, a web portal and a Zammad help desk. Agents triage tickets, route notifications and run code in isolated sandboxes. By default, a human approves each write before it runs.

> **Status:** in active development and used internally. There is no public release, and configuration and module layout change often.

## What it does

- **Models.** Stream responses and tool calls through one interface across seven cloud, local and CLI providers.
- **Personas.** Configure each agent’s model, conversation scope, tool permissions and execution budget.
- **Tool approval.** Disable a tool, let it run, or ask a human. A pending decision survives a restart.
- **Background work.** Schedule reminders, triage incoming email through Zammad and run coding tasks against acceptance checks.
- **Memory.** Keep transcripts in SQLite and retrieve relevant past conversations with sqlite-vec or Hindsight.

The separate Gmail connector is an unused proof of concept.

## Architecture

```mermaid
flowchart TB
    clients["Discord · Web portal · Zammad agents"] --> chat["ChatSystem"]
    chat --> request["RequestBuilder"]
    request --> recall["SQLite or Hindsight recall"]
    chat --> loop["ToolLoop"]
    loop --> models["TextEngine · model providers"]
    loop --> tools["ToolManager"]
    chat --> persistence["TurnPersistence"]
    persistence --> transcripts["SQLite transcripts"]
```

Component diagram → [`docs/architecture.mmd`](docs/architecture.mmd) · component reference → [`docs/architecture/architecture.md`](docs/architecture/architecture.md).

## Tech stack

| Category   | Used                                                                                  |
|------------|---------------------------------------------------------------------------------------|
| Runtime    | Python 3.14, `asyncio` throughout                                                     |
| Storage    | SQLite (`sqlite-vec` for KNN); optional Postgres + pgvector via Hindsight container   |
| LLM APIs   | OpenAI, Anthropic, Google Gemini/Gemma, local KoboldCPP / Strata (chat-completions), `agy` CLI, Claude Code CLI, opencode |
| Embeddings | `gemini-embedding-001` (3072-d, L2-normalised)                                        |
| Web        | FastAPI + uvicorn (portal/adapter), discord.py, google-api-python-client              |
| Packaging  | Docker + Docker Compose; `uv pip compile` (requirements.in → requirements.txt)           |
| Testing    | pytest, pytest-asyncio, `unittest.mock`; tiered markers — see `docs/testing.md` |

## Repository layout

```
src/
  chat_system.py         DI hub + orchestration kernel
  engine/                Provider-agnostic TextEngine (driver.py), ProviderRegistry,
                         and one streaming driver per provider in providers/
  llm_errors.py          LLMCommunicationError leaf
  message_handler.py     BotLogic — dev commands (set/what/dump_*/help/…)
  request_builder.py     History, memory recall and tool selection
  turn_persistence.py    Turn logging and memory retention
  persona.py             Persona dataclass + modes
  generation_events.py   Streaming event surface (TokenEvent, DoneEvent, …)
  tools/                 Tool definitions, ToolManager, ToolLoop, turn_context
  memory/                MemoryManager, backend ABC, SQLite + Hindsight impls,
                         consolidation, context budget, router
  agents/                Agent ABC, AgentManager, ZammadBot, DispatchAgent,
                         ReminderAgent, ManagrAgent, CodrAgent, ContentClassifier,
                         DateTagger, SqliteConsolidator, AgentServiceIntegration
  interfaces/            discord_bot, gmail_bot, kobold_engine_adapter (FastAPI
                         portal), transcript, turn_runs, memory_rebuild,
                         http_protocol, infra_panel, skills_panel
  clients/               ZammadClient + ZammadIntegration, NotificationRouter,
                         Notifier impls, ServiceIntegration ABC
  personas/              store.py — persona/model file persistence
  utils/                 timeutil, atomic_json, git_support, cc_sandbox,
                         claude_cli_env, notes_workspace, history_shape,
                         google_utils, message_utils, model_utils
  bootstrap/  database/  proposals/  security/  self_edit/  voice/
  proxmox/  huggingface/  stagr/  skills/  — subsystems; see docs/architecture/architecture.md
  app_manager.py         Top-level lifecycle
  main.py                Startup wiring
config/                  global_config.py, default_personas.json,
                         system_personas.json, agents.json, model_benchmarks.json, optional_personas/
                         (codr, hypr, stagr), codr_tasks/, codr_workspace/
docs/                    user_guide.md (user-facing spec), architecture/
memory/                  (gitignored) private notes repo, absent from a public clone
tests/                   tiered pytest suite (docs/testing.md)
```

## Quickstart

### Prerequisites

- Python 3.14 (matches the Docker base image; 3.10+ may work but is unverified)
- API keys for whichever providers you want enabled (see [Environment](#environment))
- Optional: a Zammad instance for ticketing flows; Docker + a local kobold.cpp for the Hindsight backend / portal

### Local install

```bash
git clone <repo-url> agent-orchestrator
cd agent-orchestrator
python -m venv .venv
.\.venv\Scripts\Activate.ps1     # PowerShell — bash: source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime + test/lint tools (requirements.txt is runtime only)
```

Create a `.env` in the repo root (no `.env.example` is checked in yet) and fill in only the keys you need — every provider key is optional; missing services are skipped at startup.

### Run

```bash
python -m src.main
```

Once the bot is online, message a persona on Discord (e.g. `gemini hello`) or open the portal at `http://localhost:<adapter-port>/derpr/`. Use `help` in any channel to list commands; the full command surface is documented in [`docs/user_guide.md`](docs/user_guide.md).

### Docker

```bash
docker compose up -d --build      # main app
```

The optional Hindsight semantic-memory stack is **deployed out-of-repo** — this repo no longer ships a Hindsight compose template. It runs the API server with no internet egress; an nginx LB sidecar (`kobold-lb.conf`) routes LLM traffic to LAN kobold.cpp instances. See `docs/user_guide.md` (Hindsight section) for deployment, bank bootstrap, backup/restore, and failure modes.

## Environment

All variables are read directly via `os.environ` — set them in `.env` or your shell. None are required globally; each enables a specific subsystem.

| Variable | Purpose |
|----------|---------|
| `DISCORD_API_KEY` | Enables Discord bot |
| `OPENAI_API_KEY` | OpenAI provider |
| `ANTHROPIC_API_KEY` | Anthropic provider |
| `GOOGLE_GENERATIVEAI_API_KEY` | Gemini/Gemma + embeddings |
| `LOCAL_LLM_URL` | Override for the local KoboldCPP / Strata endpoint (default in `config/global_config.py`); the portal statusline can switch it at runtime |
| `LOCAL_LLM_PRESETS` | JSON list of `{"label", "url", "progress_url"?}` offered as quick picks by that switch (default in `config/global_config.py`) |
| `ZAMMAD_URL`, `ZAMMAD_API_KEY` | Enables ZammadClient + Zammad agents |
| `GMAIL_CREDENTIALS_FILE`, `GMAIL_TOKEN_FILE`, `GMAIL_PROJECT_ID`, `GMAIL_PUBSUB_TOPIC`, `GMAIL_PUBSUB_SUBSCRIPTION_ID` | Gmail connector (unused proof of concept) |
| `LOCAL_BACKEND_FILE` | Where the portal's local-model backend choice is saved (default `<DATA_DIR>/local_backend.json`) |
| `STAGR_SERVER_URL`, `STAGR_SERVER_PASSWORD` | Enables the stagr setup-box tools (VM201's opencode server) |
| `PVE_SSH_BIN` | SSH executable for both node targets (default `ssh`) |
| `PVE_NET_SSH_HOST`, `PVE_NET_SSH_KEY` | Node and key the sandbox LAN/WAN switches use (defaults in `config/global_config.py`) |
| `DATA_DIR` | Where all mutable state lives (default `./data`; the container sets `/data`, outside the app tree) |
| `MEMORY_DATABASE_FILE` | SQLite path (default `<DATA_DIR>/user_memory.db`) |
| `KOBOLD_DEFAULT_PERSONA` | Persona served when the portal opens with no selection |
| `DISCORD_DEBUG_CHANNEL` | Debug channel id, excluded from response handling (unset → agents.json `recipients.debug` is the debug channel and is excluded instead); when set, also overrides agents.json `recipients.debug` as the destination of the node-artifact drift report |
| `SEMANTIC_BACKEND`, `HINDSIGHT_URL` | Switch semantic recall to Hindsight (alpha) |
| `RATE_LIMIT_*` | Per-family RPM/RPD/TPR overrides — see `config/global_config.py` |

## Testing

```bash
pytest                                                                    # everything; live tiers auto-skip without creds
pytest -n auto -m "not integration"                                       # what CI runs
pytest -m "not integration and not zammad_live and not llm_live and not discord_live"  # unit only
pytest -m zammad_live                                                     # against a live Zammad
pytest -m llm_live                                                        # against real LLM APIs
pytest --cov=src
```

Test Zammad credentials live in `.env.test` (gitignored, loaded with `override=True` so production is never hit). Migration tests use the `legacy_mem_manager` fixture pattern — see [`docs/testing.md`](docs/testing.md) for the mandatory-test rules around schema, config, and startup-wiring changes.

Static checks:

```bash
flake8 src/ services/              # advisory: CI gates only the hard-error subset (E9,F63,F7,F82)
mypy src/ services/ --config-file mypy.ini
lint-imports                      # layer contracts (setup.cfg)
python scripts/ci_check.py        # all of CI's gates in one go
```

## Documentation

- [`docs/user_guide.md`](docs/user_guide.md) — user-facing behaviour: interfaces, commands, personas, modes, tools, agents, long-term memory, Hindsight bring-up. Doubles as the spec for new features (write here before implementing).
- [`docs/architecture/`](docs/architecture) — split design notes (overview, architecture, external, research, roadmap). Decision records (ADRs) live in the private notes repo, not here.
- [`docs/architecture/architecture.md`](docs/architecture/architecture.md) — exhaustive component reference: data flow, schemas, tables, indexes, startup sequence.
- [`docs/capability_map.md`](docs/capability_map.md) and [`docs/mechanism_ledger.md`](docs/mechanism_ledger.md) — capability → implementation, and the same question keyed on mechanism. Read before adding anything that "already exists somewhere".
- [`docs/testing.md`](docs/testing.md) — test tiers, markers, mandatory test requirements.
- [`CLAUDE.md`](CLAUDE.md) — repo-specific parameters for coding agents (commands, ticket prefix, docs contract).

## License

See [`LICENSE`](LICENSE).
