# ai_agent

A customer support agent built from several smaller agents. A supervisor reads the request, asks specialist subagents for help, and combines their answers.

It is written in Python, uses the OpenAI API, and keeps its memory and document index in Redis.

> **Status: in development.** The orders and the policy documents are dummy data. All tests pass, but the agent has not yet been run against the real OpenAI API.

## How it works

```mermaid
flowchart TD
    U[Request] --> C[Controller]
    C <--> M[(Redis: session and episodic memory)]
    C --> S[Supervisor]
    S -->|ask_orders| O[Orders subagent]
    S -->|ask_refunds| R[Refunds subagent]
    O --> G[get_order: dummy orders]
    R --> D[search_docs]
    D --> I[(Redis: document index)]
```

1. The **controller** loads the memory and sets a budget for the request.
2. The **supervisor** decides which subagents to ask. To its LLM, each subagent is just another tool.
3. Each **subagent** has its own instructions and tools. It sees only the task it is given, not the conversation.
4. The supervisor writes the final answer, and the controller saves it to memory.

The supervisor and the subagents all run the same **ReAct loop**: ask the LLM, run the tools it chooses, give it the results, and repeat until it answers.

## Setup

You need Python 3.12 or later, Docker, and an [OpenAI API key](https://platform.openai.com/api-keys) with credit. A ChatGPT subscription does not include API credit.

Run these commands, and all the others below, from the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp -n .env.example .env
```

Then fill in `.env`. Git ignores this file: never commit it.

| Variable | Required | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | yes | Your key, with no space after the `=` |
| `OPENAI_MODEL` | yes | The model every agent uses |
| `REDIS_URL` | no | Defaults to `redis://localhost:6379` |

## Usage

Start Redis and index the documents:

```bash
docker compose up -d --wait
python -m ai_agent.rag
```

Ask something:

```bash
python -m ai_agent "A42 is blocked, can I get a refund?"
```

The answer goes to stdout and the logs go to stderr. Add `2>/dev/null` to see only the answer.

### Memory

Without options, each request starts from zero.

| Option | What it remembers | Kept for |
|---|---|---|
| `--session NAME` | The last 10 questions and answers of this conversation | 24 hours after the last one |
| `--user ID` | The user's 3 most similar past requests, found by meaning | 90 days |

```bash
python -m ai_agent --user alice --session demo "Where is order A42?"
python -m ai_agent --user alice --session demo "Can I get a refund for it?"
```

### Documents

The refunds subagent answers from the Markdown files in `docs/`. They are split by heading, then searched both by meaning and by keywords.

After any change in `docs/`, run `python -m ai_agent.rag` again. It replaces the whole index. Put only policy documents there, because every `.md` file in that folder is indexed.

## Limits

One budget covers the supervisor and all its subagents. When it runs out, the request stops.

| Limit | Value | Defined in |
|---|---|---|
| LLM calls per request | 15 | `harness/budget.py` |
| Tokens per request | 30,000 | `harness/budget.py` |
| Time per request | 60 seconds | `harness/budget.py` |
| Steps per agent | 5 | `harness/loop.py` |

The budget is checked before each LLM call, so the last call can go slightly over. It does not count embedding calls.

## Tests

```bash
pytest
```

The tests use scripted LLM replies, so they need no API key and cost nothing. They check that the code works, not that the LLM makes good choices. The vector search tests need Redis and are skipped if it is not running. They clean up after themselves.

## Code layout

Everything is in `src/ai_agent/`.

| Path | Role |
|---|---|
| `__main__.py` | Command line |
| `config.py` | Reads the environment variables |
| `controller/` | Entry point of a request: memory and budget |
| `supervisors/` | Choose subagents and combine their answers |
| `subagents/` | One specialist each, with its own instructions and tools |
| `tools/` | Functions the LLM can call, with their descriptions |
| `harness/` | ReAct loop, budget, LLM interface and OpenAI client |
| `memory/` | Session memory, episodic memory and embeddings |
| `rag/` | Splits, indexes and searches the documents |
| `redis_util.py` | Shared Redis connection and search helpers |

### Adding a subagent

1. Create its tool in `tools/`. Copy `tools/orders.py`: the description and parameters are what the LLM sees.
2. Create the subagent in `subagents/`, with short instructions and only the tools it needs.
3. Add it to `specialists` in `supervisors/support.py`. Its description tells the supervisor when to use it.
4. Add a test like those in `tests/test_supervisor.py`.

To use another LLM provider, write a class with the same `complete` method as `harness/openai_llm.py`, and use it in `__main__.py`. Embeddings have their own client in `memory/embeddings.py`.

## Before real users

- **No login.** Anyone can pass any `--user`. A real application must take the user from its authentication.
- **Personal data.** Questions and answers are stored unencrypted in Redis. Logs show tool arguments and results. Requests, history and documents are sent to OpenAI.
- **Dummy data.** Replace the files in `docs/` and the orders in `tools/orders.py`.

## Troubleshooting

| Message | Fix |
|---|---|
| `OPENAI_API_KEY is not set` | Fill in `.env` and run from the project folder |
| `401` from OpenAI | The key is wrong or was deleted |
| `429`, no credits remaining | [Add credit](https://platform.openai.com/settings/organization/billing) |
| `Cannot connect to the Docker daemon` | Start Docker Desktop |
| `Redis failed: ... Connection refused` | `docker compose up -d --wait` |
| `No documents indexed` | `python -m ai_agent.rag` |
| `Request stopped: ...` | A limit was reached. The logs show which agent used the steps. |
