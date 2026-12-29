# ai_agent

A multi-agent system: controller -> supervisor -> subagents, each subagent running a ReAct loop.
It uses the OpenAI API. Tests run offline and need no API key.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp -n .env.example .env   # then fill in OPENAI_API_KEY
```

## Run and test

```bash
docker compose up -d --wait    # Redis (needs Docker)
python -m ai_agent.rag         # index docs/, again after every change to it
python -m ai_agent "Where is order A42?"
pytest
```

The files in `docs/` are dummy data for now. Replace them with real Markdown documents.

To remember a conversation, name a session:

```bash
python -m ai_agent --session demo "Where is order A42?"
python -m ai_agent --session demo "Can I get a refund for it?"
```

To also recall similar requests from a user's earlier conversations, add `--user`:

```bash
python -m ai_agent --user alice "Why was my order blocked last time?"
```

## Layout

| Folder | Role |
|---|---|
| `controller/` | entry point for a request |
| `supervisors/` | delegates to subagents |
| `subagents/` | one focused task each |
| `harness/` | ReAct loop, LLM interface and OpenAI client, step limit and request budget |
| `memory/` | session memory and episodic memory in Redis |
| `rag/` | splits, indexes and searches the documents in `docs/` |
| `tools/` | functions the agent can call |
