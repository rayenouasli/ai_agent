# ai_agent

A multi-agent system: controller -> supervisor -> subagents, each subagent running a ReAct loop.
The LLM is a fake for now, so no API key is needed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run and test

```bash
python -m ai_agent "Where is order A42?"
pytest
```

## Layout

| Folder | Role |
|---|---|
| `controller/` | entry point for a request |
| `supervisors/` | delegates to subagents |
| `subagents/` | one focused task each |
| `harness/` | ReAct loop, LLM interface, step limit |
| `tools/` | functions the agent can call |
