![Tool-Calling Agent](banner.png)

# tool-calling-agent

**A LangGraph agent whose tools have strict schemas, validated arguments, and retries — the discipline that separates a demo agent from a production one.**

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Framework](https://img.shields.io/badge/Framework-LangGraph-orange.svg)

Letting a model call tools is easy. Letting it call them *safely* is the
work: arguments must validate against a schema before anything runs,
transient failures must retry instead of killing the turn, and validation
errors must go back to the model so it can correct itself. This project
builds that loop on LangGraph with three small tools (calculator, unit
converter, UTC clock) and runs fully offline — a rule-based stand-in model
emits real tool calls so the graph, validation and retry paths are
exercised exactly as they are with a live model.

## What it does

- LangGraph state graph: `model → tools → model`, with a recursion limit as the runaway guard
- Every tool's arguments are a **pydantic schema**; invalid calls return an error to the model, never raise
- Tool execution is wrapped in **retry with backoff**, and the attempt count is reported
- The calculator accepts arithmetic characters only — the schema layer is also a security layer

## Demo

```console
$ python main.py "What is 12 * (3 + 4)?"
The answer is 84.

$ python main.py "Convert 10 km to mi"
The answer is 6.214 mi.
```

## Architecture

```mermaid
flowchart LR
    A[Question] --> B[Model node]
    B -->|tool call| C{Schema valid?}
    C -->|no| B
    C -->|yes| D[Tools node<br/>retry + backoff]
    D --> B
    B -->|no tool call| E[Final answer]
```

## Quick start

```bash
git clone https://github.com/Butterfly-ai-studios/tool-calling-agent.git
cd tool-calling-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py "What is 12 * (3 + 4)?"
python -m unittest discover -s tests
```

Offline by default. Set `LLM_API_KEY` (see `.env.example`) and the same
graph drives a real OpenAI-compatible model with the same tool specs.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | *(empty = offline model)* | Enables a real chat model |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint |
| `CHAT_MODEL` | `gpt-4o-mini` | Chat model |

## How this maps to a production system

The tools in my production work book appointments, update CRMs and send
messages — places where a malformed call has a real cost. The patterns
here are the ones that carry over:

- **Schemas as contracts** — generated from the same pydantic models that validate at runtime, so the spec the model sees can never drift from the check that runs
- **Errors as feedback** — a failed validation is a tool result, not a crash; the model gets one chance to fix its own call
- **Idempotency next** — in production each tool also takes an idempotency key, so a retry can never book twice

## Project structure

```
agent/
  tools.py   pydantic schemas, tool implementations, retry wrapper
  model.py   OpenAI-compatible adapter + rule-based offline model
  graph.py   LangGraph state graph (model/tools nodes, routing)
main.py      CLI
tests/       schema, security, retry and end-to-end tests
```

## License

MIT — see [LICENSE](LICENSE).

---
Built by [Masud Hossen](https://github.com/Butterfly-ai-studios) — AI product builder (VOOQIO, Foundqio). Part of a 10-project AI engineering portfolio.
