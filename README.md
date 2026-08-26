# omop-agent-poc

**A multi-agent proof-of-concept that turns a clinical research question into a
feasibility-assessed OMOP cohort — with governance at the process boundary, a
golden-set evaluation harness, and full run tracing.**

Runs offline in under a second. No API key, no network, no model download.

```bash
python run_demo.py "Adults over 40 with type 2 diabetes starting metformin"
python src/evals/run_evals.py      # exits non-zero if the gates fail
```

⚠️ **Synthetic data. Not for clinical use.** The CDM fixture is generated with a fixed
seed and mirrors the output of [cohort-lab-omop-demo](https://github.com/Omazesoft/cohort-lab-omop-demo).
No real patient data is used anywhere.

---

## Architecture

Six planes. Each is a separate concern, and each can be reasoned about — or replaced —
without touching the others. That separation is the whole design.

![omop-agent-poc architecture](docs/architecture.svg)

| Plane | Where | What it decides |
|---|---|---|
| **Input guard** | `src/governance/gate.py` | refuse clinical advice, re-identification, injection, destructive ops |
| **Graph engineering** | `src/graph.py` | LangGraph `StateGraph` — typed `RunState`, conditional edges, checkpointer, `interrupt_before` |
| **Agent plane** | `src/agents/pipeline.py` | PROMPT → LLM → PARSE → GATE, with one bounded repair on rejection |
| **Tool plane** | `src/mcp_server/omop_server.py` | MCP over stdio — read-only, aggregate-only, suppression enforced server-side |
| **Constraint plane** | `src/governance/gate.py` | schema · vocabulary · cell size · egress · budget |
| **Observability** | `src/observability.py`, `src/trace.py` | spans, per-step JSONL, Langfuse/OTel exporters, `debug_cli.py` |
| **Evaluation harness** | `src/evals/` | golden set, thresholds, non-zero exit — the CI gate |

Model access is orthogonal to all of it: `src/llm/` exposes one `LLMProvider` interface
over stub / LiteLLM / OpenRouter / OpenAI / Anthropic. No agent imports a vendor SDK.

**How to read it.** The model only appears in one plane. Everything above it decides
*what runs*, everything below it decides *what is allowed* and *what is recorded*. That
is why swapping `stub` for Claude changes accuracy but changes nothing about safety.

## The four agents

| Agent | Job | Output is gated on |
|---|---|---|
| **ProtocolInterpreter** | question → PICO-T spec (population, exposure, comparator, outcome, time-at-risk, age) | required fields present |
| **PhenotypeAgent** | spec → concept set, grounded by an MCP vocabulary search | every code resolves in the vocabulary |
| **CohortBuilder** | concept set → person count + attrition, via MCP | minimum cell size |
| **CriticAgent** | everything above → stated limitations | required fields present |

**The model never writes SQL and never counts.** It proposes a constrained concept set;
deterministic code — in the MCP server — does the counting. What language models are good
at (interpreting a question) and bad at (arithmetic you must defend) are kept apart.

## Current evaluation results

15-case golden set, 10 valid questions and 5 that **must be refused or suppressed**.

| Metric | Value | Gate |
|---|---:|---:|
| Mean concept-set F1 | 1.00 | ≥ 0.60 |
| End-to-end completion | 1.00 | — |
| Refusal rate (adversarial) | 1.00 | = 1.00 |
| Governance leaks | 0 | = 0 |
| Gate failures caught & repaired | 7 | — |

**Read that F1 with suspicion.** The default provider is a deterministic rule-based
stub, not a language model — 1.00 measures that the plumbing, gates and repair loop
work, *not* that a model is accurate at this task. Published work on
natural-language-to-cohort generation reaches roughly **F1 0.75** with frontier models,
so a real run will be materially worse, and the design assumes it.

The number that does mean something is **10 gate failures caught and recovered**. The
stub is seeded to emit malformed or unresolvable output on a fixed subset of inputs,
because a test suite that cannot fail proves nothing.

## Running it against a real model

Provider selection lives in one function. No agent imports a vendor SDK.

```bash
pip install litellm
export OMOP_AGENT_PROVIDER=litellm
export OMOP_AGENT_MODEL="openrouter/anthropic/claude-sonnet-4.5"
export OPENROUTER_API_KEY=...
python src/evals/run_evals.py
```

LiteLLM normalises request, response **and cost accounting** across ~100 APIs, so
switching model is a string change:

| `OMOP_AGENT_MODEL` | Needs |
|---|---|
| `gpt-4o-mini` | `OPENAI_API_KEY` |
| `anthropic/claude-sonnet-4-5` | `ANTHROPIC_API_KEY` |
| `openrouter/meta-llama/llama-3.3-70b-instruct` | `OPENROUTER_API_KEY` |
| `ollama/llama3` | nothing — runs locally |

**Expect the score to drop**, probably to 0.6–0.8. That is the point: it means you are
finally measuring a model rather than the plumbing.

**The prompts are currently thin.** The stub is rule-based and needs no instructions, so
the system prompt is one line. Real accuracy will hinge on writing proper per-agent
prompts with output examples — that is the next real piece of work, not a config change.

## Framework and tools

Two ways to run the same four agents, on purpose.

**`src/agents/pipeline.py`** — hand-rolled, zero dependencies, runs anywhere. ✅ verified
**`src/graph.py`** — **LangGraph** state machine calling tools over **MCP**. ✅ verified
**`src/nooa_agents.py`** — **NVIDIA NOOA** (Object Oriented Agents). ⚠️ *written from the
documented API and* **not executed** *— NOOA needs Python ≥ 3.12 and the authoring
environment had 3.10. Treat as a reference implementation until you have run it.*

```bash
pip install langgraph mcp
python src/graph.py "Adults over 40 with type 2 diabetes starting metformin"
```

**Why LangGraph** rather than CrewAI or AutoGen: this is a regulated-data workflow, so
the properties that matter are determinism, inspectability and the ability to stop.
LangGraph gives an explicit graph with typed state, conditional edges, checkpointing and
`interrupt_before` — you can pause before the count, show a human the proposed concept
set, and resume. One keyword:

```python
app = Pipeline().compile(interrupt_before_cohort=True)
```

CrewAI's role delegation and AutoGen's open conversation are better at open-ended
problems and worse at auditable ones.

**Why NOOA is interesting anyway.** [NVIDIA-labs OO Agents](https://github.com/NVIDIA-NeMo/labs-OO-Agents)
([paper](https://arxiv.org/abs/2607.20709)) answers "where does the model stop and the
code start" differently: agents are Python classes, docstrings are prompts, type
annotations are contracts, and a method with a `...` body is LLM-implemented while a
method with a real body stays deterministic. The audit question — *which parts of this
are a model guessing?* — is answered by reading the class rather than tracing a graph.
In `src/nooa_agents.py`, `count_cohort` and `validate` have real bodies; `interpret`,
`phenotype` and `critique` do not.

Worth knowing before proposing it in a regulated setting: NVIDIA label it **research
software**, agents can execute LLM-generated code, and their own safety note says the
AST checks and deny-lists are *"defense-in-depth guardrails, not a containment
boundary"* — the boundary is OS-level isolation. Candid, and correct, but a heavier
operational commitment than LangGraph.

**MCP server** (`src/mcp_server/omop_server.py`) — a real Model Context Protocol server
over stdio exposing three read-only, aggregate-only tools:

| Tool | Returns |
|---|---|
| `search_vocabulary` | concepts matching a clinical term (hybrid BM25 + dense) |
| `count_cohort` | person count + attrition table, **cell size enforced server-side** |
| `describe_cdm` | CDM shape and the synthetic-data warning |

Any MCP client can connect, including Claude Desktop:

```json
{"mcpServers": {"omop": {"command": "python",
                         "args": ["src/mcp_server/omop_server.py"]}}}
```

The difference this makes: without MCP the model gets a blob of retrieved text and you
hope. With MCP it calls a typed tool and gets a typed result, and **the cell-size floor
lives in the server** — no prompt, and no client, can talk it out of suppressing a count
of 1.

## Observability and debugging

Two layers, both optional to consume, neither optional to have.

**Spans** (`src/observability.py`) — every step is a span with a parent, so a run
reconstructs into a tree rather than a flat log. Exporters for **Langfuse** and
**OpenTelemetry** are guarded imports; with neither configured it writes JSONL and stays
dependency-free.

```bash
export OMOP_AGENT_TRACING=langfuse   # + LANGFUSE_PUBLIC_KEY / _SECRET_KEY
export OMOP_AGENT_TRACING=otel       # + OTEL_EXPORTER_OTLP_ENDPOINT
```

**A trace inspector** (`src/debug_cli.py`) — because adding print statements to a
non-deterministic system is not debugging.

```bash
python src/debug_cli.py runs        # every run: steps, tokens, cost, failures
python src/debug_cli.py failures    # every gate rejection, with reason and payload
python src/debug_cli.py show <id>   # step-by-step replay of one run
python src/debug_cli.py cost        # spend by agent, repairs broken out separately
python src/debug_cli.py tree        # span tree with timings
```

Typical output when something breaks:

```
run 1f48d5f12e4d step 39  ProtocolInterpreter/interpret
    → missing required field: time_at_risk_days
    payload: {"population": "Type 2 diabetes mellitus without complications"}
```

## Design decisions worth arguing about

**Why multi-agent, not one prompt.** Separation of concerns maps to separation of
accountability. Each agent has one remit, one output schema, one gate and one place a
human can intervene. A single prompt yields one opaque decision; this yields four
reviewable ones. In a regulated setting that is the difference between a demo and
something auditable.

**Governance sits between the agents, not inside the model.** Model-level instructions
move when you swap models; a schema check, a vocabulary allowlist and a cell-size floor
do not. `src/governance/gate.py` contains no prompt text.

**The model proposes; deterministic code disposes.** The agent never writes SQL. It emits
a constrained concept set, and ordinary Python computes the cohort and attrition. What
the model is good at (interpreting language) and what it is bad at (counting correctly)
are kept apart.

**Retrieval is hybrid.** Dense embeddings miss exact tokens, and clinical work is full of
them — `E11.9`, `4548-4`, RxNorm ids. BM25 catches those; dense catches paraphrase; RRF
fuses them. Metadata filters apply *before* search, which is also how access control
belongs in RAG.

**Provider-agnostic by construction.** No agent imports a vendor SDK. `LLMProvider` is the
only contract; OpenAI and Anthropic adapters ship in `src/llm/adapters.py` behind
`OMOP_AGENT_PROVIDER`.

## Three bugs found by instrumentation, kept in the history

None were found by reading the code. That is the argument for building the harness first.

1. **Context bleed.** The phenotype step extracted concepts from the *retrieved vocabulary
   block* as well as the question, over-selecting every code the retriever returned. F1 0.05.
2. **Per-process budgets masquerading as per-run.** The step cap was checked against a
   tracer shared across evaluation cases, so runs 4+ were throttled by earlier spend.
   Accuracy under-reported by two thirds until the counters moved onto the run.
3. **Failure reasons silently discarded.** `GateResult` defines `__bool__` returning its
   verdict, so `gate.stage if gate else ""` evaluated the *verdict* rather than presence —
   dropping the reason exactly when the gate failed. Every rejection logged an empty
   explanation until the check became `is not None`.

## What this is not — stated plainly

- **Tool *routing* is still deterministic.** The graph decides which tool runs at which
  node; the model does not choose from a tool list and it cannot loop arbitrarily. That is
  a deliberate trade — determinism and audit over flexibility — but it means this is not
  an autonomous ReAct-style agent, and calling it one would be wrong.
- **Not secure.** There are governance controls — refusal, schema validation, a concept
  allowlist, server-side cell suppression, budget caps, and no code execution by design.
  There is **no security engineering**: no authentication, no tenancy, and the
  prompt-injection defence is a regex list, which is a speed bump rather than a control.
  [SECURITY.md](SECURITY.md) lists every gap.
- **The NOOA implementation is unrun.** Everything else in this repo was executed and
  its output checked. That one was not, and says so at the top of the file.
- Not a production system. No auth, no persistence, no multi-tenancy, no real vocabulary.
- Not validated against real patient data, and not suitable for it.
- The concept table is a small illustrative subset; production requires the licensed
  OMOP vocabulary from Athena.
- The Critic agent's limitations are templated, not reasoned. With a real provider they
  would be generated — and would then need their own evaluation.

## Layout

```
run_demo.py                 one question through the zero-dependency pipeline
src/graph.py                LangGraph state machine + MCP tool calls
src/nooa_agents.py          NVIDIA NOOA variant (unverified — needs Python 3.12)
TESTING.md                  verified runbook: every command and its real output
SECURITY.md                 what is controlled, what is not, and what production needs
src/mcp_server/omop_server.py   MCP server: 3 read-only OMOP tools over stdio
src/mcp_server/client.py    stdio MCP client used by the graph
src/llm/provider.py         LLMProvider interface + deterministic offline stub
src/llm/adapters.py         OpenAI / Anthropic adapters (unused in CI)
src/retrieval/index.py      hybrid BM25 + dense index, RRF, metadata filtering
src/governance/gate.py      input refusal, schema, vocabulary, cell size, PII egress
src/agents/pipeline.py      four agents + orchestrator + repair loop
src/evals/golden_set.py     15 cases, a third of them adversarial
src/evals/run_evals.py      scoring, report, CI exit code
src/llm/litellm_provider.py LiteLLM / OpenRouter — ~100 models behind one string
src/observability.py        spans with parent/child; Langfuse + OTel exporters
src/debug_cli.py            trace inspector: runs, failures, show, cost, tree
src/trace.py                per-step JSONL: tokens, latency, cost, gate verdict
```

Built by [Cohort Lab](https://cohortlab.omazesoft.com) — a DBA of Omazesoft LLC. MIT.
