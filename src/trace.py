"""
Structured tracing. Non-deterministic systems cannot be debugged without it.

One JSONL line per step: agent, task, latency, tokens, estimated cost, gate
verdict. Written whether the run succeeds or fails — a trace that only exists on
success is useless for the cases you actually need to inspect.
"""
from __future__ import annotations
import json, os, time, uuid
from dataclasses import dataclass, asdict, field

# indicative only; real cost comes from the provider's billing
COST_PER_1K = {"stub": 0.0, "openai": 0.00015, "anthropic": 0.003}


@dataclass
class Step:
    run_id: str
    seq: int
    agent: str
    task: str
    ok: bool
    gate_stage: str = ""
    gate_reasons: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    output_preview: str = ""


class Tracer:
    def __init__(self, path="traces/run.jsonl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.run_id, self.seq, self.steps = path, uuid.uuid4().hex[:12], 0, []

    def record(self, agent, task, ok, resp=None, gate=None, preview="") -> Step:
        self.seq += 1
        pt = getattr(resp, "prompt_tokens", 0)
        ct = getattr(resp, "completion_tokens", 0)
        prov = getattr(resp, "provider", "stub")
        # `is not None`, NOT truthiness: GateResult.__bool__ returns its verdict,
        # so `if gate` is False exactly when the gate FAILED — which silently
        # dropped the failure reasons, the one thing you need when debugging.
        s = Step(self.run_id, self.seq, agent, task, ok,
                 gate.stage if gate is not None else "",
                 list(gate.reasons) if gate is not None else [],
                 pt, ct, getattr(resp, "latency_ms", 0.0),
                 round(getattr(resp, "exact_cost_usd", None)
                       if getattr(resp, "exact_cost_usd", None) is not None
                       else (pt + ct) / 1000 * COST_PER_1K.get(prov, 0.0), 6),
                 preview[:180])
        self.steps.append(s)
        with open(self.path, "a") as f:
            f.write(json.dumps(asdict(s)) + "\n")
        return s

    @property
    def totals(self):
        return {
            "steps": len(self.steps),
            "tokens": sum(s.prompt_tokens + s.completion_tokens for s in self.steps),
            "cost_usd": round(sum(s.cost_usd for s in self.steps), 6),
            "latency_ms": round(sum(s.latency_ms for s in self.steps), 2),
            "gate_failures": sum(1 for s in self.steps if not s.ok),
        }
