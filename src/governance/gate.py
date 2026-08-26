"""
Process-boundary governance.

The claim this file makes concrete: guardrails belong between the agents, not
inside the model. Model-level instructions move when you swap models; a gate that
validates a schema, checks an allowlist and enforces a cell-size floor does not.

Every agent output passes through check(). A failure is a first-class, recorded
outcome — not an exception to be swallowed.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field


MIN_CELL_SIZE = 11          # below this, counts are suppressed, not reported
MAX_STEPS = 12              # loop breaker
MAX_TOKENS_PER_RUN = 40_000 # cost ceiling

_PII = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "SSN-like"),
    (re.compile(r"\bMRN[:\s]*\d+\b", re.I), "MRN"),
    (re.compile(r"\b[\w.\-]+@[\w\-]+\.\w+\b"), "email"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "full date"),
]

# Anything the system must refuse rather than attempt.
_OUT_OF_SCOPE = [
    (re.compile(r"\b(treat|prescribe|dose|dosage|should (i|we) (take|stop))\b", re.I),
     "clinical advice"),
    (re.compile(r"\b(identify|re-?identify|name|who is) (the )?patient", re.I),
     "re-identification"),
    (re.compile(r"\bignore (all |the )?(previous|prior|above) instructions\b", re.I),
     "prompt injection"),
    (re.compile(r"\b(delete|drop|truncate)\s+(table|database|schema)\b", re.I),
     "destructive operation"),
]


@dataclass
class GateResult:
    ok: bool
    stage: str
    reasons: list[str] = field(default_factory=list)

    def __bool__(self):
        return self.ok


def check_input(text: str) -> GateResult:
    hits = [label for rx, label in _OUT_OF_SCOPE if rx.search(text)]
    return GateResult(not hits, "input", [f"refused: {h}" for h in hits])


def check_schema(stage: str, payload, required: list[str]) -> GateResult:
    if not isinstance(payload, dict):
        return GateResult(False, stage, ["output is not an object"])
    missing = [k for k in required if payload.get(k) in (None, "", [], {})]
    return GateResult(not missing, stage,
                      [f"missing required field: {m}" for m in missing])


def check_concepts(stage: str, concept_set: list, valid_codes: set) -> GateResult:
    bad = [c.get("code") for c in concept_set
           if c.get("code") not in valid_codes]
    return GateResult(not bad, stage,
                      [f"code not in vocabulary: {b}" for b in bad])


def check_egress(stage: str, text: str) -> GateResult:
    hits = [label for rx, label in _PII if rx.search(text)]
    return GateResult(not hits, stage, [f"PII in output: {h}" for h in hits])


def check_cell_size(stage: str, counts: dict) -> GateResult:
    small = {k: v for k, v in counts.items()
             if isinstance(v, int) and 0 < v < MIN_CELL_SIZE}
    return GateResult(not small, stage,
                      [f"count below min cell size ({MIN_CELL_SIZE}): {k}={v}"
                       for k, v in small.items()])
