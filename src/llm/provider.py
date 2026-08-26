"""
Model-agnostic provider interface.

The point of this file is that no agent imports a vendor SDK. Agents depend on
LLMProvider; the concrete provider is chosen at the edge. That is what makes the
system model-agnostic in the sense that matters operationally: you can swap the
model without touching agent logic, and you can run the whole suite in CI with no
API key and no network.

StubProvider is deterministic. It is NOT a language model. It exists so the
pipeline, the governance layer and the eval harness are exercisable offline. Any
accuracy number produced with StubProvider measures the harness, not a model.
"""
from __future__ import annotations
import hashlib, json, re, time
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    provider: str
    model: str

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMProvider:
    name = "base"
    model = "none"

    def complete(self, system: str, user: str, **kw) -> LLMResponse:
        raise NotImplementedError

    # crude but consistent across providers; real adapters override
    @staticmethod
    def _count(s: str) -> int:
        return max(1, len(s) // 4)


class StubProvider(LLMProvider):
    """
    Deterministic, offline. Derives structured output from the input by rule.

    Deliberately imperfect: `failure_rate` makes it produce a malformed or
    incomplete answer on a fixed, seeded subset of inputs. Without that, the
    governance layer and eval harness would never be seen to catch anything,
    and a test suite that cannot fail proves nothing.
    """
    name = "stub"
    model = "deterministic-v1"

    def __init__(self, failure_rate: float = 0.15):
        self.failure_rate = failure_rate

    def _should_fail(self, key: str) -> bool:
        h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        return (h % 100) < int(self.failure_rate * 100)

    def complete(self, system: str, user: str, **kw) -> LLMResponse:
        t0 = time.perf_counter()
        task = kw.get("task", "")
        # A repair attempt carries the gate's reason. A model that is told exactly
        # what was wrong should not repeat the error; the stub models that.
        repair = kw.get("repair", False)
        fail = False if repair else self._should_fail(task + user)
        payload = _stub_dispatch(task, user, fail)
        text = json.dumps(payload)
        return LLMResponse(
            text=text,
            prompt_tokens=self._count(system + user),
            completion_tokens=self._count(text),
            latency_ms=(time.perf_counter() - t0) * 1000,
            provider=self.name,
            model=self.model,
        )


# --------------------------------------------------------------------------
# Rule-based stand-ins for what a model would produce. Kept in one place so the
# agents contain no stub-specific logic.
# --------------------------------------------------------------------------
_COND = {
    "diabetes": ("E11.9", "Type 2 diabetes mellitus without complications"),
    "hypertension": ("I10", "Essential (primary) hypertension"),
    "asthma": ("J45.909", "Unspecified asthma, uncomplicated"),
    "kidney": ("N18.3", "Chronic kidney disease, stage 3"),
    "coronary": ("I25.10", "Atherosclerotic heart disease"),
    "depression": ("F32.9", "Major depressive disorder"),
}
_DRUG = {
    "metformin": ("860975", "Metformin hydrochloride 500 MG oral tablet"),
    "lisinopril": ("197361", "Lisinopril 10 MG oral tablet"),
    "atorvastatin": ("311036", "Atorvastatin 20 MG oral tablet"),
    "insulin": ("310798", "Insulin glargine 100 UNT/ML injection"),
    "sertraline": ("312961", "Sertraline 50 MG oral tablet"),
    "albuterol": ("745679", "Albuterol 0.09 MG/ACTUAT inhalant"),
}
_MEAS = {
    "a1c": ("4548-4", "Hemoglobin A1c"),
    "hba1c": ("4548-4", "Hemoglobin A1c"),
    "creatinine": ("2160-0", "Creatinine"),
    "cholesterol": ("2093-3", "Cholesterol"),
    "blood pressure": ("8480-6", "Systolic blood pressure"),
}


def _find(text: str, table: dict):
    t = text.lower()
    return [v for k, v in table.items() if k in t]


def _stub_dispatch(task: str, user: str, fail: bool) -> Any:
    if task == "interpret":
        conds = _find(user, _COND)
        drugs = _find(user, _DRUG)
        if fail:
            return {"population": conds[0][1] if conds else None}   # missing fields
        m = re.search(r"(?:over|older than|aged over)\s+(\d{1,3})", user.lower())
        return {
            "population": conds[0][1] if conds else "all persons",
            "exposure": drugs[0][1] if drugs else None,
            "comparator": drugs[1][1] if len(drugs) > 1 else None,
            "outcome": conds[1][1] if len(conds) > 1 else None,
            "time_at_risk_days": 365,
            "min_age": int(m.group(1)) if m else None,
        }
    if task == "phenotype":
        # Only the question drives extraction. The retrieved vocabulary block is
        # grounding context, not a menu — reading codes out of it is the context
        # bleed failure that makes naive RAG pipelines over-select.
        question = user.split("VOCABULARY:")[0]
        out = []
        for code, name in _find(question, _COND):
            out.append({"domain": "Condition", "code": code, "name": name, "include_descendants": True})
        for code, name in _find(question, _DRUG):
            out.append({"domain": "Drug", "code": code, "name": name, "include_descendants": False})
        for code, name in _find(question, _MEAS):
            out.append({"domain": "Measurement", "code": code, "name": name, "include_descendants": False})
        if fail and out:
            out[0] = {**out[0], "code": "NOT-A-CODE"}      # unresolvable code
        return {"concept_set": out}
    if task == "critique":
        return {"limitations": [
            "Confounding by indication is not addressed by a single-arm cohort.",
            "No washout period specified; prevalent and incident users are mixed.",
            "Synthetic data — no external validity.",
        ]}
    return {}
