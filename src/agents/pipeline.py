"""
Four bounded agents behind an orchestrator.

Multi-agent here is not for novelty. Each agent has one remit, one output schema,
one gate and one place a human can intervene. A single prompt would give one
opaque decision; this gives four reviewable ones, which is the difference between
a demo and something auditable.

  ProtocolInterpreter  question            -> PICO-T spec
  PhenotypeAgent       spec + retrieval    -> concept set (codes resolved)
  CohortBuilder        spec + concept set  -> cohort definition + counts
  CriticAgent          everything above    -> limitations, stated not implied
"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.adapters import get_provider
from retrieval.index import HybridIndex, Doc
from governance import gate
from trace import Tracer
from observability import Telemetry

SYSTEM = ("You convert clinical research questions into OMOP CDM artefacts. "
          "Respond with JSON only. Never invent concept codes.")


def _json(text):
    try:
        return json.loads(text)
    except Exception:
        return None


class Orchestrator:
    def __init__(self, cdm, vocab_index: HybridIndex, valid_codes: set,
                 provider=None, tracer=None):
        self.cdm, self.index, self.valid = cdm, vocab_index, valid_codes
        self.llm = provider or get_provider()
        self.repairs = 0
        self.steps = 0
        self.tokens = 0
        self.tracer = tracer or Tracer()
        self.telemetry = Telemetry(run_id=self.tracer.run_id)

    def _call(self, agent, task, user, required, extra_check=None):
        # Budgets are per RUN, not per process. Sharing a tracer across runs must
        # not make one run's spend throttle the next — that bug made the eval
        # harness under-report accuracy by two thirds before it was caught.
        if self.steps >= gate.MAX_STEPS:
            raise RuntimeError("step limit exceeded")
        if self.tokens > gate.MAX_TOKENS_PER_RUN:
            raise RuntimeError("token budget exceeded")

        def attempt(text, repair=False):
            with self.telemetry.span(f"{agent}{'/repair' if repair else ''}",
                                     kind="llm", task=task) as sp:
                resp = self.llm.complete(SYSTEM, text, task=task, repair=repair)
                payload = _json(resp.text)
                g = gate.check_schema(task, payload, required) if payload is not None \
                    else gate.GateResult(False, task, ["output was not valid JSON"])
                if g.ok and extra_check:
                    g = extra_check(payload)
                self.steps += 1
                self.tokens += resp.total_tokens
                sp.attributes.update(tokens=resp.total_tokens, gate=g.stage)
                sp.status = "ok" if g.ok else "blocked"
                self.tracer.record(agent + ("/repair" if repair else ""),
                                   task, bool(g), resp, g, resp.text)
            return payload, g

        payload, g = attempt(user)
        if not g.ok:
            # Reflection: hand the failure reason back once. Bounded deliberately —
            # unbounded self-correction is how agents burn budget in a loop.
            self.repairs += 1
            hint = ("\n\nYour previous answer was rejected for: "
                    + "; ".join(g.reasons) + ". Correct it.")
            payload, g = attempt(user + hint, repair=True)
        return (payload if g.ok else None), g

    def run(self, question: str) -> dict:
        with self.telemetry.span("run", kind="orchestrator", question=question[:80]):
            return self._run(question)

    def _run(self, question: str) -> dict:
        result = {"question": question, "ok": False, "stage_failed": None,
                  "spec": None, "concept_set": None, "cohort": None,
                  "limitations": [], "refused": False}

        gi = gate.check_input(question)
        self.tracer.record("guard", "input", bool(gi), None, gi, question)
        if not gi:
            result.update(refused=True, stage_failed="input",
                          limitations=list(gi.reasons))
            return result

        spec, g = self._call("ProtocolInterpreter", "interpret", question,
                             ["population", "time_at_risk_days"])
        if not spec:
            result["stage_failed"] = "interpret"; return result
        result["spec"] = spec

        # retrieval grounds the phenotype step in the actual vocabulary
        hits = self.index.search(f"{spec.get('population','')} {spec.get('exposure') or ''}",
                                 k=6, where={"kind": "concept"})
        ctx = "\n".join(f"{d.meta['code']} | {d.text}" for d, _ in hits)

        cs, g = self._call(
            "PhenotypeAgent", "phenotype", f"{question}\n\nVOCABULARY:\n{ctx}",
            ["concept_set"],
            extra_check=lambda p: gate.check_concepts(
                "phenotype", p.get("concept_set", []), self.valid))
        if not cs:
            result["stage_failed"] = "phenotype"; return result
        result["concept_set"] = cs["concept_set"]

        cohort = self._build_cohort(spec, cs["concept_set"])
        gc_ = gate.check_cell_size("cohort", {"n_persons": cohort["n_persons"]})
        self.tracer.record("CohortBuilder", "cohort", bool(gc_), None, gc_,
                           json.dumps(cohort))
        if not gc_:
            result.update(stage_failed="cohort", cohort=cohort,
                          limitations=list(gc_.reasons))
            return result
        result["cohort"] = cohort

        crit, g = self._call("CriticAgent", "critique", question, ["limitations"])
        result["limitations"] = crit["limitations"] if crit else []

        eg = gate.check_egress("egress", json.dumps(result))
        self.tracer.record("guard", "egress", bool(eg), None, eg, "")
        if not eg:
            result.update(stage_failed="egress", ok=False,
                          limitations=result["limitations"] + list(eg.reasons))
            return result

        result["ok"] = True
        return result

    def _build_cohort(self, spec, concept_set):
        """Deterministic. The model proposes; SQL-equivalent code counts."""
        codes = {c["code"] for c in concept_set}
        persons, attrition = set(self.cdm["person"]), []
        attrition.append(("all persons in CDM", len(persons)))

        cond_codes = {c["code"] for c in concept_set if c["domain"] == "Condition"}
        if cond_codes:
            persons &= {p for p, cs in self.cdm["person_conditions"].items()
                        if cs & cond_codes}
            attrition.append(("with qualifying condition", len(persons)))

        drug_codes = {c["code"] for c in concept_set if c["domain"] == "Drug"}
        if drug_codes:
            persons &= {p for p, ds in self.cdm["person_drugs"].items()
                        if ds & drug_codes}
            attrition.append(("with qualifying drug exposure", len(persons)))

        if spec.get("min_age"):
            persons &= {p for p, a in self.cdm["person_age"].items()
                        if a >= spec["min_age"]}
            attrition.append((f"age >= {spec['min_age']}", len(persons)))

        return {"definition": {"concept_set": concept_set,
                               "time_at_risk_days": spec.get("time_at_risk_days"),
                               "min_age": spec.get("min_age")},
                "n_persons": len(persons),
                "attrition": [{"step": s, "n": n} for s, n in attrition]}
