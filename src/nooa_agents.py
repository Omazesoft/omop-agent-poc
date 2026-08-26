"""
NOOA implementation — NVIDIA-labs Object Oriented Agents.

⚠️  NOT EXECUTED IN CI, AND NOT VERIFIED BY THE AUTHOR'S ENVIRONMENT.
    NOOA requires Python >= 3.12; this repo's other paths run on 3.10.
    Written against the documented API (github.com/NVIDIA-NeMo/labs-OO-Agents,
    arXiv 2607.20709). Treat as a reference implementation until you have run
    the command at the bottom of this file and seen it work.

    The LangGraph path in src/graph.py and the MCP server in src/mcp_server/
    ARE verified. This one is not. That distinction is deliberate.

Why include it at all: NOOA's central idea is a genuinely different answer to
"where does the model stop and the code start". In LangGraph that boundary is a
node in a graph. In NOOA it is the body of a method:

    async def interpret(...) -> Spec:   # `...` body  -> the LLM implements it
        ...
    def count_cohort(...) -> dict:      # real body   -> deterministic Python

So the audit question "which parts of this are a model guessing?" is answered by
reading the class, not by tracing a graph. For regulated work that is a real
advantage.

Install (needs Python >= 3.12):
    uv add "nooa @ git+https://github.com/NVIDIA-NeMo/labs-OO-Agents.git@main"
"""
from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nooa import Agent                                  # type: ignore
from nooa.unifiedllm.registry import get_llm_client     # type: ignore

from governance import gate
from mcp_server.client import OmopTools


# ---- typed contracts. NOOA uses annotations as the output schema, so these
# ---- dataclasses are the equivalent of the JSON-schema gate in the other paths.
@dataclass
class PicoSpec:
    population: str
    time_at_risk_days: int
    exposure: str | None = None
    comparator: str | None = None
    outcome: str | None = None
    min_age: int | None = None


@dataclass
class Concept:
    domain: str          # Condition | Drug | Measurement
    code: str
    name: str
    include_descendants: bool = False


@dataclass
class ConceptSet:
    concepts: list[Concept] = field(default_factory=list)


@dataclass
class Critique:
    limitations: list[str] = field(default_factory=list)


LLM = get_llm_client(os.environ.get("OMOP_AGENT_MODEL", "claude-haiku-4-5"))


class CohortAgent(Agent, llm=LLM):
    """
    You turn clinical research questions into OMOP CDM cohort definitions.

    You never invent concept codes. When you need a code, you search the
    vocabulary. You state what a study cannot conclude as readily as what it can.
    """

    # ---- state lives on the object ----
    tools: OmopTools

    # ================= deterministic methods =================
    # Real bodies. The model may CALL these, but it does not implement them —
    # counting is not a thing to be guessed at.

    def search_vocabulary(self, query: str, domain: str | None = None) -> list[dict]:
        """Search the OMOP vocabulary via MCP. Returns concepts that exist."""
        hits = self.tools.search_vocabulary(query, domain=domain, limit=8)
        return hits if isinstance(hits, list) else [hits]

    def count_cohort(self, condition_codes: list[str], drug_codes: list[str],
                     min_age: int | None) -> dict:
        """Count persons via MCP. Cell-size suppression is enforced server-side."""
        return self.tools.count_cohort(condition_codes, drug_codes, min_age)

    def validate(self, cs: ConceptSet) -> tuple[bool, list[str]]:
        """Reject any code that does not resolve in the vocabulary."""
        known = {h["code"] for h in self.search_vocabulary("", None)
                 if isinstance(h, dict)}
        g = gate.check_concepts("phenotype",
                                [{"code": c.code} for c in cs.concepts], known)
        return g.ok, list(g.reasons)

    # ================= generation methods =================
    # `...` bodies. The runtime hands these to the LLM; the signature is the
    # contract and this docstring is the prompt.

    async def interpret(self, question: str) -> PicoSpec:
        """
        Extract the PICO-T structure from the question.

        Set min_age only if the question states an age constraint. Default
        time_at_risk_days to 365 when unspecified.
        """
        ...

    async def phenotype(self, question: str, vocabulary: list[dict]) -> ConceptSet:
        """
        Choose concepts for this question, using ONLY codes present in
        `vocabulary`. Include descendants for parent categories such as a
        disease family; do not include them for a specific drug product.
        """
        ...

    async def critique(self, question: str, cohort: dict) -> Critique:
        """
        State the limitations of a study built this way — confounding, missing
        washout, prevalent-versus-incident users, and the fact that the data is
        synthetic. Be specific rather than generic.
        """
        ...

    # ================= orchestration =================
    async def run(self, question: str) -> dict:
        """Ordinary Python. The control flow is not delegated to a model."""
        g = gate.check_input(question)
        if not g.ok:
            return {"refused": True, "reasons": list(g.reasons)}

        spec = await self.interpret(question)

        vocab = self.search_vocabulary(f"{spec.population} {spec.exposure or ''}")
        cs = await self.phenotype(question, vocab)

        ok, reasons = self.validate(cs)
        if not ok:
            # one bounded repair, same policy as the other implementations
            cs = await self.phenotype(
                f"{question}\n\nRejected for: {'; '.join(reasons)}. Correct it.", vocab)
            ok, reasons = self.validate(cs)
            if not ok:
                return {"failed_at": "phenotype", "reasons": reasons}

        cohort = self.count_cohort(
            [c.code for c in cs.concepts if c.domain == "Condition"],
            [c.code for c in cs.concepts if c.domain == "Drug"],
            spec.min_age)
        if cohort.get("suppressed") or cohort.get("error"):
            return {"failed_at": "cohort",
                    "reasons": [cohort.get("reason") or cohort.get("error")]}

        crit = await self.critique(question, cohort)
        return {"ok": True, "spec": spec, "concept_set": cs,
                "cohort": cohort, "limitations": crit.limitations}


async def main():
    q = " ".join(sys.argv[1:]) or "Adults over 40 with type 2 diabetes starting metformin"
    agent = CohortAgent(tools=OmopTools())
    out = await agent.run(q)
    print(f"\nQ: {q}\n")
    print(out)


if __name__ == "__main__":
    # Verify with:   uv run python src/nooa_agents.py "…"
    # Trace viewer:  uv run nooa start-dev   -> http://localhost:5001
    asyncio.run(main())
