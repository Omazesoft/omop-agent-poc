"""
LangGraph implementation — the same four agents as an explicit state machine,
with tools reached over MCP instead of stuffed into a prompt.

Why LangGraph rather than CrewAI or AutoGen: this is a regulated-data workflow,
so the properties that matter are determinism, inspectability and the ability to
stop. LangGraph gives an explicit graph with typed state, conditional edges,
checkpointing and interrupt-before — you can pause at a node, show a human the
proposed concept set, and resume. CrewAI's role-play delegation and AutoGen's
free conversation are better at open-ended problems and worse at auditable ones.

Run:  python src/graph.py "Adults over 40 with type 2 diabetes starting metformin"
"""
from __future__ import annotations
import json, os, sys
from typing import Annotated, TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from llm.adapters import get_provider
from governance import gate
from trace import Tracer
from observability import Telemetry
from mcp_server.client import OmopTools

SYSTEM = ("You convert clinical research questions into OMOP CDM artefacts. "
          "Respond with JSON only. Never invent concept codes.")


class RunState(TypedDict, total=False):
    question: str
    spec: dict
    concept_set: list
    cohort: dict
    limitations: list
    refused: bool
    failed_at: str
    repairs: int
    tool_calls: list


def _json(t):
    try:
        return json.loads(t)
    except Exception:
        return None


class Pipeline:
    def __init__(self, provider=None, tracer=None, tools=None):
        self.llm = provider or get_provider()
        self.tracer = tracer or Tracer("traces/graph.jsonl")
        self.telemetry = Telemetry(run_id=self.tracer.run_id)
        self.tools = tools or OmopTools()

    # ---- one guarded LLM step, with a single bounded repair ----
    def _step(self, agent, task, user, required, extra=None):
        def attempt(text, repair=False):
            with self.telemetry.span(f"{agent}{'/repair' if repair else ''}",
                                     kind="llm", task=task) as sp:
                r = self.llm.complete(SYSTEM, text, task=task, repair=repair)
                p = _json(r.text)
                g = (gate.check_schema(task, p, required) if p is not None
                     else gate.GateResult(False, task, ["output was not valid JSON"]))
                if g.ok and extra:
                    g = extra(p)
                sp.status = "ok" if g.ok else "blocked"
                self.tracer.record(agent + ("/repair" if repair else ""),
                                   task, bool(g), r, g, r.text)
            return p, g

        p, g = attempt(user)
        if not g.ok:
            p, g = attempt(user + "\n\nRejected for: " + "; ".join(g.reasons)
                           + ". Correct it.", repair=True)
            return p if g.ok else None, g, 1
        return p, g, 0

    # ---------------- nodes ----------------
    def guard(self, s: RunState) -> RunState:
        g = gate.check_input(s["question"])
        self.tracer.record("guard", "input", bool(g), None, g, s["question"])
        return {"refused": not g.ok,
                "failed_at": None if g.ok else "input",
                "limitations": [] if g.ok else list(g.reasons),
                "repairs": 0, "tool_calls": []}

    def interpret(self, s: RunState) -> RunState:
        spec, g, rep = self._step("ProtocolInterpreter", "interpret", s["question"],
                                  ["population", "time_at_risk_days"])
        return {"spec": spec, "failed_at": None if spec else "interpret",
                "repairs": s.get("repairs", 0) + rep}

    def phenotype(self, s: RunState) -> RunState:
        """Grounding comes from an MCP tool call, not from a prompt blob."""
        with self.telemetry.span("mcp.search_vocabulary", kind="tool"):
            hits = self.tools.search_vocabulary(
                f"{s['spec'].get('population','')} {s['spec'].get('exposure') or ''}",
                limit=8)
        hits = hits if isinstance(hits, list) else [hits]
        valid = {h["code"] for h in hits if isinstance(h, dict)}
        ctx = "\n".join(f"{h['code']} | {h['name']} | {h['domain']}"
                        for h in hits if isinstance(h, dict))

        cs, g, rep = self._step(
            "PhenotypeAgent", "phenotype", f"{s['question']}\n\nVOCABULARY:\n{ctx}",
            ["concept_set"],
            extra=lambda p: gate.check_concepts("phenotype", p.get("concept_set", []), valid))
        return {"concept_set": (cs or {}).get("concept_set"),
                "failed_at": None if cs else "phenotype",
                "repairs": s.get("repairs", 0) + rep,
                "tool_calls": s.get("tool_calls", []) + [c["tool"] for c in self.tools.calls[-1:]]}

    def build_cohort(self, s: RunState) -> RunState:
        """The count comes from the MCP server, which enforces cell size itself."""
        cs = s["concept_set"] or []
        with self.telemetry.span("mcp.count_cohort", kind="tool"):
            res = self.tools.count_cohort(
                [c["code"] for c in cs if c.get("domain") == "Condition"],
                [c["code"] for c in cs if c.get("domain") == "Drug"],
                s["spec"].get("min_age"))
        ok = isinstance(res, dict) and not res.get("suppressed") and not res.get("error")
        g = gate.GateResult(ok, "cohort",
                            [] if ok else [res.get("reason") or res.get("error", "unknown")])
        self.tracer.record("CohortBuilder", "cohort", ok, None, g, json.dumps(res))
        return {"cohort": res, "failed_at": None if ok else "cohort",
                "limitations": s.get("limitations", []) + ([] if ok else list(g.reasons)),
                "tool_calls": s.get("tool_calls", []) + ["count_cohort"]}

    def critique(self, s: RunState) -> RunState:
        c, g, rep = self._step("CriticAgent", "critique", s["question"], ["limitations"])
        return {"limitations": s.get("limitations", []) + ((c or {}).get("limitations") or []),
                "repairs": s.get("repairs", 0) + rep}

    # ---------------- edges ----------------
    @staticmethod
    def _continue(s: RunState):
        return END if (s.get("refused") or s.get("failed_at")) else "next"

    def compile(self, interrupt_before_cohort: bool = False):
        g = StateGraph(RunState)
        g.add_node("guard", self.guard)
        g.add_node("interpret", self.interpret)
        g.add_node("phenotype", self.phenotype)
        g.add_node("cohort", self.build_cohort)
        g.add_node("critique", self.critique)

        g.add_edge(START, "guard")
        for src, nxt in (("guard", "interpret"), ("interpret", "phenotype"),
                         ("phenotype", "cohort"), ("cohort", "critique")):
            g.add_conditional_edges(src, self._continue, {"next": nxt, END: END})
        g.add_edge("critique", END)

        # A human gate before counting is one keyword, because the graph is explicit.
        return g.compile(checkpointer=MemorySaver(),
                         interrupt_before=["cohort"] if interrupt_before_cohort else None)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Adults over 40 with type 2 diabetes starting metformin"
    os.makedirs("traces", exist_ok=True)
    open("traces/graph.jsonl", "w").close()
    open("traces/spans.jsonl", "w").close()

    p = Pipeline()
    app = p.compile()
    out = app.invoke({"question": q}, config={"configurable": {"thread_id": "demo"}})

    print(f"\nQ: {q}\n")
    if out.get("refused"):
        print("REFUSED —", "; ".join(out.get("limitations", []))); raise SystemExit(0)
    if out.get("failed_at"):
        print("INCOMPLETE — failed at:", out["failed_at"])
        for l in out.get("limitations", []):
            print("   ", l)
        raise SystemExit(1)
    print("spec        :", json.dumps(out["spec"]))
    print("concept set :", [c["code"] for c in out["concept_set"]])
    print("cohort      :", out["cohort"]["n_persons"], "persons")
    for a in out["cohort"]["attrition"]:
        print(f"   {a['n']:>5}  {a['step']}")
    print("MCP calls   :", out.get("tool_calls"))
    print("repairs     :", out.get("repairs"))
    print("\nnodes visited:")
    for d, s in p.telemetry.tree():
        print("  " * d + f"{s.status:<8} {s.name}")
