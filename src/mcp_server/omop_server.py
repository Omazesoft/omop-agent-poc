"""
MCP server exposing the OMOP CDM as callable tools.

This is a real Model Context Protocol server over stdio — any MCP client can
connect to it, including Claude Desktop:

    {"mcpServers": {"omop": {"command": "python",
                             "args": ["src/mcp_server/omop_server.py"]}}}

Why this matters architecturally: without MCP the orchestrator hands the model a
blob of retrieved context and hopes. With MCP the model *calls* a tool with typed
arguments and gets a typed result back. The vocabulary lookup stops being a string
in a prompt and becomes an interface with a contract.

The safety position is unchanged: these tools are read-only and aggregate-only.
`count_cohort` refuses to return counts below the minimum cell size — enforced
server-side, so no prompt and no client can talk it out of that.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.mcpserver import MCPServer
from cdm import load_cdm, build_index, CONDITIONS, DRUGS, MEASUREMENTS
from governance.gate import MIN_CELL_SIZE

server = MCPServer(
    name="omop-cdm",
    title="OMOP CDM tools",
    instructions=("Read-only access to a synthetic OMOP CDM. Aggregate results only. "
                  "Counts below the minimum cell size are suppressed."),
)

_CDM = load_cdm()
_INDEX, _VALID = build_index()
_ALL = {c: n for c, n in CONDITIONS} | {d: n for d, n in DRUGS} | {m: n for m, n in MEASUREMENTS}
_DOMAIN = ({c: "Condition" for c, _ in CONDITIONS} | {d: "Drug" for d, _ in DRUGS}
           | {m: "Measurement" for m, _ in MEASUREMENTS})


@server.tool()
def search_vocabulary(query: str, domain: str | None = None, limit: int = 5) -> list[dict]:
    """Search the OMOP vocabulary for concepts matching a clinical term.

    Hybrid BM25 + dense retrieval. Returns concept codes that actually exist —
    the model cannot invent one and have it pass, because every code the agent
    later submits is checked against this same vocabulary.

    Args:
        query: clinical term, e.g. "type 2 diabetes" or "metformin"
        domain: optional filter — Condition, Drug or Measurement
        limit: maximum concepts to return
    """
    where = {"kind": "concept"}
    if domain:
        where["domain"] = domain
    hits = _INDEX.search(query, k=limit, where=where)
    return [{"code": d.meta["code"], "name": _ALL.get(d.meta["code"], d.text),
             "domain": d.meta["domain"], "score": round(s, 4)} for d, s in hits]


@server.tool()
def count_cohort(condition_codes: list[str] | None = None,
                 drug_codes: list[str] | None = None,
                 min_age: int | None = None) -> dict:
    """Count persons matching a cohort definition, with an attrition table.

    Aggregate only — never returns person-level rows. Counts below the minimum
    cell size are suppressed server-side.

    Args:
        condition_codes: OMOP condition source codes, e.g. ["E11.9"]
        drug_codes: OMOP drug source codes, e.g. ["860975"]
        min_age: minimum age in years
    """
    unknown = [c for c in (condition_codes or []) + (drug_codes or []) if c not in _VALID]
    if unknown:
        return {"error": "unknown concept code(s)", "codes": unknown}

    persons = set(_CDM["person"])
    attrition = [{"step": "all persons in CDM", "n": len(persons)}]
    if condition_codes:
        persons &= {p for p, cs in _CDM["person_conditions"].items()
                    if cs & set(condition_codes)}
        attrition.append({"step": "with qualifying condition", "n": len(persons)})
    if drug_codes:
        persons &= {p for p, ds in _CDM["person_drugs"].items() if ds & set(drug_codes)}
        attrition.append({"step": "with qualifying drug exposure", "n": len(persons)})
    if min_age is not None:
        persons &= {p for p, a in _CDM["person_age"].items() if a >= min_age}
        attrition.append({"step": f"age >= {min_age}", "n": len(persons)})

    n = len(persons)
    if 0 < n < MIN_CELL_SIZE:
        return {"n_persons": None, "suppressed": True,
                "reason": f"count below minimum cell size ({MIN_CELL_SIZE})",
                "attrition": attrition}
    return {"n_persons": n, "suppressed": False, "attrition": attrition}


@server.tool()
def describe_cdm() -> dict:
    """Return the shape of the CDM: table counts and available domains."""
    return {"persons": len(_CDM["person"]),
            "domains": sorted(set(_DOMAIN.values())),
            "concepts": len(_VALID),
            "synthetic": True,
            "note": "Synthetic data with a fixed seed. Not for clinical use."}


if __name__ == "__main__":
    server.run(transport="stdio")
