"""Single question through the pipeline, with the trace printed."""
import sys, json, os
sys.path.insert(0, "src")
from cdm import load_cdm, build_index
from agents.pipeline import Orchestrator
from trace import Tracer

q = " ".join(sys.argv[1:]) or "Adults over 40 with type 2 diabetes starting metformin"
cdm = load_cdm(); idx, valid = build_index()
os.makedirs("traces", exist_ok=True); open("traces/demo.jsonl","w").close()
o = Orchestrator(cdm, idx, valid, tracer=Tracer("traces/demo.jsonl"))
r = o.run(q)

print(f"\nQ: {q}\n")
if r["refused"]:
    print("REFUSED —", "; ".join(r["limitations"])); raise SystemExit(0)
if not r["ok"]:
    print("INCOMPLETE — failed at:", r["stage_failed"]); raise SystemExit(1)
print("PICO-T spec:", json.dumps(r["spec"], indent=2))
print("\nConcept set:")
for c in r["concept_set"]:
    print(f"  {c['domain']:<12} {c['code']:<10} {c['name']}")
print(f"\nCohort: {r['cohort']['n_persons']} persons")
for a in r["cohort"]["attrition"]:
    print(f"  {a['n']:>5}  {a['step']}")
print("\nStated limitations:")
for l in r["limitations"]:
    print("  -", l)
print(f"\nrepairs invoked: {o.repairs}   trace: {json.dumps(o.tracer.totals)}")
