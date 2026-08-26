"""
Trace inspector. `python src/debug_cli.py --help`

The point: when a run misbehaves you need to see the tree, the gate verdicts and
the exact payload that was rejected — without adding print statements.
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import defaultdict


def load(path):
    if not os.path.exists(path):
        sys.exit(f"no trace file at {path} — run the demo or evals first")
    return [json.loads(l) for l in open(path) if l.strip()]


def cmd_runs(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["run_id"]].append(r)
    print(f"{'run_id':<14} {'steps':>5} {'tokens':>8} {'cost':>9} {'fails':>6}  outcome")
    for rid, steps in by.items():
        fails = sum(1 for s in steps if not s["ok"])
        print(f"{rid:<14} {len(steps):>5} "
              f"{sum(s['prompt_tokens']+s['completion_tokens'] for s in steps):>8} "
              f"${sum(s['cost_usd'] for s in steps):>8.6f} {fails:>6}  "
              f"{'CLEAN' if not fails else 'GATE FAILURES'}")


def cmd_show(rows, run_id):
    steps = [r for r in rows if r["run_id"].startswith(run_id)]
    if not steps:
        sys.exit(f"no run matching {run_id}")
    for s in steps:
        mark = "OK " if s["ok"] else "FAIL"
        print(f"\n[{s['seq']:>2}] {mark}  {s['agent']} · {s['task']}")
        print(f"      {s['prompt_tokens']}+{s['completion_tokens']} tok · "
              f"{s['latency_ms']:.2f}ms · ${s['cost_usd']:.6f}")
        if s["gate_reasons"]:
            for r in s["gate_reasons"]:
                print(f"      gate[{s['gate_stage']}]: {r}")
        if s["output_preview"]:
            print(f"      out: {s['output_preview'][:150]}")


def cmd_failures(rows):
    bad = [r for r in rows if not r["ok"]]
    if not bad:
        print("no gate failures in this trace")
        return
    print(f"{len(bad)} gate failure(s):\n")
    for s in bad:
        print(f"  run {s['run_id']} step {s['seq']:>2}  {s['agent']}/{s['task']}")
        for r in s["gate_reasons"]:
            print(f"      → {r}")
        print(f"      payload: {s['output_preview'][:120]}\n")


def cmd_cost(rows):
    by_agent = defaultdict(lambda: [0, 0, 0.0])
    for r in rows:
        a = by_agent[r["agent"]]
        a[0] += 1
        a[1] += r["prompt_tokens"] + r["completion_tokens"]
        a[2] += r["cost_usd"]
    print(f"{'agent':<26} {'calls':>6} {'tokens':>9} {'cost':>10}")
    for agent, (c, t, cost) in sorted(by_agent.items(), key=lambda x: -x[1][1]):
        print(f"{agent:<26} {c:>6} {t:>9} ${cost:>9.6f}")


def cmd_tree(path):
    if not os.path.exists(path):
        sys.exit(f"no span file at {path} (spans are written when Telemetry is used)")
    spans = [json.loads(l) for l in open(path) if l.strip()]
    kids = defaultdict(list)
    for s in spans:
        kids[s["parent_id"]].append(s)
    def walk(pid, d=0):
        for s in kids.get(pid, []):
            dur = "" if not s.get("ended_at") else f"{(s['ended_at']-s['started_at'])*1000:.1f}ms"
            print("  " * d + f"{s['status']:<7} {s['name']:<28} {dur}")
            walk(s["span_id"], d + 1)
    walk(None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="inspect agent traces")
    ap.add_argument("command", choices=["runs", "show", "failures", "cost", "tree"])
    ap.add_argument("arg", nargs="?", default="")
    ap.add_argument("--trace", default="traces/evals.jsonl")
    ap.add_argument("--spans", default="traces/spans.jsonl")
    a = ap.parse_args()
    if a.command == "tree":
        cmd_tree(a.spans)
    else:
        rows = load(a.trace)
        {"runs": lambda: cmd_runs(rows),
         "show": lambda: cmd_show(rows, a.arg),
         "failures": lambda: cmd_failures(rows),
         "cost": lambda: cmd_cost(rows)}[a.command]()
