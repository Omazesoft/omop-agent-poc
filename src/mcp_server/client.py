"""
Thin MCP client. Spawns the server over stdio, lists tools, calls them.

Kept separate from the agents so the graph depends on an interface, not on a
transport. Swap stdio for streamable-http and nothing upstream changes.
"""
from __future__ import annotations
import asyncio, json, os, sys
from contextlib import asynccontextmanager
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "omop_server.py")


@asynccontextmanager
async def omop_session():
    params = StdioServerParameters(command=sys.executable, args=[SERVER])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


def _unwrap(result):
    """
    MCP returns a LIST of content blocks. A tool returning a list of rows emits
    one block per row — reading only the first silently truncates every
    multi-row result to a single item, which is exactly the bug this replaced.
    """
    sc = getattr(result, "structuredContent", None)
    if sc:
        return sc.get("result", sc) if isinstance(sc, dict) else sc

    parsed = []
    for block in (result.content or []):
        text = getattr(block, "text", None)
        if text is None:
            continue
        try:
            parsed.append(json.loads(text))
        except Exception:
            parsed.append(text)
    if not parsed:
        return None
    return parsed[0] if len(parsed) == 1 else parsed


class OmopTools:
    """Synchronous facade so the graph nodes stay readable."""

    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self.calls: list[dict] = []          # every tool call, for the trace

    def _run(self, name, args):
        async def go():
            async with omop_session() as s:
                r = await s.call_tool(name, args)
                return _unwrap(r)
        out = self._loop.run_until_complete(go())
        self.calls.append({"tool": name, "args": args, "result": out})
        return out

    def list_tools(self):
        async def go():
            async with omop_session() as s:
                return [(t.name, (t.description or "").split("\n")[0])
                        for t in (await s.list_tools()).tools]
        return self._loop.run_until_complete(go())

    def search_vocabulary(self, query, domain=None, limit=5):
        a = {"query": query, "limit": limit}
        if domain:
            a["domain"] = domain
        return self._run("search_vocabulary", a)

    def count_cohort(self, condition_codes=None, drug_codes=None, min_age=None):
        return self._run("count_cohort", {"condition_codes": condition_codes or [],
                                          "drug_codes": drug_codes or [],
                                          "min_age": min_age})

    def describe_cdm(self):
        return self._run("describe_cdm", {})


if __name__ == "__main__":
    t = OmopTools()
    print("tools exposed by the MCP server:")
    for n, d in t.list_tools():
        print(f"  {n:<20} {d}")
    print("\ndescribe_cdm ->", t.describe_cdm())
    print("\nsearch_vocabulary('type 2 diabetes') ->")
    for h in t.search_vocabulary("type 2 diabetes", domain="Condition", limit=3):
        print("   ", h)
    print("\ncount_cohort(E11.9 + metformin, age>=40) ->")
    print("   ", t.count_cohort(["E11.9"], ["860975"], 40))
    print("\nsmall-cell suppression check ->")
    print("   ", t.count_cohort(["N18.3"], ["310798"], 88))
