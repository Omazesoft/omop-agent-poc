"""
Observability: spans, not just log lines.

A flat log tells you what happened. A span tree tells you what happened *inside
what*, which is the question you actually have when an agent run goes wrong three
steps deep. Every span carries a run_id and a parent_id, so a run reconstructs
into a tree.

Exporters are optional and guarded. With none configured this writes JSONL and
nothing else — the repo still runs with no dependencies and no network.

    export OMOP_AGENT_TRACING=langfuse     # + LANGFUSE_PUBLIC_KEY / _SECRET_KEY
    export OMOP_AGENT_TRACING=otel         # + OTEL_EXPORTER_OTLP_ENDPOINT
"""
from __future__ import annotations
import json, os, time, uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict


@dataclass
class Span:
    span_id: str
    run_id: str
    parent_id: str | None
    name: str
    kind: str                       # orchestrator | agent | llm | gate | tool
    started_at: float
    ended_at: float | None = None
    status: str = "unset"           # ok | error | blocked
    attributes: dict = field(default_factory=dict)
    events: list = field(default_factory=list)

    @property
    def duration_ms(self):
        return None if self.ended_at is None else (self.ended_at - self.started_at) * 1000


class Telemetry:
    def __init__(self, run_id: str | None = None, path="traces/spans.jsonl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.spans: list[Span] = []
        self._stack: list[str] = []
        self._exporter = _make_exporter()

    @contextmanager
    def span(self, name: str, kind: str = "agent", **attrs):
        s = Span(span_id=uuid.uuid4().hex[:12], run_id=self.run_id,
                 parent_id=self._stack[-1] if self._stack else None,
                 name=name, kind=kind, started_at=time.time(), attributes=dict(attrs))
        self.spans.append(s)
        self._stack.append(s.span_id)
        try:
            yield s
            if s.status == "unset":
                s.status = "ok"
        except Exception as e:
            s.status = "error"
            s.events.append({"type": "exception", "message": str(e)})
            raise
        finally:
            s.ended_at = time.time()
            self._stack.pop()
            with open(self.path, "a") as f:
                f.write(json.dumps(asdict(s), default=str) + "\n")
            if self._exporter:
                try:
                    self._exporter(s)
                except Exception:
                    pass        # telemetry must never break the run

    def tree(self):
        """Reconstruct the span tree for display."""
        by_parent = {}
        for s in self.spans:
            by_parent.setdefault(s.parent_id, []).append(s)
        def walk(pid, depth=0):
            out = []
            for s in by_parent.get(pid, []):
                out.append((depth, s))
                out += walk(s.span_id, depth + 1)
            return out
        return walk(None)


def _make_exporter():
    mode = os.environ.get("OMOP_AGENT_TRACING", "").lower()
    if mode == "langfuse":
        try:
            from langfuse import Langfuse
            lf = Langfuse()
            def export(s: Span):
                lf.trace(id=s.run_id, name="omop-agent-run").span(
                    id=s.span_id, name=s.name, parent_observation_id=s.parent_id,
                    metadata={"kind": s.kind, "status": s.status, **s.attributes},
                    start_time=s.started_at, end_time=s.ended_at)
            return export
        except Exception:
            return None
    if mode == "otel":
        try:
            from opentelemetry import trace as ot
            tracer = ot.get_tracer("omop-agent-poc")
            def export(s: Span):
                with tracer.start_as_current_span(s.name) as os_:
                    for k, v in {**s.attributes, "kind": s.kind,
                                 "status": s.status, "run_id": s.run_id}.items():
                        os_.set_attribute(f"omop.{k}", str(v))
            return export
        except Exception:
            return None
    return None
