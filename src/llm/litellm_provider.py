"""
LiteLLM provider — one interface to ~100 model APIs, including OpenRouter.

Why this rather than per-vendor adapters: LiteLLM normalises the request, the
response and (usefully) the cost accounting across providers. Switching from
GPT to Claude to a local Ollama model becomes a string change, which is what
"model-agnostic" has to mean operationally or it means nothing.

    pip install litellm
    export OMOP_AGENT_PROVIDER=litellm
    export OMOP_AGENT_MODEL="openrouter/anthropic/claude-sonnet-4.5"
    export OPENROUTER_API_KEY=...

Other examples:
    OMOP_AGENT_MODEL="gpt-4o-mini"                        + OPENAI_API_KEY
    OMOP_AGENT_MODEL="anthropic/claude-sonnet-4-5"        + ANTHROPIC_API_KEY
    OMOP_AGENT_MODEL="openrouter/meta-llama/llama-3.3-70b-instruct"
    OMOP_AGENT_MODEL="ollama/llama3"                      (local, no key)
"""
from __future__ import annotations
import json, os, time
from .provider import LLMProvider, LLMResponse


class LiteLLMProvider(LLMProvider):
    name = "litellm"

    def __init__(self, model: str | None = None, temperature: float = 0.0,
                 max_retries: int = 2, timeout: int = 60):
        self.model = model or os.environ.get("OMOP_AGENT_MODEL", "gpt-4o-mini")
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout = timeout
        self._litellm = None

    def _lazy(self):
        if self._litellm is None:
            import litellm                       # imported lazily: optional dependency
            litellm.drop_params = True           # tolerate models lacking json mode
            litellm.set_verbose = False
            self._litellm = litellm
        return self._litellm

    def complete(self, system: str, user: str, **kw) -> LLMResponse:
        litellm = self._lazy()
        t0 = time.perf_counter()
        r = litellm.completion(
            model=self.model,
            temperature=self.temperature,
            num_retries=self.max_retries,
            timeout=self.timeout,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            metadata={"agent_task": kw.get("task", ""),
                      "repair": bool(kw.get("repair"))},
        )
        text = r.choices[0].message.content or ""
        u = getattr(r, "usage", None)
        pt = getattr(u, "prompt_tokens", 0) or 0
        ct = getattr(u, "completion_tokens", 0) or 0

        # LiteLLM knows per-model pricing; fall back silently if it doesn't.
        try:
            cost = float(litellm.completion_cost(completion_response=r))
        except Exception:
            cost = 0.0

        resp = LLMResponse(text=text, prompt_tokens=pt, completion_tokens=ct,
                           latency_ms=(time.perf_counter() - t0) * 1000,
                           provider=self.name, model=self.model)
        resp.exact_cost_usd = cost          # consumed by the tracer when present
        return resp
