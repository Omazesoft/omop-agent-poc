"""
Real provider adapters.

Present, importable, and never exercised in CI — they require network and a key.
They exist to show the interface is genuinely provider-agnostic rather than
shaped around the stub. Enable with OMOP_AGENT_PROVIDER=openai|anthropic.
"""
from __future__ import annotations
import os, time
from .provider import LLMProvider, LLMResponse


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self._client = None

    def _lazy(self):
        if self._client is None:
            from openai import OpenAI              # noqa: imported lazily on purpose
            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        return self._client

    def complete(self, system: str, user: str, **kw) -> LLMResponse:
        t0 = time.perf_counter()
        r = self._lazy().chat.completions.create(
            model=self.model, temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        return LLMResponse(
            text=r.choices[0].message.content,
            prompt_tokens=r.usage.prompt_tokens,
            completion_tokens=r.usage.completion_tokens,
            latency_ms=(time.perf_counter() - t0) * 1000,
            provider=self.name, model=self.model)


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-5"):
        self.model = model
        self._client = None

    def _lazy(self):
        if self._client is None:
            import anthropic                        # noqa
            self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        return self._client

    def complete(self, system: str, user: str, **kw) -> LLMResponse:
        t0 = time.perf_counter()
        r = self._lazy().messages.create(
            model=self.model, max_tokens=1500, temperature=0,
            system=system, messages=[{"role": "user", "content": user}])
        return LLMResponse(
            text=r.content[0].text,
            prompt_tokens=r.usage.input_tokens,
            completion_tokens=r.usage.output_tokens,
            latency_ms=(time.perf_counter() - t0) * 1000,
            provider=self.name, model=self.model)


def get_provider() -> LLMProvider:
    """
    Provider selection happens here and nowhere else. No agent imports a vendor
    SDK, so a model swap never touches agent logic.
    """
    choice = os.environ.get("OMOP_AGENT_PROVIDER", "stub").lower()
    if choice in ("litellm", "openrouter"):
        from .litellm_provider import LiteLLMProvider
        return LiteLLMProvider()
    if choice == "openai":
        return OpenAIProvider()
    if choice == "anthropic":
        return AnthropicProvider()
    from .provider import StubProvider
    return StubProvider()
