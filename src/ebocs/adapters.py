"""Ready-made `llm` functions for LLMLoadEstimator. Any function from prompt to reply text works;
this file only saves writing one for Claude."""
from __future__ import annotations

from typing import Callable


def anthropic_llm(model: str = "claude-opus-5-5", *, effort: str = "high", max_tokens: int = 16000,
                  client=None) -> Callable[[str], str]:
    """Claude through the Anthropic SDK (`pip install anthropic`, key in ANTHROPIC_API_KEY).

    Server-side fallbacks are on: if the model is overloaded or unavailable, the API retries the
    request on a fallback model instead of failing the search."""
    import anthropic

    client = client or anthropic.Anthropic()

    def call(prompt: str) -> str:
        response = client.beta.messages.create(
            model=model,
            max_tokens=max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": effort},
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("the model declined to give a load estimate")
        return "".join(block.text for block in response.content if block.type == "text")

    return call
