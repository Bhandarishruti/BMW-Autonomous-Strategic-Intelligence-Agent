"""LLM client targeting Ollama via its OpenAI-compatible endpoint.

Why this design?
- Ollama exposes /v1/chat/completions matching the OpenAI schema, so we use the
  openai SDK pointed at localhost. Swapping to vLLM, LM Studio, or llama.cpp
  server is a one-line base_url change. Backend-agnostic by design.
- temperature=0.2 for analytical tasks — consistent outputs across reruns.
- JSON-extraction helper handles cases where local models wrap JSON in markdown
  or add commentary before/after.
- /no_think disables Qwen3 chain-of-thought mode: 60s → 10s per call.
- chat_json accepts max_tokens so the CEO agent can request more tokens
  for its larger synthesis prompt.
"""
import os
import json
import re
import httpx
from openai import OpenAI


class LLMClient:
    def __init__(self, base_url: str = None, model: str = None,
                 temperature: float = 0.2, max_tokens: int = 1500):
        self.base_url  = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self.model     = model or os.getenv("OLLAMA_MODEL", "qwen3:8b")
        self.temperature = temperature
        self.max_tokens  = max_tokens
        # Explicit httpx client avoids the 'proxies' kwarg conflict between
        # newer openai SDK versions and older httpx versions
        self.client = OpenAI(
            base_url=self.base_url,
            api_key="ollama",
            http_client=httpx.Client(),
        )

    def chat(self, system: str, user: str,
             temperature: float = None, max_tokens: int = None) -> str:
        # /no_think disables Qwen3 chain-of-thought reasoning.
        # For non-Qwen models this token is silently ignored.
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            messages=[
                {"role": "system", "content": system + "\n/no_think"},
                {"role": "user",   "content": user},
            ],
        )
        return resp.choices[0].message.content or ""

    def chat_json(self, system: str, user: str,
                  temperature: float = None, max_tokens: int = None) -> dict:
        """Request JSON output; robustly extract from possibly-noisy responses.

        max_tokens can be overridden per call — the CEO agent uses 2500
        because its prompt is significantly larger than extraction prompts.
        """
        sys_aug = system + "\n\nRespond ONLY with valid JSON. No prose, no markdown."
        raw = self.chat(sys_aug, user,
                        temperature=temperature,
                        max_tokens=max_tokens or self.max_tokens)
        return self._extract_json(raw)

    @staticmethod
    def _extract_json(text: str):
        if not text:
            return {}
        # Strip markdown fences
        text = re.sub(r"^```(?:json)?\s*", "", text.strip())
        text = re.sub(r"\s*```$", "", text.strip())
        # Try direct parse
        try:
            return json.loads(text)
        except Exception:
            pass
        # Find largest balanced { } or [ ] block
        for opener, closer in [("{", "}"), ("[", "]")]:
            start = text.find(opener)
            if start == -1:
                continue
            depth = 0
            for i in range(start, len(text)):
                if text[i] == opener:
                    depth += 1
                elif text[i] == closer:
                    depth -= 1
                    if depth == 0:
                        candidate = text[start:i + 1]
                        try:
                            return json.loads(candidate)
                        except Exception:
                            break
        return {"_raw": text, "_parse_error": True}
