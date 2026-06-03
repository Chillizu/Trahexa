"""Ollama API client — calls gemma4 for CoT + action generation."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:e4b"


class OllamaClient:
    """Lightweight Ollama API wrapper."""

    def __init__(self, model: str = DEFAULT_MODEL, host: str = OLLAMA_HOST):
        self.model = model
        self.host = host
        self._client = httpx.Client(base_url=host, timeout=120)

    def generate(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.7,
        max_tokens: int = 512,
        timeout: int = 180,
    ) -> str:
        """Generate a response from the model."""
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system:
            payload["system"] = system

        old_timeout = self._client.timeout
        self._client.timeout = timeout
        try:
            resp = self._client.post("/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "").strip()
        finally:
            self._client.timeout = old_timeout

    def close(self):
        self._client.close()


# ── Convenience helpers ───────────────────────────────────────────

SYSTEM_PROMPT = """You are an AI agent in a Linux terminal sandbox.
You can execute bash commands to explore the environment and complete tasks.

Always think step by step, then output exactly one action.

Output format:
<thought>your reasoning here</thought>
<bash>the command to execute</bash>

or when done:
<finish/>"""


def extract_bash(text: str) -> str | None:
    """Extract <bash> command from model output."""
    m = re.search(r"<bash>(.*?)</bash>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def extract_thought(text: str) -> str:
    """Extract <thought> from model output."""
    m = re.search(r"<thought>(.*?)</thought>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def has_finish(text: str) -> bool:
    """Check if model wants to finish."""
    return bool(re.search(r"<finish\s*/>", text, re.IGNORECASE))


# ── Self-test ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    client = OllamaClient()

    prompt = "List all files in the current directory with details."
    print(f"Prompt: {prompt}\n")

    response = client.generate(prompt, system=SYSTEM_PROMPT)
    print(f"Response:\n{response}\n")

    thought = extract_thought(response)
    cmd = extract_bash(response)
    done = has_finish(response)

    print(f"Thought: {thought}")
    print(f"Command: {cmd}")
    print(f"Finish:  {done}")

    if cmd:
        print(f"\n✅ Extracted bash command: {cmd}")
    else:
        print("\n⚠️  No bash command found in response")
        sys.exit(1)
