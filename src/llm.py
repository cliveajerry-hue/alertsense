"""Swappable LLM clients. Each has complete(system, user, schema) -> Reply with JSON text and token counts.

Pick one in .env (never committed):
  LLM_PROVIDER=claude   needs ANTHROPIC_API_KEY (optional CLAUDE_MODEL, default claude-sonnet-5-5)
  LLM_PROVIDER=azure    needs AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT
                        (optional AZURE_OPENAI_API_VERSION, LLM_PRICE_INPUT_PER_M, LLM_PRICE_OUTPUT_PER_M)
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

# US dollars per 1 million tokens (input, output), from Anthropic's price list.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    model: str

    def cost_usd(self) -> float | None:
        """None when the price is unknown (Azure deployments: set LLM_PRICE_INPUT_PER_M / _OUTPUT_PER_M)."""
        price = PRICES.get(self.model)
        if "LLM_PRICE_INPUT_PER_M" in os.environ:
            price = (float(os.environ["LLM_PRICE_INPUT_PER_M"]), float(os.environ["LLM_PRICE_OUTPUT_PER_M"]))
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1e6


def load_env(path: Path = Path(".env")) -> None:
    """Read KEY=value lines from .env into the environment (values already set win)."""
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"'))


class ClaudeClient:
    def __init__(self, model: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        # Frozen choice: picked by F1 on the 7 tuning series (results/triage/tuning_*). CLAUDE_MODEL overrides it.
        self.model = model or os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")

    def complete(self, system: str, user: str, schema: dict) -> Reply:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},  # low: a short classification
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if the model declines, the API retries on a fallback model
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("model declined the request")
        text = next(b.text for b in response.content if b.type == "text")
        return Reply(text, response.usage.input_tokens, response.usage.output_tokens, self.model)


class AzureOpenAIClient:
    def __init__(self):
        from openai import AzureOpenAI
        self.client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )
        self.model = os.environ["AZURE_OPENAI_DEPLOYMENT"]

    def complete(self, system: str, user: str, schema: dict) -> Reply:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_schema", "json_schema": {"name": "triage", "schema": schema, "strict": True}},
        )
        usage = response.usage
        return Reply(response.choices[0].message.content, usage.prompt_tokens, usage.completion_tokens, self.model)


class FakeClient:
    """For tests: answers with a fixed dict, or with respond(user_prompt) -> dict. Keeps every prompt it saw."""

    def __init__(self, respond):
        self.respond, self.prompts = respond, []

    def complete(self, system: str, user: str, schema: dict) -> Reply:
        self.prompts.append(user)
        answer = self.respond(user) if callable(self.respond) else self.respond
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return Reply(text, len(system + user) // 4, len(text) // 4, "fake")


def make_client(model: str | None = None):
    """model overrides CLAUDE_MODEL (Claude only)."""
    load_env()
    provider = os.environ.get("LLM_PROVIDER", "")
    if provider == "claude":
        return ClaudeClient(model)
    if provider == "azure":
        return AzureOpenAIClient()
    raise RuntimeError("No LLM set up. Add LLM_PROVIDER=claude or LLM_PROVIDER=azure (and its key) to .env")
