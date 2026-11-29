"""LLM clients (the decoder models).

Every LLM call in TrueStar goes through `generate_structured`, which asks a
model for JSON matching a Pydantic schema, validates the reply, and retries
when the reply is malformed.

Two providers are supported:

* `AnthropicLLM`: hosted Claude model through the official `anthropic` SDK,
  using structured outputs (`messages.parse`), so replies match the schema.
* `OllamaLLM`: a local open-weight model (e.g. Llama 3.1 8B) through the
  `ollama` SDK, using its JSON-schema `format` option and temperature 0.

Note on determinism: the proposal asks for temperature 0. Current Claude
models do not accept sampling parameters, so for Claude we rely on structured
outputs plus a low effort setting instead; Ollama runs at temperature 0.
"""

import logging
import time
from typing import Protocol, TypeVar

import anthropic
import ollama
from pydantic import BaseModel, ValidationError

from truestar.config import Settings

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

# A chat message: {"role": "user" | "assistant", "content": "..."}
Message = dict[str, str]


class LLMError(Exception):
    """Raised when the LLM cannot produce a valid response."""


class LLMClient(Protocol):
    """What the pipeline needs from an LLM."""

    name: str

    def complete_json(
        self,
        system: str,
        messages: list[Message],
        schema: type[SchemaT],
        max_tokens: int,
    ) -> SchemaT:
        """Return one response parsed into `schema` (no retries)."""
        ...


class AnthropicLLM:
    """Claude through the Anthropic API."""

    def __init__(self, model: str, effort: str = "low", api_key: str | None = None):
        self.model = model
        self.effort = effort
        self.name = f"anthropic/{model}"
        # With api_key=None the SDK reads ANTHROPIC_API_KEY from the environment.
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=3)

    def complete_json(
        self,
        system: str,
        messages: list[Message],
        schema: type[SchemaT],
        max_tokens: int,
    ) -> SchemaT:
        try:
            response = self._client.messages.parse(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                output_format=schema,
                output_config={"effort": self.effort},
            )
        except anthropic.AuthenticationError as error:
            raise LLMError("Anthropic rejected the API key. Check ANTHROPIC_API_KEY.") from error
        except anthropic.BadRequestError as error:
            raise LLMError(f"Anthropic rejected the request: {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("Could not reach the Anthropic API.") from error
        except anthropic.APIStatusError as error:
            # Rate limits and server errors were already retried by the SDK.
            raise LLMError(f"Anthropic API error {error.status_code}: {error.message}") from error

        if response.stop_reason == "refusal":
            raise LLMError("The model declined this request.")
        if response.stop_reason == "max_tokens":
            raise LLMError("The response was cut off (max_tokens reached).")
        if response.parsed_output is None:
            raise LLMError("The response did not contain parsable JSON.")
        return response.parsed_output


class OllamaLLM:
    """An open-weight model served locally by Ollama."""

    def __init__(self, model: str, host: str):
        self.model = model
        self.name = f"ollama/{model}"
        self._client = ollama.Client(host=host)

    def complete_json(
        self,
        system: str,
        messages: list[Message],
        schema: type[SchemaT],
        max_tokens: int,
    ) -> SchemaT:
        full_messages = [{"role": "system", "content": system}]
        full_messages.extend(messages)
        try:
            response = self._client.chat(
                model=self.model,
                messages=full_messages,
                format=schema.model_json_schema(),
                options={"temperature": 0, "num_predict": max_tokens},
            )
        except ollama.ResponseError as error:
            raise LLMError(f"Ollama error: {error.error}") from error
        except ConnectionError as error:
            raise LLMError("Could not reach Ollama. Is `ollama serve` running?") from error

        raw_text = response.message.content
        if raw_text is None:
            raise LLMError("Ollama returned an empty response.")
        try:
            return schema.model_validate_json(raw_text)
        except ValidationError as error:
            raise LLMError(f"Ollama returned JSON that does not match the schema: {error}") from error


def create_llm(settings: Settings, provider: str | None = None) -> LLMClient:
    """Build the LLM client for `provider` (defaults to settings.llm_provider)."""
    chosen = provider or settings.llm_provider
    if chosen == "anthropic":
        return AnthropicLLM(model=settings.anthropic_model, effort=settings.anthropic_effort)
    if chosen == "ollama":
        return OllamaLLM(model=settings.ollama_model, host=settings.ollama_host)
    raise ValueError(f"Unknown LLM provider: {chosen!r}. Use 'anthropic' or 'ollama'.")


def generate_structured(
    llm: LLMClient,
    system: str,
    messages: list[Message],
    schema: type[SchemaT],
    max_tokens: int = 8000,
    attempts: int = 3,
) -> SchemaT:
    """Call the LLM and return a validated `schema` object, retrying malformed output.

    Raises LLMError if every attempt fails.
    """
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return llm.complete_json(system, messages, schema, max_tokens)
        except (LLMError, ValidationError) as error:
            last_error = error
            logger.warning("LLM attempt %d/%d failed: %s", attempt, attempts, error)
            if attempt < attempts:
                time.sleep(attempt)  # short, growing pause before retrying
    raise LLMError(f"LLM failed after {attempts} attempts: {last_error}")
