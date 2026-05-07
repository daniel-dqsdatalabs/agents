import json
import random
from enum import Enum
from typing import Any, List, Optional, Sequence, TypeVar

from openai import OpenAI
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from src.common.utils import extract_json_object, get_field, stringify_output
from src.config.settings import settings

BaseModelT = TypeVar("BaseModelT", bound=BaseModel)


class LLMProvider(str, Enum):
    """List of available LLM providers."""

    QWEN35 = "qwen/qwen3.5-4b"
    NEMOTRON3 = "nvidia/nemotron-3-nano-4b"
    MISTRAL3 = "mistralai/ministral-3-3b"
    QWEN3 = "qwen/qwen3-4b-thinking-2507"
    PHI4 = "microsoft/phi-4-mini-reasoning"
    GRANITE4 = "ibm-granite/granite-4.0-micro"
    GEMMA3 = "google/gemma-3-4b"

    @classmethod
    def get_by_name(cls, model_name: str | None = None) -> "LLMProvider":
        """Return the LLMProvider instance for the given string."""
        return cls.__members__.get(model_name or settings.llm_model)  # type: ignore[return-value]

    @classmethod
    def get_model(cls, model_name: "LLMProvider | str | None" = None) -> "LLMProvider":
        """Return the LLMProvider instance for the given string, or the configured default."""
        return cls.get_by_name(model_name)

    @classmethod
    def list_models(cls) -> list["LLMProvider"]:
        """Return the list of available model names."""
        return list["LLMProvider"](cls)

    @classmethod
    def random_model(cls) -> "LLMProvider":
        """Return a random LLMProvider instance with better randomness."""
        rnd = random.SystemRandom()
        models = cls.list_models()
        rnd.shuffle(models)
        return rnd.choice(models)

    def __str__(self) -> str:
        return self.value


class LLMClient:
    """Encapsulates OpenAI-compatible client for local LLM models."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: LLMProvider | None = None,
    ):
        """Initialize the LLMClient."""

        self.client = OpenAI(
            base_url=base_url or settings.llm_base_url,
            api_key=api_key or settings.llm_api_key,
        )
        self.current_model = model or LLMProvider.get_model()

    def run_prompt(
        self,
        messages: Sequence[dict],
        temperature: float | None = None,
        tools: list[dict] | None = None,
    ) -> str:
        """Run a prompt against the OpenAI API (Local Model) and return the text output."""

        if not messages:
            raise ValueError("Messages are required")

        kwargs = {
            "model": self.current_model.value,
            "messages": messages,
            "temperature": temperature if temperature is not None else settings.llm_temperature,
        }

        if tools:
            kwargs["tools"] = list(tools)
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**kwargs)
        return self._parse(response)

    def _parse(self, response: ChatCompletion) -> str:
        """Extract the model output from an OpenAI-compatible chat completion."""

        choices = get_field(response, "choices") or []

        if not choices:
            raise ValueError("Chat completion returned no choices")

        choice = choices[0]
        message = get_field(choice, "message") or choice
        model_extra = get_field(message, "model_extra") or {}

        candidates = [
            get_field(message, "content"),
            get_field(message, "refusal"),
            get_field(message, "reasoning_content"),
            get_field(model_extra, "reasoning_content"),
        ]

        for candidate in candidates:
            output = stringify_output(candidate)
            if output:
                return output

        raise ValueError(f"Chat completion returned no output: {response!r}")

    def run_structured(
        self,
        messages: Sequence[dict],
        response_model: type[BaseModelT],
        temperature: float | None = None,
        tools: Optional[List[dict]] = None,
    ) -> BaseModelT:
        """Run a prompt and return a parsed instance of `response_model`.

        Uses OpenAI Structured Outputs (`chat.completions.parse`) to coerce
        the model's reply into the given Pydantic class. Unlike `run_prompt`,
        errors are raised — there is no meaningful "empty" instance of an
        arbitrary BaseModel.
        """

        if not messages or not response_model:
            raise ValueError("Messages, and response_model are required")

        kwargs = {
            "model": self.current_model.value,
            "messages": messages,
            "response_format": response_model,
            "temperature": temperature if temperature is not None else settings.llm_temperature,
        }

        if tools:
            kwargs["tools"] = list(tools)
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.parse(**kwargs)
        message = response.choices[0].message

        if getattr(message, "refusal", None):
            raise ValueError(f"Model refused structured output: {message.refusal}")

        if message.parsed is not None:
            return message.parsed

        return self._parse_from_raw(message, response_model)

    def _parse_from_raw(self, message, response_model: type[BaseModelT]) -> BaseModelT:
        """Fallback parser for reasoning models that emit JSON via `reasoning_content`."""

        candidates = [
            getattr(message, "content", None),
            (getattr(message, "model_extra", None) or {}).get("reasoning_content"),
        ]
        for raw in candidates:
            payload = extract_json_object(raw)
            if payload is not None:
                return response_model.model_validate_json(payload)

        raise ValueError(
            "Model returned no parsed structured output. "
            f"content={getattr(message, 'content', None)!r}, "
            f"reasoning_content={(getattr(message, 'model_extra', None) or {}).get('reasoning_content')!r}"
        )

    def run_prompt_with_tools(
        self,
        messages: Sequence[dict],
        tools: list[dict],
    ) -> ChatCompletion:
        """Run a prompt against the OpenAI API (Local Model) and return a chat completion."""

        if not messages:
            raise ValueError("Messages are required")

        if not tools:
            raise ValueError("Tools are required")

        kwargs = {
            "model": self.current_model.value,
            "messages": messages,
            "tool_choice": "auto",
            "tools": list(tools),
        }

        response = self.client.chat.completions.create(**kwargs)
        return response

    def get_response_message(self, response: ChatCompletion):
        """Return the assistant message from either a completion or message response."""

        if hasattr(response, "choices"):
            return response.choices[0].message

        return response

    def get_finish_reason(self, response: ChatCompletion) -> str:
        """Return the completion finish reason when available."""

        if hasattr(response, "choices"):
            return response.choices[0].finish_reason

        if getattr(response, "tool_calls", None):
            return "tool_calls"

        return getattr(response, "finish_reason", "stop")

    def serialize_assistant_message(self, message: Any) -> dict:
        """Convert an OpenAI SDK message object to a dict for follow-up calls."""

        if isinstance(message, dict):
            return message

        return message.model_dump(exclude_none=True)

    def handle_tool_calls(self, tool_calls):
        """Handle tool calls requested by the model and return tool response messages."""

        if not tool_calls:
            return []

        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            tool = globals().get(tool_name)
            result = tool(**arguments) if tool else {}
            results.append(
                {
                    "role": "tool",
                    "content": json.dumps(result),
                    "tool_call_id": tool_call.id,
                }
            )
        return results

    def chat(self, message, tools):
        """Answer a Gradio chat message using the local LLM and available tools."""

        done = False
        response_message = None

        while not done:
            response = self.run_prompt_with_tools(messages, tools)
            response_message = self.get_response_message(response)
            finish_reason = self.get_finish_reason(response)

            if finish_reason == "tool_calls":
                tool_calls = getattr(response_message, "tool_calls", [])
                results = self.handle_tool_calls(tool_calls)
                messages.append(self.serialize_assistant_message(response_message))
                messages.extend(results)
            else:
                done = True
        return response_message.content or ""
