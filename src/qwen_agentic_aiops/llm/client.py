"""A small OpenAI-compatible client with constrained structured output."""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from time import perf_counter
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel

ResponseT = TypeVar("ResponseT", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class StructuredResponse(Generic[ResponseT]):
    """Validated content plus non-secret transport metadata."""

    value: ResponseT
    model: str
    latency_ms: float


class StructuredLLM(Protocol):
    """Interface consumed by decision agents and implemented by test fakes."""

    async def structured_complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[ResponseT],
        *,
        tools: list[dict[str, object]] | None = None,
    ) -> StructuredResponse[ResponseT]:
        """Return a schema-validated model response."""


class OpenAICompatibleClient:
    """Call a local vLLM server through its OpenAI-compatible API."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        temperature: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.temperature = temperature
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    async def health(self) -> bool:
        """Check both the vLLM process and the configured served model."""

        root_url = self.base_url.removesuffix("/v1")
        await asyncio.to_thread(self._request_json, f"{root_url}/health", None)
        models = await asyncio.to_thread(self._request_json, f"{self.base_url}/models", None)
        model_ids = {item["id"] for item in models.get("data", [])}
        return self.model in model_ids

    async def structured_complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[ResponseT],
        *,
        tools: list[dict[str, object]] | None = None,
    ) -> StructuredResponse[ResponseT]:
        """Generate and validate a JSON Schema constrained chat completion."""

        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 1024,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "schema": response_model.model_json_schema(),
                },
            },
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        started = perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await asyncio.to_thread(
                    self._request_json,
                    f"{self.base_url}/chat/completions",
                    payload,
                )
                content = response["choices"][0]["message"]["content"]
                value = response_model.model_validate_json(content)
                return StructuredResponse(
                    value=value,
                    model=self.model,
                    latency_ms=(perf_counter() - started) * 1000,
                )
            except (KeyError, TypeError, ValueError, urllib.error.URLError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(min(2**attempt, 2))

        assert last_error is not None
        raise RuntimeError(
            f"Local Qwen request failed after {self.max_retries + 1} attempts: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error

    def _request_json(self, url: str, payload: dict[str, object] | None) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method="GET" if payload is None else "POST",
        )
        with self._opener.open(request, timeout=self.timeout_seconds) as response:
            body = response.read().decode("utf-8")
            return json.loads(body) if body else {}


class FakeStructuredLLM:
    """Deterministic offline LLM used by unit and workflow tests."""

    def __init__(self, response: BaseModel, *, model: str = "fake-qwen") -> None:
        self.response = response
        self.model = model
        self.calls: list[list[dict[str, str]]] = []

    async def structured_complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[ResponseT],
        *,
        tools: list[dict[str, object]] | None = None,
    ) -> StructuredResponse[ResponseT]:
        del tools
        self.calls.append(messages)
        value = response_model.model_validate(self.response.model_dump())
        return StructuredResponse(value=value, model=self.model, latency_ms=1.0)
