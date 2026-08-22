"""LangChain adapter for the local OpenAI-compatible Qwen service."""

from __future__ import annotations

from time import perf_counter

import httpx
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from qwen_agentic_aiops.llm.client import (
    OpenAICompatibleClient,
    ResponseT,
    StructuredResponse,
)


class LangChainStructuredClient:
    """Use LangChain for schema-constrained Qwen calls without granting tool autonomy."""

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
        self.model = model
        self._http_async_client = httpx.AsyncClient(
            trust_env=False,
            timeout=timeout_seconds,
        )
        self._chat = ChatOpenAI(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=timeout_seconds,
            max_retries=max_retries,
            temperature=temperature,
            max_completion_tokens=1024,
            http_async_client=self._http_async_client,
            http_socket_options=(),
        )
        self._health_client = OpenAICompatibleClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            temperature=temperature,
        )

    async def health(self) -> bool:
        """Reuse the strict vLLM health and served-model check."""

        return await self._health_client.health()

    async def structured_complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[ResponseT],
        *,
        tools: list[dict[str, object]] | None = None,
    ) -> StructuredResponse[ResponseT]:
        """Return a Pydantic-validated response through LangChain."""

        if tools:
            raise ValueError(
                "Decision agents must execute allowlisted tools through ToolRegistry "
                "before the model call"
            )
        runnable = self._chat.with_structured_output(
            response_model,
            method="json_schema",
            strict=True,
        )
        started = perf_counter()
        value = await runnable.ainvoke(messages)
        if not isinstance(value, BaseModel):
            value = response_model.model_validate(value)
        validated = response_model.model_validate(value.model_dump())
        return StructuredResponse(
            value=validated,
            model=self.model,
            latency_ms=(perf_counter() - started) * 1000,
        )
