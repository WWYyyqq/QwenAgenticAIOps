from qwen_agentic_aiops.llm.langchain_client import LangChainStructuredClient
from qwen_agentic_aiops.llm.schemas import QwenRCACandidate, QwenRCADecision


class FakeStructuredRunnable:
    async def ainvoke(self, messages):
        assert messages[0]["role"] == "system"
        return QwenRCADecision(
            candidates=[
                QwenRCACandidate(
                    service="checkout-service",
                    cause_type="resource_saturation",
                    summary="Schema-valid test response.",
                    confidence=0.8,
                    evidence_refs=["evidence-1"],
                )
            ],
            selected_index=0,
        )


class FakeChatModel:
    def with_structured_output(self, schema, *, method, strict):
        assert schema is QwenRCADecision
        assert method == "json_schema"
        assert strict is True
        return FakeStructuredRunnable()


async def test_langchain_client_preserves_structured_llm_contract() -> None:
    client = LangChainStructuredClient(
        base_url="http://127.0.0.1:8002/v1",
        api_key="local",
        model="qwen3-14b-local",
    )
    client._chat = FakeChatModel()

    response = await client.structured_complete(
        [
            {"role": "system", "content": "Return JSON."},
            {"role": "user", "content": "Analyze."},
        ],
        QwenRCADecision,
    )

    assert response.model == "qwen3-14b-local"
    assert response.value.candidates[0].service == "checkout-service"
    assert client._http_async_client.trust_env is False
    await client._http_async_client.aclose()


async def test_langchain_client_does_not_bypass_tool_registry() -> None:
    client = LangChainStructuredClient(
        base_url="http://127.0.0.1:8002/v1",
        api_key="local",
        model="qwen3-14b-local",
    )

    try:
        await client.structured_complete(
            [{"role": "user", "content": "Call a tool."}],
            QwenRCADecision,
            tools=[{"type": "function", "function": {"name": "shell"}}],
        )
    except ValueError as exc:
        assert "ToolRegistry" in str(exc)
    else:
        raise AssertionError("LangChain client accepted unmediated model tools")
    await client._http_async_client.aclose()
