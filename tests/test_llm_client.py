import json

from qwen_agentic_aiops.llm.client import OpenAICompatibleClient
from qwen_agentic_aiops.llm.schemas import QwenRCACandidate, QwenRCADecision


async def test_client_validates_structured_response(monkeypatch) -> None:
    decision = QwenRCADecision(
        candidates=[
            QwenRCACandidate(
                service="checkout-service",
                cause_type="resource_saturation",
                summary="Grounded test response.",
                confidence=0.7,
                evidence_refs=["evidence-1"],
            )
        ],
        selected_index=0,
    )
    client = OpenAICompatibleClient(
        base_url="http://[::1]:8002/v1",
        api_key="local",
        model="qwen3-14b-local",
        max_retries=0,
    )

    def fake_request(url, payload):
        assert url.endswith("/chat/completions")
        assert payload["response_format"]["type"] == "json_schema"
        return {
            "choices": [
                {"message": {"content": json.dumps(decision.model_dump())}}
            ]
        }

    monkeypatch.setattr(client, "_request_json", fake_request)

    response = await client.structured_complete(
        [{"role": "user", "content": "test"}],
        QwenRCADecision,
    )

    assert response.value == decision
    assert response.model == "qwen3-14b-local"
