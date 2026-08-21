import pytest
from pydantic import ValidationError

from qwen_agentic_aiops.api.main import DatasetIncidentRequest


def test_dataset_incident_contract_rejects_evaluation_labels() -> None:
    payload = {
        "observation": {
            "service": "checkout-service",
            "metric": "cpu_usage",
            "value": 92,
            "threshold": 70,
        },
        "dataset_context": {
            "dataset": "D1_raw_chain",
            "case_id": 105,
            "case_timestamp": 1651721971,
            "label_nodes": ["node-1"],
        },
    }

    with pytest.raises(ValidationError, match="label_nodes"):
        DatasetIncidentRequest.model_validate(payload)
