from qwen_agentic_aiops.models.pipeline import GateStatus, classify_gate


def test_gate_never_sends_normal_or_unaligned_case_to_rca() -> None:
    references = {105: 1651721971}
    assert (
        classify_gate(
            detected=False,
            case_id=105,
            case_timestamp=1651721971,
            replay_references=references,
        )
        == GateStatus.NOT_TRIGGERED
    )
    assert (
        classify_gate(
            detected=True,
            case_id=None,
            case_timestamp=None,
            replay_references=references,
        )
        == GateStatus.TRIGGER_WITHOUT_CASE
    )
    assert (
        classify_gate(
            detected=True,
            case_id=105,
            case_timestamp=1,
            replay_references=references,
        )
        == GateStatus.UNSUPPORTED_RCA_CASE
    )
    assert (
        classify_gate(
            detected=True,
            case_id=105,
            case_timestamp=1651721971,
            replay_references=references,
        )
        == GateStatus.RCA_READY
    )
