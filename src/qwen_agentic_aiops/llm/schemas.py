"""LLM-only response schemas; operational models live in models.events."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class QwenRCACandidate(BaseModel):
    """One Qwen-generated, evidence-grounded RCA hypothesis."""

    model_config = ConfigDict(extra="forbid")

    service: str = Field(min_length=1)
    cause_type: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_refs: list[str] = Field(
        min_length=1,
        description=(
            "Exact registered evidence IDs supporting this candidate; the selected "
            "candidate must include every runtime required_evidence_id"
        ),
    )


class QwenRCADecision(BaseModel):
    """Strict output contract for the Qwen RCA role."""

    model_config = ConfigDict(extra="forbid")

    candidates: list[QwenRCACandidate] = Field(min_length=1, max_length=5)
    selected_index: int = Field(ge=0)
    suggested_playbooks: list[str] = Field(default_factory=list, max_length=5)
    abstain: bool = False
    abstain_reason: str | None = None

    @model_validator(mode="after")
    def validate_selection(self) -> "QwenRCADecision":
        if self.selected_index >= len(self.candidates):
            raise ValueError("selected_index is outside candidates")
        if self.abstain and not self.abstain_reason:
            raise ValueError("abstain_reason is required when abstain is true")
        return self
