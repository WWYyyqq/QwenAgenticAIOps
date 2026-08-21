"""Audited, label-isolated adapter for REACR V3 prediction artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from qwen_agentic_aiops.algorithms.contracts import (
    AlgorithmProvenance,
    AlgorithmStatus,
    RankedEntity,
    RCAAlgorithmResult,
)
from qwen_agentic_aiops.models.events import Evidence, EvidenceKind, IncidentState
from qwen_agentic_aiops.tools.registry import EvidenceTool


class REACRArtifactError(ValueError):
    """Raised when an artifact cannot support an auditable inference replay."""


def load_entity_mapping(path: str | Path) -> tuple[dict[str, str], str]:
    """Load a fixed native-entity mapping and return its content hash."""

    mapping_path = Path(path).resolve()
    try:
        raw = mapping_path.read_bytes()
        value = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise REACRArtifactError(f"Cannot read entity mapping: {exc}") from exc
    if not isinstance(value, dict) or not value:
        raise REACRArtifactError("Entity mapping must be a non-empty JSON object")
    mapping: dict[str, str] = {}
    for native, service in value.items():
        if not isinstance(native, str) or not native.strip():
            raise REACRArtifactError("Entity mapping contains an invalid native entity")
        if not isinstance(service, str) or not service.strip():
            raise REACRArtifactError(f"Entity mapping target is invalid for {native!r}")
        mapping[native] = service
    return mapping, hashlib.sha256(raw).hexdigest()


class _ArtifactCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: int
    case_timestamp: int
    rankings: list[RankedEntity]


class REACRArtifactBackend:
    """Read a fixed REACR prediction artifact without exposing evaluation labels."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        allowed_root: str | Path,
        algorithm_version: str = "3.0.0-reacr-rca",
        entity_mapping: dict[str, str] | None = None,
        entity_mapping_sha256: str | None = None,
    ) -> None:
        self.allowed_root = Path(allowed_root).resolve()
        self.run_dir = Path(run_dir).resolve()
        if not self.run_dir.is_relative_to(self.allowed_root):
            raise REACRArtifactError("REACR run directory escapes the configured artifact root")
        self.algorithm_version = algorithm_version
        self.entity_mapping = dict(entity_mapping or {})
        self.entity_mapping_sha256 = entity_mapping_sha256
        self.run_config_path = self.run_dir / "run_config.json"
        self.predictions_path = self.run_dir / "eval_predictions.csv"
        self.checkpoint_path = self.run_dir / "best_model.pt"
        self.final_eval_path = self.run_dir / "final_eval.json"
        self._cases: dict[int, _ArtifactCase] = {}
        self._provenance = self._load()

    def predict(self, *, case_id: int, case_timestamp: int, top_k: int = 5) -> RCAAlgorithmResult:
        """Return a label-free, timestamp-matched ranking for one case."""

        started = perf_counter()
        if not 1 <= top_k <= 100:
            raise REACRArtifactError("top_k must be between 1 and 100")
        try:
            case = self._cases[case_id]
        except KeyError as exc:
            raise REACRArtifactError(f"REACR case is not present: {case_id}") from exc
        if case.case_timestamp != case_timestamp:
            raise REACRArtifactError(
                "REACR case timestamp mismatch: "
                f"requested={case_timestamp}, artifact={case.case_timestamp}"
            )
        return RCAAlgorithmResult(
            status=AlgorithmStatus.SUCCESS,
            algorithm="reacr",
            case_id=case.case_id,
            case_timestamp=case.case_timestamp,
            rankings=[item.model_copy(deep=True) for item in case.rankings[:top_k]],
            provenance=self._provenance.model_copy(deep=True),
            runtime_ms=(perf_counter() - started) * 1000,
        )

    @property
    def dataset(self) -> str:
        """Return the fixed dataset declared by this artifact."""

        return self._provenance.dataset

    def case_references(self) -> list[tuple[int, int]]:
        """List case IDs and timestamps without exposing evaluation labels."""

        return [
            (case.case_id, case.case_timestamp)
            for case in sorted(self._cases.values(), key=lambda item: item.case_id)
        ]

    def _load(self) -> AlgorithmProvenance:
        for path in (
            self.run_config_path,
            self.predictions_path,
            self.checkpoint_path,
            self.final_eval_path,
        ):
            if not path.is_file():
                raise REACRArtifactError(f"Required REACR artifact is missing: {path.name}")

        config = self._read_json(self.run_config_path)
        self._read_json(self.final_eval_path)
        dataset = str(config.get("dataset") or "unknown")
        scope = self._artifact_scope(config)

        cases: dict[int, _ArtifactCase] = {}
        with self.predictions_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            top_fields = sorted(
                (field for field in fields if field.startswith("Top")),
                key=lambda value: int(value.removeprefix("Top")),
            )
            if not top_fields:
                raise REACRArtifactError("No TopN ranking columns found")
            if top_fields != [f"Top{index}" for index in range(1, len(top_fields) + 1)]:
                raise REACRArtifactError("TopN ranking columns are not contiguous")

            for row in reader:
                case_id = int(row["case_id"])
                if case_id in cases:
                    raise REACRArtifactError(f"Duplicate REACR case_id: {case_id}")
                rankings = [
                    self._parse_ranking(index, row[field])
                    for index, field in enumerate(top_fields, start=1)
                ]
                entities = [item.native_entity for item in rankings]
                if len(set(entities)) != len(entities):
                    raise REACRArtifactError(f"Duplicate ranked entity in case {case_id}")
                if any(
                    left.score < right.score
                    for left, right in zip(rankings, rankings[1:], strict=False)
                ):
                    raise REACRArtifactError(f"Scores are not descending in case {case_id}")
                cases[case_id] = _ArtifactCase(
                    case_id=case_id,
                    case_timestamp=int(row["case_timestamp"]),
                    rankings=rankings,
                )

        if not cases:
            raise REACRArtifactError("REACR predictions artifact is empty")
        self._cases = cases
        return AlgorithmProvenance(
            backend="reacr_v3_prediction_artifact",
            algorithm_version=self.algorithm_version,
            dataset=dataset,
            artifact_scope=scope,
            run_config_sha256=self._sha256(self.run_config_path),
            predictions_sha256=self._sha256(self.predictions_path),
            checkpoint_sha256=self._sha256(self.checkpoint_path),
            entity_mapping_sha256=self.entity_mapping_sha256,
        )

    def _parse_ranking(self, rank: int, value: str) -> RankedEntity:
        try:
            entity, raw_score = value.rsplit(":", 1)
            score = float(raw_score)
        except (AttributeError, ValueError) as exc:
            raise REACRArtifactError(f"Invalid REACR ranking cell: {value!r}") from exc
        if not entity or not math.isfinite(score):
            raise REACRArtifactError(f"Invalid REACR ranking cell: {value!r}")
        return RankedEntity(
            rank=rank,
            native_entity=entity,
            score=score,
            mapped_service=self.entity_mapping.get(entity),
        )

    @staticmethod
    def _artifact_scope(config: dict) -> str:
        limited_windows = int(config.get("max_train_windows", 0) or 0) > 0 or int(
            config.get("max_case_windows", 0) or 0
        ) > 0
        short_training = int(config.get("train_epochs", 0) or 0) < 20
        return "smoke" if limited_windows or short_training else "formal_candidate"

    @staticmethod
    def _read_json(path: Path) -> dict:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise REACRArtifactError(f"Cannot read {path.name}: {exc}") from exc
        if not isinstance(value, dict):
            raise REACRArtifactError(f"Expected a JSON object: {path.name}")
        return value

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


class REACRInput(BaseModel):
    """Arguments allowed for a fixed REACR artifact backend."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(min_length=1)
    case_id: int
    case_timestamp: int
    top_k: int = Field(default=5, ge=1, le=100)


class REACRTool(EvidenceTool):
    """Expose one configured REACR backend as read-only algorithm evidence."""

    name = "run_reacr"
    description = "Read a timestamp-matched REACR V3 root-cause ranking."
    input_model = REACRInput

    def __init__(self, backend: REACRArtifactBackend) -> None:
        self._backend = backend

    async def run(self, arguments: REACRInput, state: IncidentState) -> list[Evidence]:
        if arguments.dataset != self._backend.dataset:
            raise REACRArtifactError(
                f"REACR dataset mismatch: requested={arguments.dataset!r}, "
                f"artifact={self._backend.dataset!r}"
            )
        result = self._backend.predict(
            case_id=arguments.case_id,
            case_timestamp=arguments.case_timestamp,
            top_k=arguments.top_k,
        )
        unmapped = [item.native_entity for item in result.rankings if not item.mapped_service]
        if unmapped:
            raise REACRArtifactError(
                "REACR rankings contain unmapped entities: " + ", ".join(unmapped)
            )
        selected = result.rankings[0]
        return [
            Evidence(
                kind=EvidenceKind.ALGORITHM,
                source="reacr",
                service=selected.mapped_service,
                summary=(
                    f"REACR ranked {selected.native_entity} first "
                    f"with raw score {selected.score:.6g}"
                ),
                observed_at=state.alert.occurred_at if state.alert else state.observation.timestamp,
                payload=result.model_dump(mode="json"),
            )
        ]
