"""Audited, label-isolated adapter for exported TGSphere anomaly artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict

from qwen_agentic_aiops.algorithms.contracts import (
    AlgorithmProvenance,
    AlgorithmStatus,
    AnomalyAlgorithmResult,
)


class TGSphereArtifactError(ValueError):
    """Raised when an exported artifact violates the runtime contract."""


class _Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str
    score: float
    detected: bool
    window_start: int
    window_end: int
    case_id: int | None = None
    case_timestamp: int | None = None


class _Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str
    algorithm: str
    algorithm_version: str
    dataset: str
    artifact_scope: str
    protocol_version: str
    split_seed: int
    random_seed: int
    threshold_source: str
    threshold_percentile: float
    run_config_sha256: str
    source_predictions_sha256: str
    predictions_sha256: str
    checkpoint_sha256: str
    split_manifest_sha256: str
    split_records_sha256: str
    prediction_count: int


class TGSphereArtifactBackend:
    """Read a fixed, label-free TGSphere anomaly export."""

    def __init__(self, artifact_dir: str | Path, *, allowed_root: str | Path) -> None:
        self.allowed_root = Path(allowed_root).resolve()
        self.artifact_dir = Path(artifact_dir).resolve()
        if not self.artifact_dir.is_relative_to(self.allowed_root):
            raise TGSphereArtifactError(
                "TGSphere artifact directory escapes the configured artifact root"
            )
        self.manifest_path = self.artifact_dir / "artifact_manifest.json"
        self.predictions_path = self.artifact_dir / "predictions.jsonl"
        self._predictions: dict[str, _Prediction] = {}
        self._manifest, self._provenance = self._load()

    @property
    def dataset(self) -> str:
        return self._manifest.dataset

    @property
    def protocol_version(self) -> str:
        return self._manifest.protocol_version

    @property
    def split_seed(self) -> int:
        return self._manifest.split_seed

    @property
    def random_seed(self) -> int:
        return self._manifest.random_seed

    def sample_ids(self) -> list[str]:
        return list(self._predictions)

    def predict(self, sample_id: str) -> AnomalyAlgorithmResult:
        started = perf_counter()
        try:
            item = self._predictions[sample_id]
        except KeyError as exc:
            raise TGSphereArtifactError(f"TGSphere sample is not present: {sample_id}") from exc
        return AnomalyAlgorithmResult(
            status=AlgorithmStatus.SUCCESS,
            algorithm="tgsphere",
            **item.model_dump(),
            provenance=self._provenance.model_copy(deep=True),
            runtime_ms=(perf_counter() - started) * 1000,
        )

    def _load(self) -> tuple[_Manifest, AlgorithmProvenance]:
        for path in (self.manifest_path, self.predictions_path):
            if not path.is_file():
                raise TGSphereArtifactError(
                    f"Required TGSphere artifact is missing: {path.name}"
                )
        try:
            manifest = _Manifest.model_validate_json(
                self.manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise TGSphereArtifactError(f"Cannot read artifact manifest: {exc}") from exc
        if manifest.schema_version != "tgsphere-anomaly-artifact/v1":
            raise TGSphereArtifactError(
                f"Unsupported TGSphere artifact schema: {manifest.schema_version}"
            )
        if manifest.algorithm != "tgsphere":
            raise TGSphereArtifactError("Artifact algorithm must be tgsphere")
        if self._sha256(self.predictions_path) != manifest.predictions_sha256:
            raise TGSphereArtifactError("TGSphere predictions hash mismatch")

        predictions: dict[str, _Prediction] = {}
        with self.predictions_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    if self._contains_forbidden_label(raw):
                        raise TGSphereArtifactError(
                            f"Evaluation label found in runtime artifact line {line_number}"
                        )
                    item = _Prediction.model_validate(raw)
                except (json.JSONDecodeError, ValueError) as exc:
                    if isinstance(exc, TGSphereArtifactError):
                        raise
                    raise TGSphereArtifactError(
                        f"Invalid prediction line {line_number}: {exc}"
                    ) from exc
                if item.sample_id in predictions:
                    raise TGSphereArtifactError(
                        f"Duplicate TGSphere sample_id: {item.sample_id}"
                    )
                if not math.isfinite(item.score):
                    raise TGSphereArtifactError(
                        f"Non-finite TGSphere score: {item.sample_id}"
                    )
                if item.window_end < item.window_start:
                    raise TGSphereArtifactError(
                        f"Invalid TGSphere window: {item.sample_id}"
                    )
                if (item.case_id is None) != (item.case_timestamp is None):
                    raise TGSphereArtifactError(
                        f"Incomplete TGSphere case identity: {item.sample_id}"
                    )
                predictions[item.sample_id] = item
        if len(predictions) != manifest.prediction_count:
            raise TGSphereArtifactError(
                "TGSphere prediction count does not match artifact manifest"
            )
        if not predictions:
            raise TGSphereArtifactError("TGSphere predictions artifact is empty")
        self._predictions = predictions
        provenance = AlgorithmProvenance(
            backend="tgsphere_prediction_artifact",
            algorithm_version=manifest.algorithm_version,
            dataset=manifest.dataset,
            artifact_scope=manifest.artifact_scope,
            run_config_sha256=manifest.run_config_sha256,
            predictions_sha256=manifest.predictions_sha256,
            checkpoint_sha256=manifest.checkpoint_sha256,
        )
        return manifest, provenance

    @classmethod
    def _contains_forbidden_label(cls, value: object) -> bool:
        if isinstance(value, dict):
            return any(
                key in {"label", "root", "culprit", "failure_type", "fault_type"}
                or cls._contains_forbidden_label(item)
                for key, item in value.items()
            )
        if isinstance(value, list):
            return any(cls._contains_forbidden_label(item) for item in value)
        return False

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
