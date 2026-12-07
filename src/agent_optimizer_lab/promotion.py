"""Host-side promotion evidence resolution using experiment memory and custody files."""

from collections.abc import Mapping
from pathlib import Path

from agent_optimizer_lab.control import CandidateReview
from agent_optimizer_lab.memory import (
    ExperimentMemory,
    ExperimentRecord,
    verify_artifacts,
)


class MemoryPromotionVerifier:
    """Verify the exact stored record and artifacts the owner can attest to."""

    def __init__(
        self,
        memory: ExperimentMemory,
        artifact_paths: Mapping[tuple[str, int], Mapping[str, Path]],
    ) -> None:
        self._memory = memory
        self._artifact_paths = {
            key: dict(paths) for key, paths in artifact_paths.items()
        }

    def verify(self, review: CandidateReview) -> bool:
        key = (review.evidence_experiment_id, review.evidence_version)
        found = self._memory.get(*key)
        if found is None:
            return False
        record = ExperimentRecord.model_validate(found)
        if (
            (record.experiment_id, record.version) != key
            or record.digest != review.evidence_sha256
            or record.source != "empirical"
            or record.outcome != "PASS"
            or record.owner_approval != "approved"
            or not record.metrics.evaluated
        ):
            return False

        scope = record.scope
        target = review.applicability
        if (
            record.strategy_id != review.strategy_id
            or record.strategy_version != review.strategy_version
            or record.evaluation_protocol_sha256 != review.evaluator_sha256
            or scope.configuration_sha256 != review.configuration_sha256
            or scope.scope != review.scope
            or scope.task_family != target.task_family
            or scope.dataset_id != target.dataset_id
            or scope.dataset_sha256 != target.dataset_sha256
            or scope.dataset_revision != target.dataset_revision
            or scope.provider_id != (target.model.provider_id if target.model else None)
            or scope.model_id != (target.model.model_id if target.model else None)
        ):
            return False

        verified = verify_artifacts(record, self._artifact_paths.get(key, {}))
        for artifact in record.artifacts:
            if (
                artifact.availability != "verified"
                or verified[artifact.artifact_id] != "verified"
                or (
                    artifact.role == "dataset"
                    and artifact.sha256 != scope.dataset_sha256
                )
                or (
                    artifact.role == "protocol"
                    and artifact.sha256 != record.evaluation_protocol_sha256
                )
            ):
                return False
        # Approved empirical records require a verified run reference at validation.
        return True
