"""Versioned benchmark metadata and explicit, local byte verification."""

import hashlib
import os
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from agent_optimizer_lab.contracts import Count, RequiredText
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.datasets import quality
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel

type SourceKind = Literal["public", "synthetic"]
type Acquisition = Literal["local-verification", "bundled-fixture", "blocked"]
type Transmission = Literal["owner-authorization-required", "blocked", "fixture-only"]
type ArtifactStatus = Literal["verified", "unavailable", "mismatch"]
type VerificationStatus = ArtifactStatus | Literal["blocked"]


def _official_url(value: str | None) -> str | None:
    if value is None:
        return None
    parts = urlsplit(value)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("a benchmark source requires an HTTPS URL without credentials")
    return value


class DatasetArtifact(ResearchModel):
    """One independently pinned file from a versioned source."""

    artifact_id: PublicId
    filename: PublicId
    sha256: Digest
    size_bytes: Count | None = Field(default=None, gt=0)
    source_url: RequiredText | None = None

    @field_validator("source_url")
    @classmethod
    def _source(cls, value: str | None) -> str | None:
        return _official_url(value)


class BenchmarkManifest(ResearchModel):
    """Release identity, scoring protocol and independently reviewed rights."""

    dataset_id: PublicId
    version: PublicId
    revision: PublicId
    source_kind: SourceKind
    official_source: RequiredText | None = None
    task_family: PublicId
    license: RequiredText | None = None
    license_source: RequiredText | None = None
    content_restrictions: RequiredText
    attribution: RequiredText
    split_policy: RequiredText
    evaluator_id: PublicId
    contamination: RequiredText
    sampling: RequiredText
    acquisition: Acquisition
    transmission: Transmission
    acquisition_note: RequiredText | None = None
    artifacts: tuple[DatasetArtifact, ...] = ()

    @field_validator("official_source", "license_source")
    @classmethod
    def _source(cls, value: str | None) -> str | None:
        return _official_url(value)

    @model_validator(mode="after")
    def _policy(self) -> Self:
        if len({item.artifact_id for item in self.artifacts}) != len(self.artifacts):
            raise ValueError("benchmark artifact identities must be distinct")
        if self.source_kind == "public":
            if self.official_source is None:
                raise ValueError("a public benchmark requires its publisher source")
            if (
                self.acquisition == "bundled-fixture"
                or self.transmission == "fixture-only"
            ):
                raise ValueError(
                    "a public benchmark cannot be declared a synthetic fixture"
                )
            if self.acquisition != "blocked" and (
                self.license is None or self.license_source is None
            ):
                raise ValueError(
                    "public acquisition requires verified license metadata"
                )
        elif (
            self.acquisition != "bundled-fixture" or self.transmission != "fixture-only"
        ):
            raise ValueError("synthetic fixtures require a separate fixture identity")
        if self.acquisition == "blocked":
            if self.transmission != "blocked" or self.acquisition_note is None:
                raise ValueError(
                    "blocked acquisition requires a reason and bars transmission"
                )
        elif not self.artifacts:
            raise ValueError("local verification requires at least one artifact pin")
        return self

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class ArtifactVerification(ResearchModel):
    artifact_id: PublicId
    expected_sha256: Digest
    status: ArtifactStatus


class BenchmarkVerification(ResearchModel):
    """Report byte availability without exposing paths or parsing case contents."""

    dataset_id: PublicId
    version: PublicId
    manifest_sha256: Digest
    source_kind: SourceKind
    status: VerificationStatus
    artifacts: tuple[ArtifactVerification, ...] = ()


class BenchmarkRegistry:
    """Host-owned, versioned manifest registration with explicit local verification."""

    def __init__(self, manifests: Iterable[BenchmarkManifest] = ()) -> None:
        self._manifests: dict[tuple[str, str], BenchmarkManifest] = {}
        for manifest in manifests:
            self.register(manifest)

    def register(self, manifest: BenchmarkManifest) -> None:
        manifest = BenchmarkManifest.model_validate(manifest)
        key = (manifest.dataset_id, manifest.version)
        if key in self._manifests:
            raise ValueError("benchmark version is already registered")
        self._manifests[key] = manifest

    def get(self, dataset_id: str, version: str) -> BenchmarkManifest:
        manifest = self._manifests.get((dataset_id, version))
        if manifest is None:
            raise KeyError("benchmark version is not registered")
        return manifest

    def list(self) -> tuple[BenchmarkManifest, ...]:
        return tuple(self._manifests[key] for key in sorted(self._manifests))

    def verify(
        self, dataset_id: str, version: str, files: Mapping[str, Path]
    ) -> BenchmarkVerification:
        """Require matching raw bytes for every pin. This never fetches remote data."""
        manifest = self.get(dataset_id, version)
        artifacts: tuple[ArtifactVerification, ...] = ()
        status: VerificationStatus = "blocked"
        if manifest.acquisition != "blocked":
            if set(files) - {item.artifact_id for item in manifest.artifacts}:
                raise ValueError(
                    "local input includes an unregistered benchmark artifact"
                )
            artifacts = tuple(
                ArtifactVerification(
                    artifact_id=item.artifact_id,
                    expected_sha256=item.sha256,
                    status=_file_status(item, files.get(item.artifact_id)),
                )
                for item in manifest.artifacts
            )
            states = {item.status for item in artifacts}
            if "mismatch" in states:
                status = "mismatch"
            elif "unavailable" in states:
                status = "unavailable"
            else:
                status = "verified"
        return BenchmarkVerification(
            dataset_id=manifest.dataset_id,
            version=manifest.version,
            manifest_sha256=manifest.digest,
            source_kind=manifest.source_kind,
            status=status,
            artifacts=artifacts,
        )


def _file_status(artifact: DatasetArtifact, path: Path | None) -> ArtifactStatus:
    if path is None:
        return "unavailable"
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                return "unavailable"
            if (
                artifact.size_bytes is not None
                and artifact.size_bytes != before.st_size
            ):
                return "mismatch"
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            after = os.fstat(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        return "unavailable"
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        return "unavailable"
    return "verified" if digest == artifact.sha256 else "mismatch"


def default_benchmark_registry() -> BenchmarkRegistry:
    """Return source metadata and file pins without requiring a data checkout."""
    return BenchmarkRegistry(
        (_quality(), _longbench(), _gsm8k(), _hotpot(), _fixture())
    )


def _quality() -> BenchmarkManifest:
    return BenchmarkManifest(
        dataset_id="quality",
        version=quality.RELEASE,
        revision=quality.GITHUB_COMMIT,
        source_kind="public",
        official_source="https://github.com/nyu-mll/quality",
        task_family="long-context-qa",
        license="CC-BY-4.0",
        license_source=quality.DATASET_LICENSE_URL,
        content_restrictions=(
            "The dataset license is separate from rights in individual articles. "
            "Use only the separately reviewed HTML-stripped source subset."
        ),
        attribution=(
            "Cite Pang et al. and retain source author, publisher, article URL and "
            "license. Indicate HTML stripping for each sampled article."
        ),
        split_policy=(
            "Use publisher train for development and publisher dev for evaluation as "
            "specified by the H006 protocol. Publisher test labels are unavailable."
        ),
        evaluator_id="aolab-multiple-choice-exact-v1",
        contamination="Public passages and labels may have been seen in training.",
        sampling="Use the article-disjoint H006 selected subset and its frozen seed.",
        acquisition="local-verification",
        transmission="owner-authorization-required",
        acquisition_note="Use the pinned archive and its HTML-stripped files.",
        artifacts=(
            DatasetArtifact(
                artifact_id="publisher-archive",
                filename="QuALITY.v1.0.1.zip",
                sha256=quality.ZIP_SHA256,
                source_url=quality.ZIP_URL,
            ),
            DatasetArtifact(
                artifact_id="train",
                filename="QuALITY.v1.0.1.htmlstripped.train",
                sha256=quality.TRAIN_SHA256,
            ),
            DatasetArtifact(
                artifact_id="dev",
                filename="QuALITY.v1.0.1.htmlstripped.dev",
                sha256=quality.DEV_SHA256,
            ),
        ),
    )


def _longbench() -> BenchmarkManifest:
    # Frozen H006 intake in experiments/H006/provenance.json.
    revision = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
    source = "https://huggingface.co/datasets/zai-org/LongBench-v2"
    return BenchmarkManifest(
        dataset_id="longbench-v2",
        version="v2",
        revision=revision,
        source_kind="public",
        official_source=source,
        task_family="long-context-qa",
        license="Apache-2.0",
        license_source=f"{source}/blob/{revision}/README.md",
        content_restrictions=(
            "The publisher card does not enumerate rights in underlying documents, "
            "code, or dialogue. Provider transmission is blocked."
        ),
        attribution="Cite LongBench v2 and retain applicable source notices.",
        split_policy="Use disjoint AOLAB H006 development and evaluation IDs.",
        evaluator_id="aolab-multiple-choice-exact-v1",
        contamination="Training independence is unverified.",
        sampling="Use frozen H006 difficulty and length strata, quotas and seed.",
        acquisition="local-verification",
        transmission="blocked",
        acquisition_note="Use only the frozen intake revision for local verification.",
        artifacts=(
            DatasetArtifact(
                artifact_id="corpus",
                filename="data.json",
                sha256="15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2",
                size_bytes=465_490_535,
                source_url=f"{source}/resolve/{revision}/data.json",
            ),
        ),
    )


def _gsm8k() -> BenchmarkManifest:
    # The publisher's pinned Xet pointer pages publish these file SHA-256 values.
    revision = "740312add88f781978c0658806c59bc2815b9866"
    source = "https://huggingface.co/datasets/openai/gsm8k"
    return BenchmarkManifest(
        dataset_id="gsm8k",
        version="main-parquet-v1",
        revision=revision,
        source_kind="public",
        official_source=source,
        task_family="math-reasoning",
        license="MIT",
        license_source=f"{source}/blob/{revision}/README.md",
        content_restrictions=(
            "Use the original crowd-authored main configuration and retain the MIT "
            "copyright and permission notice with redistributed copies."
        ),
        attribution="Cite Cobbe et al. and retain the OpenAI license notice.",
        split_policy="Use publisher train for development and test for scoring.",
        evaluator_id="aolab-gsm8k-final-answer-v1",
        contamination="The public problems and solutions may occur in pretraining.",
        sampling="Freeze sampled row identities in separate publisher splits.",
        acquisition="local-verification",
        transmission="owner-authorization-required",
        acquisition_note="Use both main Parquet files from this revision.",
        artifacts=(
            DatasetArtifact(
                artifact_id="train",
                filename="train-00000-of-00001.parquet",
                sha256="ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
                source_url=f"{source}/resolve/{revision}/main/train-00000-of-00001.parquet",
            ),
            DatasetArtifact(
                artifact_id="test",
                filename="test-00000-of-00001.parquet",
                sha256="ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
                source_url=f"{source}/resolve/{revision}/main/test-00000-of-00001.parquet",
            ),
        ),
    )


def _hotpot() -> BenchmarkManifest:
    return BenchmarkManifest(
        dataset_id="hotpotqa-distractor",
        version="v1.1-candidate",
        revision="publisher-train-v1.1-dev-v1",
        source_kind="public",
        official_source="https://hotpotqa.github.io/",
        task_family="grounded-qa",
        license="CC-BY-SA-4.0",
        license_source="https://github.com/hotpotqa/hotpot#license",
        content_restrictions=(
            "The dataset and processed Wikipedia passages are distributed under "
            "CC BY-SA 4.0. Preserve attribution and assess share-alike obligations."
        ),
        attribution="Cite Yang et al. and retain Wikipedia source attribution.",
        split_policy="Proposed publisher train and distractor development splits.",
        evaluator_id="hotpotqa-answer-and-supporting-facts-proposed",
        contamination="Public questions, Wikipedia passages and answers are exposed.",
        sampling="Freeze disjoint study selections after pinning release files.",
        acquisition="blocked",
        transmission="blocked",
        acquisition_note="Release file hashes remain unverified.",
    )


def _fixture() -> BenchmarkManifest:
    return BenchmarkManifest(
        dataset_id="structured-extraction",
        version="v2-fixture",
        revision="aolab-v2",
        source_kind="synthetic",
        task_family="structured-extraction",
        content_restrictions="Fictional cases for offline workflow verification.",
        attribution="Agent Optimizer Lab authored fixture.",
        split_policy="Repository-authored development and evaluation fixture splits.",
        evaluator_id="aolab-exact-match-v1",
        contamination="Fixture outcomes provide engineering evidence only.",
        sampling="Use the versioned fixture ordering and IDs.",
        acquisition="bundled-fixture",
        transmission="fixture-only",
        artifacts=(
            DatasetArtifact(
                artifact_id="development",
                filename="dev.json",
                sha256="b5a4601ab62b20af0226c0b47a81461742b0f37441053c22d4febef5685cbbcc",
            ),
            DatasetArtifact(
                artifact_id="evaluation",
                filename="evaluation.json",
                sha256="3928a3b688b5c35cde46d12b06c59b1099fb8b7dea8aee634551fc7b777a3b1a",
            ),
        ),
    )
