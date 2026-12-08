"""Configured private runtime. The fixture service remains a separate entry point."""

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from agent_optimizer_lab.memory import SQLiteExperimentMemory
from agent_optimizer_lab.providers.catalog import RecordRef
from agent_optimizer_lab.providers.http_transport import (
    ProviderTransport,
    https_request,
)
from agent_optimizer_lab.providers.inference import (
    INPUT_CONTRACT,
    OBJECT_OUTPUT_CONTRACT,
    OUTPUT_CONTRACT,
    valid_input,
    valid_object_output,
    valid_output,
)
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import (
    CredentialIdentity,
    CredentialVault,
    ProviderError,
    parse_master_key,
)
from agent_optimizer_lab.runtime.gateway import RuntimeGateway
from agent_optimizer_lab.runtime.ledger import SQLiteExecutionLedger
from agent_optimizer_lab.runtime.registry import SQLiteRuntimeRegistry
from agent_optimizer_lab.service.auth import ApiGrant, ApiKeyError, SQLiteApiKeys
from agent_optimizer_lab.service.comparative import (
    COMPARATIVE_HANDLER,
    ComparativeEvaluations,
)
from agent_optimizer_lab.service.jobs import JobStore, JobWorker
from agent_optimizer_lab.service.jobs import run_worker as run_worker
from agent_optimizer_lab.service.provider_holdout import (
    HOLDOUT_HANDLER,
    HoldoutEvaluations,
)
from agent_optimizer_lab.service.provider_optimization import (
    OPTIMIZATION_HANDLER,
    EvidenceKind,
    ProviderOptimizations,
)
from agent_optimizer_lab.service.provider_studies import (
    STUDY_HANDLER,
    DevelopmentSuite,
    ProviderStudies,
)
from agent_optimizer_lab.service.research_playground import ResearchPlayground
from agent_optimizer_lab.service.workspace import WorkstationMode, WorkstationStatus

if TYPE_CHECKING:
    from fastapi import FastAPI


@dataclass(frozen=True)
class RuntimeHost:
    registry: SQLiteRuntimeRegistry
    ledger: SQLiteExecutionLedger
    memory: SQLiteExperimentMemory
    keys: SQLiteApiKeys
    jobs: JobStore
    gateway: RuntimeGateway
    worker: JobWorker
    providers: ProviderRegistry
    discovery_transport: ProviderTransport | None
    studies: ProviderStudies
    workstation: WorkstationStatus
    optimizations: ProviderOptimizations
    holdouts: HoldoutEvaluations
    playground: ResearchPlayground
    comparisons: ComparativeEvaluations

    def app(self) -> "FastAPI":
        from agent_optimizer_lab.service.api import create_app

        return create_app(
            registry=self.registry,
            ledger=self.ledger,
            memory=self.memory,
            keys=self.keys,
            jobs=self.jobs,
            gateway=self.gateway,
            allowed_jobs={},
            providers=self.providers,
            discovery_transport=self.discovery_transport,
            studies=self.studies,
            workstation=self.workstation,
            optimizations=self.optimizations,
            holdouts=self.holdouts,
            playground=self.playground,
            comparisons=self.comparisons,
        )


def make_host(
    path: Path,
    *,
    vault: CredentialVault,
    discovery_transport: ProviderTransport | None = None,
    inference_transport: ProviderTransport | None = None,
    suites: tuple[DevelopmentSuite, ...] = (),
    allow_research: bool = False,
    fixture: bool = False,
) -> RuntimeHost:
    if str(path) == ":memory:":
        raise ValueError("configured services require persistent storage")
    path.parent.mkdir(parents=True, exist_ok=True)
    registry = SQLiteRuntimeRegistry(path)
    ledger = SQLiteExecutionLedger(path)
    memory = SQLiteExperimentMemory(path)
    keys = SQLiteApiKeys(path)
    jobs = JobStore(path)
    providers = ProviderRegistry(path, vault)
    gateway = RuntimeGateway(
        registry=registry,
        ledger=ledger,
        memory=memory,
        adapters={},
        contracts={
            INPUT_CONTRACT: valid_input,
            OUTPUT_CONTRACT: valid_output,
            OBJECT_OUTPUT_CONTRACT: valid_object_output,
        },
        provider_registry=providers,
        provider_transport=inference_transport,
    )
    studies = ProviderStudies(
        providers,
        registry,
        gateway,
        jobs,
        ledger,
        suites,
        execution_enabled=allow_research and inference_transport is not None,
    )
    mode: WorkstationMode
    if https_request in (discovery_transport, inference_transport):
        if fixture:
            raise ValueError("fixture hosts require local provider transports")
        mode = "live"
    elif fixture:
        mode = "fixture"
    elif discovery_transport is None and inference_transport is None:
        mode = "offline"
    else:
        mode = "unknown"
    evidence: EvidenceKind = (
        "synthetic-fixture"
        if mode == "fixture"
        else "measured-provider"
        if mode == "live"
        else "unverified"
    )
    optimizations = ProviderOptimizations(
        providers,
        registry,
        gateway,
        jobs,
        ledger,
        studies,
        execution_enabled=allow_research and inference_transport is not None,
        evidence=evidence,
    )
    research_enabled = allow_research and inference_transport is not None
    holdouts = HoldoutEvaluations(
        providers,
        registry,
        gateway,
        jobs,
        ledger,
        optimizations,
        execution_enabled=research_enabled,
        evidence=evidence,
    )
    playground = ResearchPlayground(
        providers,
        registry,
        gateway,
        ledger,
        optimizations,
        execution_enabled=research_enabled,
        evidence=evidence,
    )
    comparisons = ComparativeEvaluations(
        providers,
        registry,
        gateway,
        jobs,
        ledger,
        studies,
        optimizations,
        enabled=research_enabled,
        evidence=evidence,
    )
    return RuntimeHost(
        registry,
        ledger,
        memory,
        keys,
        jobs,
        gateway,
        JobWorker(
            jobs,
            {
                STUDY_HANDLER: studies.run,
                OPTIMIZATION_HANDLER: optimizations.run,
                HOLDOUT_HANDLER: holdouts.run,
                COMPARATIVE_HANDLER: comparisons.run,
            },
            lease_seconds=3700,
            renewable={COMPARATIVE_HANDLER: 180},
        ),
        providers,
        discovery_transport,
        studies,
        WorkstationStatus(
            mode=mode,
            discovery_configured=discovery_transport is not None,
            inference_configured=inference_transport is not None,
        ),
        optimizations,
        holdouts,
        playground,
        comparisons,
    )


def _vault_from_file() -> CredentialVault:
    path = os.environ.get("AOLAB_VAULT_MASTER_KEY_FILE")
    if path is None:
        return CredentialVault()
    try:
        with Path(path).open(encoding="ascii") as stream:
            encoded = stream.read(256)
            if stream.read(1):
                raise ProviderError("invalid-vault-master-key")
    except (OSError, UnicodeError):
        raise ProviderError("vault-master-key-unreadable") from None
    return CredentialVault(parse_master_key(encoded))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--allow-model-discovery", action="store_true")
    parser.add_argument("--allow-provider-inference", action="store_true")
    parser.add_argument("--allow-provider-research", action="store_true")
    parser.add_argument("--synthetic-suite", action="append", type=Path, default=[])
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="issue a scoped AOLAB service bearer")
    init.add_argument("--key-id", required=True)
    init.add_argument(
        "--role", choices=("owner", "operator", "execute", "research"), default="owner"
    )
    init.add_argument("--project", action="append", default=[])
    init.add_argument("--runtime-authorization")
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=8000, type=int)
    commands.add_parser("work")
    recover = commands.add_parser("recover-credential")
    recover.add_argument("--connection-id", required=True)
    recover.add_argument("--connection-revision", required=True, type=int)
    recover.add_argument(
        "--confirm-reconciled-revocations", required=True, action="store_true"
    )
    args = parser.parse_args(argv)
    try:
        host = make_host(
            args.state,
            vault=_vault_from_file(),
            discovery_transport=https_request if args.allow_model_discovery else None,
            inference_transport=https_request
            if args.allow_provider_inference
            else None,
            suites=tuple(
                DevelopmentSuite.model_validate_json(path.read_bytes())
                for path in args.synthetic_suite
            ),
            allow_research=args.allow_provider_research,
        )
        if args.command == "serve":
            import uvicorn

            uvicorn.run(host.app(), host=args.host, port=args.port, access_log=False)
        elif args.command == "work":
            run_worker(host.jobs, host.worker)
        elif args.command == "recover-credential":
            definition = host.providers.connection(
                RecordRef(
                    identity=args.connection_id,
                    revision=args.connection_revision,
                )
            )
            host.providers.recover_credential(
                CredentialIdentity(
                    definition.ref.identity,
                    definition.provider,
                    definition.credential,
                )
            )
        else:
            print(
                host.keys.issue(
                    ApiGrant(
                        key_id=args.key_id,
                        role=args.role,
                        project_ids=tuple(args.project),
                        expires_at=datetime.now(UTC) + timedelta(days=7),
                        runtime_authorization_id=args.runtime_authorization,
                    )
                )
            )
    except (ApiKeyError, ProviderError) as exc:
        print(exc.code, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
