"""Commands for validating configuration and using the AOLAB v1 service."""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ValidationError

from agent_optimizer_lab.runtime.gateway import RuntimeRequest
from agent_optimizer_lab.runtime.ledger import RuntimeAuthorization
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    ProjectDefinition,
    StrategyDefinition,
    TaskDefinition,
)
from agent_optimizer_lab.sdk import AOLAB, AOLABError, JobKind
from agent_optimizer_lab.service import workstation_cli
from agent_optimizer_lab.service.auth import ApiKeyError
from agent_optimizer_lab.service.backup import BackupError
from agent_optimizer_lab.service.jobs import JobSubmission
from agent_optimizer_lab.service.workstation import WorkstationError

_CONFIGURATIONS: dict[str, type[BaseModel]] = {
    "project": ProjectDefinition,
    "task": TaskDefinition,
    "strategy": StrategyDefinition,
    "authorization": RuntimeAuthorization,
    "request": RuntimeRequest,
    "job": JobSubmission,
}


def _load[T: BaseModel](schema: type[T], path: Path) -> T:
    return schema.model_validate_json(path.read_bytes())


def _pagination(
    parser: argparse.ArgumentParser, *, project_required: bool = True
) -> None:
    parser.add_argument("--project-id", required=project_required)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)


def _scope(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--project-version", type=int, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--task-version", type=int, required=True)
    parser.add_argument("--authorization-id")
    parser.add_argument("request_id")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aolab", description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("AOLAB_BASE_URL"))
    parser.add_argument("--timeout", type=float, default=30)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="check service health and readiness")
    workstation_cli.location(doctor)
    workstation_cli.commands(parser, commands)
    server = commands.add_parser("server", help="start the offline example service")
    server.add_argument("--state", type=Path, required=True)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8080)

    config = commands.add_parser("config").add_subparsers(dest="action", required=True)
    validate = config.add_parser("validate")
    validate.add_argument("kind", choices=tuple(_CONFIGURATIONS))
    validate.add_argument("path", type=Path)

    for name in ("project", "task", "strategy", "evidence", "authorization"):
        group = commands.add_parser(name).add_subparsers(dest="action", required=True)
        listing = group.add_parser("list")
        _pagination(listing, project_required=name != "project")
        if name in {"task", "strategy", "evidence"}:
            listing.add_argument("--project-version", type=int)
        if name != "evidence":
            group.add_parser("register").add_argument("path", type=Path)

    decision = commands.add_parser("decision").add_subparsers(
        dest="action", required=True
    )
    preview = decision.add_parser("preview")
    preview.add_argument("path", type=Path)
    preview.add_argument("--authorization-id")

    execution = commands.add_parser("execution").add_subparsers(
        dest="action", required=True
    )
    run = execution.add_parser("run")
    run.add_argument("path", type=Path)
    run.add_argument("--authorization-id")
    for action in ("status", "cancel"):
        _scope(execution.add_parser(action))

    for name in ("experiment", "optimizer"):
        group = commands.add_parser(name).add_subparsers(dest="action", required=True)
        _pagination(group.add_parser("list"))
        for action in ("plan", "run"):
            group.add_parser(action).add_argument("path", type=Path)
        for action in ("status", "cancel"):
            command = group.add_parser(action)
            command.add_argument("--project-id", required=True)
            command.add_argument("job_id")

    metrics = commands.add_parser("metrics")
    metrics.add_argument("--project-id", required=True)
    metrics.add_argument("--authorization-id")
    audit = commands.add_parser("audit")
    audit.add_argument("--project-id", required=True)
    audit.add_argument("--request-id")
    audit.add_argument("--limit", type=int, default=100)
    audit.add_argument("--after-sequence", type=int, default=0)
    return parser


def _job_kind(command: str) -> JobKind:
    return "experiment" if command == "experiment" else "optimization"


def _load_job(command: str, path: Path) -> JobSubmission:
    job = _load(JobSubmission, path)
    if job.kind != _job_kind(command):
        raise ValueError("job does not match the command")
    return job


def _render(value: BaseModel) -> None:
    print(value.model_dump_json(indent=2))


def _request_scope(args: argparse.Namespace) -> DeploymentScope:
    return DeploymentScope(
        project_id=args.project_id,
        project_version=args.project_version,
        task_id=args.task_id,
        task_version=args.task_version,
    )


def _dispatch(client: AOLAB, args: argparse.Namespace) -> BaseModel:
    command = args.command
    if command == "decision":
        return client.preview(
            _load(RuntimeRequest, args.path), authorization_id=args.authorization_id
        )
    if command == "execution":
        if args.action == "run":
            return client.execute(
                _load(RuntimeRequest, args.path), authorization_id=args.authorization_id
            )
        method = (
            client.execution_status
            if args.action == "status"
            else client.cancel_execution
        )
        return method(
            _request_scope(args),
            args.request_id,
            authorization_id=args.authorization_id,
        )
    if command in {"experiment", "optimizer"}:
        kind = _job_kind(command)
        if args.action == "run":
            return client.submit_job(_load_job(command, args.path))
        if args.action == "list":
            return client.list_jobs(
                kind, project_id=args.project_id, limit=args.limit, offset=args.offset
            )
        lookup = client.job_status if args.action == "status" else client.cancel_job
        return lookup(kind, args.project_id, args.job_id)
    if command == "metrics":
        return client.metrics(args.project_id, args.authorization_id)
    if command == "audit":
        return client.audit(
            args.project_id,
            request_id=args.request_id,
            limit=args.limit,
            after_sequence=args.after_sequence,
        )
    if args.action == "register":
        if command == "project":
            return client.register_project(_load(ProjectDefinition, args.path))
        if command == "task":
            return client.register_task(_load(TaskDefinition, args.path))
        if command == "strategy":
            return client.register_strategy(_load(StrategyDefinition, args.path))
        return client.register_authorization(_load(RuntimeAuthorization, args.path))
    if command == "project":
        return client.list_projects(
            project_id=args.project_id, limit=args.limit, offset=args.offset
        )
    if command == "task":
        return client.list_tasks(
            project_id=args.project_id,
            project_version=args.project_version,
            limit=args.limit,
            offset=args.offset,
        )
    if command == "strategy":
        return client.list_strategies(
            project_id=args.project_id,
            project_version=args.project_version,
            limit=args.limit,
            offset=args.offset,
        )
    if command == "evidence":
        return client.list_evidence(
            project_id=args.project_id,
            project_version=args.project_version,
            limit=args.limit,
            offset=args.offset,
        )
    return client.list_authorizations(
        project_id=args.project_id, limit=args.limit, offset=args.offset
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "server":
        from agent_optimizer_lab.service.example import main as serve

        return serve(
            [
                "--state",
                str(args.state),
                "serve",
                "--host",
                args.host,
                "--port",
                str(args.port),
            ]
        )

    try:
        local_doctor = args.command == "doctor" and (
            hasattr(args, "profile")
            or hasattr(args, "workspace")
            or ((Path.cwd() / ".aolab/workstation").is_dir() and args.base_url is None)
        )
        if args.command in workstation_cli.MANAGED or local_doctor:
            return workstation_cli.dispatch(args, parser)
        if args.command == "config":
            _load(_CONFIGURATIONS[args.kind], args.path)
            print('{"status": "valid"}')
        elif args.command in {"experiment", "optimizer"} and args.action == "plan":
            _render(_load_job(args.command, args.path))
        else:
            client = AOLAB(
                args.base_url or "http://127.0.0.1:8080",
                api_key=os.getenv("AOLAB_API_KEY"),
                timeout=args.timeout,
            )
            if args.command == "doctor":
                print(
                    json.dumps(
                        {
                            "health": client.health().status,
                            "readiness": client.ready().status,
                        }
                    )
                )
            else:
                _render(_dispatch(client, args))
    except AOLABError as exc:
        print(
            json.dumps(
                {
                    "code": exc.code,
                    "status_code": exc.status_code,
                    "request_id": exc.request_id,
                }
            ),
            file=sys.stderr,
        )
        return 2
    except (WorkstationError, BackupError, ApiKeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, ValidationError, ValueError):
        print('{"code": "invalid-configuration"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
