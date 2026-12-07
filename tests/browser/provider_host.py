"""Loopback-only browser fixture. It has no route to a real provider."""

import argparse
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import sleep
from typing import Any

from agent_optimizer_lab.providers.catalog import ProviderKind
from agent_optimizer_lab.providers.http_transport import HttpMethod
from agent_optimizer_lab.providers.vault import CredentialVault, ProviderError
from agent_optimizer_lab.service.auth import ApiGrant
from agent_optimizer_lab.service.host import make_host, run_worker
from agent_optimizer_lab.service.provider_fixture import (
    configure_optimization,
    fixture_transport,
    optimization_reply,
    optimization_suite,
    seed_optimization_assets,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_provider_runtime import (  # noqa: E402
    configure_provider,
    configure_study,
    fixture_reply,
    study_suite,
)


def transport(
    provider: ProviderKind,
    method: HttpMethod,
    path: str,
    body: bytes | None,
    key: str,
    timeout: float,
) -> dict[str, Any]:
    assert key.startswith("fake-") and timeout > 0
    if method == "GET":
        assert body is None and path in {"/v1/models", "/v1beta/models"}
        if provider == "gemini":
            return {"models": [{"name": "models/sample-001"}]}
        return {"data": [{"id": "sample-001"}]}
    assert body is not None and b"expected_answer" not in body
    return fixture_reply(provider)


_refused_once: set[str] = set()


def journey_transport(
    provider: ProviderKind,
    method: HttpMethod,
    path: str,
    body: bytes | None,
    key: str,
    timeout: float,
) -> dict[str, Any]:
    """The shipped provider-fixture transport, plus one scripted discovery error.

    Discovery with a credential ending in ``-billing-once`` is refused once
    with HTTP 402, so the browser can show a classified provider error and a
    retry. Everything else is the transport the CLI provider-fixture profile
    ships, so the journey exercises the same catalogue and replies.
    """
    if method == "GET" and key.endswith("-billing-once") and key not in _refused_once:
        _refused_once.add(key)
        raise ProviderError(
            "provider-billing-rejected", status=402, detail="payment_required"
        )
    return fixture_transport(provider, method, path, body, key, timeout)


def seed_optimization(host: Any) -> None:
    """Fictional optimization project, held-out dataset and exact evaluator."""
    configure_optimization(host)
    seed_optimization_assets(host)


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--optimization", action="store_true")
    parser.add_argument("--journey", action="store_true")
    commands = parser.add_subparsers(dest="action", required=True)
    initialize = commands.add_parser("init")
    initialize.add_argument("--key-id", required=True)
    initialize.add_argument("--uat", action="store_true")
    initialize.add_argument("--key-ttl-seconds", type=int, default=1800)
    initialize.add_argument(
        "--role", required=True, choices=("owner", "operator", "research")
    )
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, required=True)
    serve.add_argument("--slow-discovery", action="store_true")
    worker = commands.add_parser("work")
    worker.add_argument("--slow-study", action="store_true")
    args = parser.parse_args()
    assert args.state.name == "fixture.sqlite3"
    assert args.state.parent.name.startswith("task071-browser-")

    def discovery_fixture(*request: Any) -> dict[str, Any]:
        if args.journey:
            return journey_transport(*request)
        if args.action == "serve" and args.slow_discovery:
            sleep(1.2)
        return transport(*request)

    def inference_fixture(*request: Any) -> dict[str, Any]:
        if args.action == "work" and getattr(args, "slow_study", False):
            sleep(2)
        if args.journey:
            return journey_transport(*request)
        if args.optimization and request[1] == "POST":
            assert request[3] is not None and b"expected_answer" not in request[3]
            return optimization_reply(request[3])
        return transport(*request)

    suite = study_suite()
    host = make_host(
        args.state,
        vault=CredentialVault(bytes(range(32))),
        discovery_transport=discovery_fixture,
        inference_transport=inference_fixture,
        suites=(suite, optimization_suite()) if args.optimization else (suite,),
        allow_research=True,
        fixture=True,
    )
    if args.action == "init":
        if not 1 <= args.key_ttl_seconds <= 1800:
            parser.error("fixture key lifetime must be 1 to 1800 seconds")
        if not args.journey and not host.registry.list_projects():
            grant = configure_study(host, suite, register_runtime_grant=not args.uat)
            if args.uat:
                host.ledger.register_authorization(
                    grant.model_copy(
                        update={
                            "expires_at": datetime.now(UTC) - timedelta(minutes=1),
                        }
                    )
                )
                project = host.registry.get_project("fixture-openai", 1)
                task = host.registry.get_task(suite.scope)
                assert project is not None and task is not None
                candidate = next(
                    row
                    for row in host.gateway.runtime_strategies(project, task)
                    if row.role == "candidate"
                )
                candidate_grant = grant.model_copy(
                    update={
                        "authorization_id": "candidate-only",
                        "bindings": (candidate.binding,),
                    }
                )
                host.gateway.validate_authorization_registration(candidate_grant)
                host.ledger.register_authorization(candidate_grant)
            configure_provider(host, "anthropic")
            configure_provider(host, "mistral")
            if args.optimization:
                seed_optimization(host)
        print(
            host.keys.issue(
                ApiGrant(
                    key_id=args.key_id,
                    role=args.role,
                    project_ids=() if args.role == "owner" else ("fixture-openai",),
                    expires_at=datetime.now(UTC)
                    + timedelta(seconds=args.key_ttl_seconds),
                )
            )
        )
    elif args.action == "serve":
        uvicorn.run(host.app(), host="127.0.0.1", port=args.port, access_log=False)
    else:
        run_worker(host.jobs, host.worker)


if __name__ == "__main__":
    main()
