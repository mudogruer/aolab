"""Framework-agnostic interface for an external agent harness.

``AgentAdapter`` is structural typing. A compatible object implements
``execute`` and does not inherit from this protocol. The protocol does not
validate arguments, check the returned case id, catch exceptions, isolate
execution, or authorize the caller.

``execute`` receives ``case_id`` and ``input_data`` only. It does not accept
a ``BenchmarkCase``. ``expected_output`` stays with the evaluator and is not
an argument.

The returned ``ExecutionResult.case_id`` must equal the requested ``case_id``.
``status="success"`` means the run finished. It is not an evaluation pass.

The future Benchmark Runner owns execution-boundary validation, case ID
verification, and exception handling. This module does not implement a runner,
a concrete provider, timeout, or retry.
"""

from typing import Protocol

from agent_optimizer_lab.contracts import ExecutionResult, JsonValue


class AgentAdapter(Protocol):
    """Synchronous call surface for one external agent execution.

    Concrete adapters are not required to inherit from this protocol.
    Satisfying the method shape is enough for type checkers. The protocol is
    not runtime validation, isolation, or authorization.
    """

    def execute(
        self,
        *,
        case_id: str,
        input_data: JsonValue,
    ) -> ExecutionResult:
        """Run one case and return its execution outcome.

        ``input_data`` is the only task payload. The returned ``case_id``
        must match the requested ``case_id``. This method body is not called
        on the protocol itself.
        """
        ...
