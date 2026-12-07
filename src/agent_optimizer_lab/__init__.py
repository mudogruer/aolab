"""Agent Optimizer Lab.

Public surface: the installed package version, the v0.1 evaluation data
contracts, the structural agent adapter, the structural evaluator, the
sequential benchmark runner, benchmark aggregation, and baseline/candidate
comparison. Provider adapters and optimization strategies are not part of
this export.
"""

from importlib.metadata import version

from agent_optimizer_lab.adapters import AgentAdapter
from agent_optimizer_lab.comparison import compare
from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    BenchmarkSummary,
    CaseRunResult,
    ComparisonReport,
    EvaluationResult,
    ExecutionResult,
    ExecutionTrace,
    MetricResult,
    TraceEvent,
)
from agent_optimizer_lab.evaluators import Evaluator, ExactMatchEvaluator
from agent_optimizer_lab.metrics import summarize
from agent_optimizer_lab.runner import BenchmarkRunner

__version__ = version("agent-optimizer-lab")

__all__ = [
    "AgentAdapter",
    "BenchmarkCase",
    "BenchmarkRunner",
    "BenchmarkSummary",
    "CaseRunResult",
    "ComparisonReport",
    "EvaluationResult",
    "Evaluator",
    "ExactMatchEvaluator",
    "ExecutionResult",
    "ExecutionTrace",
    "MetricResult",
    "TraceEvent",
    "__version__",
    "compare",
    "summarize",
]
