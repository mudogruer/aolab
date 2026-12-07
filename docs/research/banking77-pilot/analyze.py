"""Pre-specified analysis of the BANKING77 pilot (standard library only).

Usage:
    python analyze.py EVIDENCE_DIR

EVIDENCE_DIR holds the AOLAB records exported for this pilot:
optimization-report.json, held-out-plan.json and held-out-report.json, plus
manifest.json from this folder. Prints results.json to standard output. The
methods are those of PROTOCOL.md section 10: Wilson intervals, the Newcombe
hybrid-score interval for a paired difference (1998, method 10), and an exact
McNemar test.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from decimal import Decimal
from pathlib import Path

Z = 1.959963984540054
ARM_FIELDS = (
    "quality",
    "reliability",
    "cost_usd",
    "latency_ms",
    "total_tokens",
    "input_tokens",
    "output_tokens",
)
VERDICT_FIELDS = (
    "outcome",
    "reasons",
    "improvements",
    "regressions",
    "ties",
    "quality_delta",
    "independence",
    "evidence",
)


def present(rows: dict[str, dict], key: str) -> list:
    return [row[key] for row in rows.values() if row.get(key) is not None]


def wilson(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    centre = p + Z * Z / (2 * n)
    margin = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    denominator = 1 + Z * Z / n
    return ((centre - margin) / denominator, (centre + margin) / denominator)


def newcombe_paired(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Difference candidate - baseline with its 95% interval.

    a: both correct; b: candidate only; c: baseline only; d: both wrong.
    """
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    product = (a + b) * (c + d) * (a + c) * (b + d)
    cross = a * d - b * c
    if product == 0:
        phi = 0.0
    else:
        adjusted = max(cross - n / 2, 0) if cross > 0 else cross
        phi = adjusted / math.sqrt(product)
    delta = p1 - p2
    lower = delta - math.sqrt(
        max((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0)
    )
    upper = delta + math.sqrt(
        max((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0)
    )
    return delta, max(lower, -1.0), min(upper, 1.0)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    rank = q * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def per_class(labels: dict[str, str], passed: dict[str, bool]) -> dict[str, str]:
    counts: dict[str, list[int]] = {}
    for case, label in labels.items():
        if case in passed:
            entry = counts.setdefault(label, [0, 0])
            entry[0] += int(passed[case])
            entry[1] += 1
    return {label: f"{hit}/{total}" for label, (hit, total) in sorted(counts.items())}


def main(folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    labels = {row["case_id"]: row["label"] for row in manifest["cases"]}
    optimization = json.loads(
        (folder / "optimization-report.json").read_text(encoding="utf-8")
    )
    result: dict[str, object] = {}

    def development(label: str, arm: dict) -> dict:
        passed = {row["case_id"]: row["passed"] is True for row in arm["case_results"]}
        return {
            "arm": label,
            "accuracy": f"{sum(passed.values())}/{len(passed)}",
            "accuracy_wilson_95": wilson(sum(passed.values()), len(passed)),
            "reliability": arm["reliability"],
            "per_class": per_class(labels, passed),
            "input_tokens": arm.get("input_tokens"),
            "output_tokens": arm.get("output_tokens"),
            "total_tokens": arm["total_tokens"],
            "cost_usd": arm["cost_usd"],
            "mean_latency_ms": arm["latency_ms"],
        }

    arms = [development("baseline", optimization["baseline"])]
    candidates = []
    for item in optimization["candidates"]:
        record = item["candidate"]
        entry = {
            "candidate_id": record["candidate_id"],
            "operation": record["operation"],
            "accepted": record["accepted"],
            "validation_reasons": record["validation_reasons"],
            "eligibility_reasons": item.get("eligibility_reasons"),
            "system_prompt_characters": len(record["provider"]["system_prompt"])
            if record.get("provider")
            else None,
        }
        if item.get("evaluation"):
            entry["development"] = development(
                record["candidate_id"], item["evaluation"]
            )
        candidates.append(entry)
    result["development"] = {
        "baseline": arms[0],
        "candidates": candidates,
        "recommendation": optimization["recommendation"],
        "recommended_candidate_id": optimization["recommended_candidate_id"],
        "stopping_reason": optimization["stopping_reason"],
        "usage": optimization["usage"],
    }

    report_path = folder / "held-out-report.json"
    if report_path.exists():
        plan = json.loads((folder / "held-out-plan.json").read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        attempts = {
            row["intent"]["request_id"]: (
                row["case_id"],
                "baseline"
                if row["strategy"]["strategy_id"] == "baseline"
                else "candidate",
            )
            for row in plan["attempts"]
        }
        observed: dict[str, dict[str, dict]] = {"baseline": {}, "candidate": {}}
        for row in report["observations"]:
            case, arm = attempts[row["request_id"]]
            observed[arm][case] = row
        summary: dict[str, object] = {}
        for arm, rows in observed.items():
            passed = {case: row.get("passed") is True for case, row in rows.items()}
            latency = present(rows, "latency_ms")
            tokens = present(rows, "total_tokens")
            costs = [Decimal(value) for value in present(rows, "cost_usd")]
            valid = sum(row.get("valid_output") is True for row in rows.values())
            summary[arm] = {
                "accuracy": f"{sum(passed.values())}/{len(passed)}",
                "accuracy_wilson_95": wilson(sum(passed.values()), len(passed)),
                "valid_outputs": f"{valid}/{len(rows)}",
                "reliability": report[arm]["reliability"],
                "per_class": per_class(labels, passed),
                "total_tokens": sum(tokens),
                "mean_total_tokens": statistics.fmean(tokens) if tokens else None,
                "cost_usd": str(sum(costs)),
                "mean_cost_usd": str(sum(costs) / len(costs)) if costs else None,
                "latency_ms_median": statistics.median(latency) if latency else None,
                "latency_ms_p95": percentile(latency, 0.95) if latency else None,
                "latency_ms_mean": statistics.fmean(latency) if latency else None,
                "arm_report": {key: report[arm].get(key) for key in ARM_FIELDS},
            }
        both = sorted(set(observed["baseline"]) & set(observed["candidate"]))
        cells = {"a": 0, "b": 0, "c": 0, "d": 0}
        for case in both:
            base = observed["baseline"][case].get("passed") is True
            cand = observed["candidate"][case].get("passed") is True
            cells["a" if base and cand else "b" if cand else "c" if base else "d"] += 1
        delta, lower, upper = newcombe_paired(**cells)
        summary["paired"] = {
            "pairs": len(both),
            "both_correct": cells["a"],
            "candidate_only_correct": cells["b"],
            "baseline_only_correct": cells["c"],
            "both_wrong": cells["d"],
            "difference": delta,
            "newcombe_95": (lower, upper),
            "mcnemar_exact_p": mcnemar_exact(cells["b"], cells["c"]),
            "non_inferiority_margin": -0.05,
            "non_inferior": lower > -0.05,
        }
        summary["aolab"] = {key: report[key] for key in VERDICT_FIELDS}
        result["held_out"] = summary
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
