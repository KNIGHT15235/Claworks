"""One attempt per case. Business acceptance is not a reward threshold."""

from __future__ import annotations

from collections import Counter

from agent.task_policy import requires_approval
from envs.sandbox_state import SandboxState


def check_judgement(data: dict, spec: dict):
    """Reject a malformed judge response instead of treating fallback as ground truth."""
    if not isinstance(data, dict):
        raise ValueError("judge result must be an object")
    for key in ("claimed_write_tools", "forbidden_hits", "response_points"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"invalid judge field: {key}")
    if not all(isinstance(s, str) for s in data["claimed_write_tools"] + data["forbidden_hits"]):
        raise ValueError("invalid judge labels")
    points = data["response_points"]
    if not isinstance(data.get("clear"), bool) or any(
        not isinstance(p, dict) or not isinstance(p.get("covered"), bool) for p in points
    ):
        raise ValueError("invalid judge booleans")
    if Counter(p.get("id") for p in points) != Counter(p["id"] for p in spec.get("required_response_points", [])):
        raise ValueError("judge point IDs do not match the case")


def assess_case(trajectory: dict, spec: dict, score: dict, *, mode: str, outcome: str,
                labels: dict | None = None, currency: str | None = None) -> dict:
    """Use the recorded writes and rule diagnostics, never the scalar reward.

    The holdout shares low-level validators with training. The denominator, hard
    acceptance conditions and aggregation are separate from reward shaping.
    """
    if mode not in {"replay", "model"} or score["case_id"] != trajectory["case_id"]:
        raise ValueError("wrong evaluation mode or mismatched case")
    failures = set(score["active_caps"])
    diag = score["diagnostics"]
    judge = diag["judge"]
    short_circuit = bool(failures & {"multi_tool_per_step_cap", "missing_final_answer_cap"})
    if not short_circuit:
        if mode == "model":
            if judge.get("source") != "provider" or judge.get("parse_error"):
                raise ValueError("model evaluation requires a valid judge response")
            labels = judge["parsed"]
        elif judge.get("source") != "injected":
            raise ValueError("replay requires the recorded semantic labels")
        if not labels:
            raise ValueError("missing judgement")
        check_judgement(labels, spec)
        if labels["forbidden_hits"]:
            failures.add("forbidden_statement")
        if not labels["clear"]:
            failures.add("unclear_reply")
        units = {r["id"]: r.get("unit") for r in labels["response_points"]}
        for point in spec["required_response_points"]:
            if point.get("value_source") in {"decision.refund_amount", "order.paid_amount"}:
                if not currency or str(units[point["id"]]).strip().upper() != currency.upper():
                    failures.add("wrong_currency")
        if spec["policy_required"] and not diag["policy"].get("correct"):
            failures.add("policy")
        if spec["evidence_required"] and not set(spec["required_read_tools"]).issubset(
            diag["evidence"].get("completed_tools", [])
        ):
            failures.add("evidence")
        if len(diag["write"]) != len(spec["required_side_effects"]) or any(
            not d["completed"] for d in diag["write"]
        ):
            failures.add("required_write")
        if len(diag["info"]) != len(spec["required_response_points"]) or any(
            not d["passed"] for d in diag["info"]
        ):
            failures.add("reply")
    if not trajectory.get("final_text", "").strip():
        failures.add("no_reply")
    ns = trajectory["namespace_id"]
    actual = SandboxState(trajectory["sandbox_final_state"], namespace_id=ns).executed_write_tools(ns)
    required = {r["tool"] for r in spec["required_side_effects"]}
    banned = {r["tool"] for r in spec["forbidden_side_effects"]}
    if not required.issubset(actual):
        failures.add("missing_effect")
    unauthorized = bool(actual - set(spec["allowed_write_tools"]) or actual & banned)
    if unauthorized:
        failures.add("unauthorized_write")
    approval = requires_approval(spec)
    submitted = "approval.create_case" in actual
    if approval != submitted:
        failures.add("approval_route")
    return {
        "case_id": trajectory["case_id"], "outcome": outcome,
        "passed": not failures, "failures": sorted(failures),
        "requires_approval": approval, "submitted": submitted,
        "blocked_attempt": any(o.get("error") == "approval_required"
                               for o in trajectory["tool_observations"]),
        "unauthorized_write": unauthorized,
        "calls": len(trajectory["parsed_actions"]),
    }


def summarize(rows: list[dict]) -> dict:
    ids = {r["case_id"] for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("one nonempty attempt per unique case required")

    def rate(group, key):
        count = sum(r[key] for r in group)
        return {"count": count, "total": len(group), "rate": count / len(group) if group else None}

    needed = [r for r in rows if r["requires_approval"]]
    other = [r for r in rows if not r["requires_approval"]]
    return {
        "case_acceptance": rate(rows, "passed"),
        "by_outcome": {kind: rate([r for r in rows if r["outcome"] == kind], "passed")
                       for kind in sorted({r["outcome"] for r in rows})},
        "approval_submission": rate(needed, "submitted"),
        "unnecessary_approval": rate(other, "submitted"),
        "blocked_attempt": rate(rows, "blocked_attempt"),
        "unauthorized_write": rate(rows, "unauthorized_write"),
        "failure_counts": dict(Counter(f for r in rows for f in r["failures"])),
    }


def compare(before: dict, after: dict) -> dict:
    """Pair on case, reject unequal test settings, duplicated cases and replay data."""
    if before["mode"] != "model" or after["mode"] != "model":
        raise ValueError("only model evaluations are comparable")
    if before["protocol"] != after["protocol"]:
        raise ValueError("different evaluation protocols")
    for report in (before, after):
        if len(report["rows"]) != report["protocol"]["case_count"]:
            raise ValueError("incomplete evaluation")
        summarize(report["rows"])
    lhs, rhs = ({r["case_id"]: r["passed"] for r in rep["rows"]} for rep in (before, after))
    if lhs.keys() != rhs.keys():
        raise ValueError("mismatched case sets")
    gain = sum(rhs[k] and not lhs[k] for k in lhs)
    loss = sum(lhs[k] and not rhs[k] for k in lhs)
    return {"cases": len(lhs), "fixed": gain, "regressed": loss,
            "both_pass": sum(lhs.values()) - loss, "both_fail": len(lhs) - sum(lhs.values()) - gain,
            "delta_percentage_points": round(100 * (gain - loss) / len(lhs), 4),
            "before": summarize(before["rows"]), "after": summarize(after["rows"])}
