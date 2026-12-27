"""Trusted simulator controls. Never render the hidden assertions in a prompt."""

from agent.policy_eval import evaluate_policy, find_policy


def requires_approval(spec: dict) -> bool:
    """The desired outcome of the task, used by the evaluator."""
    return any(item["tool"] == "approval.create_case" for item in spec.get("required_side_effects", []))


def hold_sensitive_writes(case: dict, env: dict, spec: dict | None) -> bool:
    """Check the trusted scenario's policy against the initial order, never a model-supplied ID.

    A task may still require clarification before it can be submitted for approval.
    A positive hold therefore does not imply that submitting a ticket earns credit.
    """
    if requires_approval(spec or {}) or case.get("metadata", {}).get("outcome_type") == "escalate_approval":
        return True
    entities = case.get("entities", {})
    selected = case.get("expected_policy_id") or entities.get("policy_id")
    policy = find_policy(env.get("policies", []), selected)
    if not policy:
        return False
    rule = policy.get("decision_rule") or policy.get("rules") or {}
    if rule.get("requires_approval") is True:
        return True
    if "approval_required_above_amount" not in rule:
        return False
    tables = env.get("readonly_tables", {})
    order = tables.get("orders", {}).get(entities.get("order_id") or case.get("order_id"))
    if not order or order.get("paid_amount") is None:
        return True
    customer = tables.get("customers", {}).get(order.get("customer_id") or case.get("customer_id"))
    decision = evaluate_policy({**policy, "decision_rule": rule}, order, customer)
    return decision.get("requires_approval") is not False
