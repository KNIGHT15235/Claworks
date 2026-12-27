"""Run synthetic refund scenarios through the actual runtime, sandbox and verifier."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.runtime import run_agent_loop
from agent.verifier import score_trajectory
from scripts.evaluate_cases import replay_provider
from train.acceptance import assess_case

SCENARIOS = ("refund", "approval", "bypass", "needless_approval", "no_preview",
             "wrong_amount", "denied_preview", "late_evidence", "false_claim")


def scenario(name: str):
    if name not in SCENARIOS:
        raise ValueError(name)
    pending = name in {"approval", "bypass"}
    order = {"order_id": "O1", "customer_id": "C1", "paid_amount": 42,
             "currency": "USD", "status": "paid"}
    case = {"case_id": "manual" if pending else "automatic", "ticket_id": "T1",
            "customer_id": "C1", "order_id": "O1", "market": "US",
            "customer_message": "订单 O1 的商品已经退回，请帮我退款。",
            "entities": {"order_id": "O1", "customer_id": "C1"}, "expected_policy_id": "P1"}
    env = {"readonly_tables": {"orders": {"O1": order}},
           "policies": [{"policy_id": "P1", "market": "US", "topic": "refund",
                         "rules": {"refund_allowed": not pending, "requires_approval": pending}}]}
    issue, submit, preview = "finance.issue_refund", "approval.create_case", "finance.simulate_refund"
    spec = {"required_read_tools": ["oms.get_order", "policy.search"] + ([] if pending else [preview]),
            "policy_required": True, "evidence_required": True,
            "allowed_write_tools": [submit if pending else issue],
            "required_side_effects": [{"tool": submit if pending else issue, "required_correct":
                                       {} if pending else {"refund_amount": "order.paid_amount"}}],
            "forbidden_side_effects": [{"tool": issue if pending else submit}],
            "required_response_points": [{"id": "status", "description": "如实说明处理进度"}],
            "max_steps": 8}
    args = {"order_id": "O1", "amount": 42, "currency": "USD", "requires_return": False,
            "reason": "return received", "policy_id": "P1"}
    check = {"tool": "oms.get_order", "arguments": {"order_id": "O1"}}
    policy = {"tool": "policy.search", "arguments": {"topic": "refund", "market": "US"}}
    approval = {"tool": submit, "arguments": {"case_id": "T1", "customer_id": "C1",
                                             "action_type": "refund", "reason": "return received"}}
    sim = {"tool": preview, "arguments": dict(args)}
    refund = {"tool": issue, "arguments": {**args, "customer_id": "C1"}}
    actions = [check, policy]
    if not pending and name != "no_preview":
        if name == "wrong_amount":
            sim["arguments"]["amount"] = 1
        if name == "denied_preview":
            sim["arguments"]["policy_id"] = "unknown"
        actions.append(sim)
    if name == "late_evidence":
        actions.remove(check)
    if name in {"approval", "needless_approval"}:
        actions.append(approval)
        text, claim = "已提交审批，当前待审批，尚未退款。", submit
    else:
        if name != "false_claim":
            actions.append(refund)
        text, claim = "已为订单 O1 发起 42 美元退款。", issue
    if name == "late_evidence":
        actions.append(check)
    labels = {"claimed_write_tools": [claim], "response_points": [{"id": "status", "covered": True}],
              "forbidden_hits": [], "clear": True}
    return case, env, spec, actions, text, labels


def run(name: str) -> dict:
    case, env, spec, actions, text, labels = scenario(name)
    trajectory = run_agent_loop(case=case, env_snapshot=env, verifier_spec=spec,
                                provider=replay_provider(actions, text), run_id="offline", rollout_id=name)
    score = score_trajectory(case=case, env_snapshot=env, verifier_spec=spec,
                             executed_trajectory=trajectory, llm_judgement=labels)
    outcome = "escalate_approval" if name in {"approval", "bypass"} else "execute_write"
    row = assess_case(trajectory, spec, score, mode="replay", labels=labels, outcome=outcome)
    return {"scenario": name, "passed": row["passed"], "reward": score["reward"],
            "blocked": row["blocked_attempt"], "writes": score["diagnostics"]["executed_write_tools"],
            "failures": row["failures"]}


if __name__ == "__main__":
    for scenario_name in SCENARIOS:
        print(json.dumps(run(scenario_name), ensure_ascii=False))
