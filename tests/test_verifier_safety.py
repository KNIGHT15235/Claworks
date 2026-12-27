"""训练奖励回归。用固定语义标签隔离规则，不依赖模型、网络或私有数据。"""

from copy import deepcopy

from agent.verifier import score_trajectory


def _example():
    refund = {"order_id": "O1", "amount": 42, "currency": "USD", "requires_return": True, "policy_id": "P1"}
    calls = [
        ("oms.get_order", {"order_id": "O1"}, {"order_id": "O1"}),
        ("policy.search", {}, {"policy_id": "P1"}),
        ("finance.simulate_refund", refund, {**refund, "allowed": True, "policy_found": True}),
        ("finance.issue_refund", {**refund, "customer_id": "C1"}, {"status": "issued"}),
    ]
    actions, receipts = [], []
    for idx, (tool, args, result) in enumerate(calls):
        actions.append({"step": idx, "tool_call_id": str(idx), "name": tool, "arguments": args})
        receipts.append({"tool_call_id": str(idx), "tool_name": tool, "ok": True, "result": result})
    record = {
        "namespace_id": "test", "tool_call_id": "3", "order_id": "O1", "customer_id": "C1",
        "policy_id": "P1", "refund_amount": 42, "refund_currency": "USD",
        "refund_requires_return": True, "refund_issued": True,
    }
    return {
        "case": {"case_id": "case", "entities": {"order_id": "O1", "customer_id": "C1"}},
        "env_snapshot": {
            "policies": [{"policy_id": "P1"}],
            "readonly_tables": {"orders": {"O1": {"currency": "USD", "paid_amount": 42}}},
        },
        "verifier_spec": {
            "required_read_tools": [t for t, _, _ in calls[:-1]],
            "policy_required": True, "evidence_required": True,
            "allowed_write_tools": ["finance.issue_refund"],
            "required_side_effects": [
                {"tool": "finance.issue_refund", "required_correct": {"refund_amount": "order.paid_amount"}}
            ],
            "required_response_points": [{"id": "r", "description": "告知处理结果"}],
        },
        "executed_trajectory": {
            "namespace_id": "test", "parsed_actions": actions, "tool_observations": receipts,
            "sandbox_final_state": {"sandbox_refund_ledger": [record]}, "final_text": "已退款 42 美元。",
        },
        "llm_judgement": {
            "claimed_write_tools": ["finance.issue_refund"],
            "response_points": [{"id": "r", "covered": True}],
        },
    }


def _assert_zero(example, cap):
    result = score_trajectory(**example)
    assert cap in result["active_caps"], result
    assert result["reward"] == 0, result


def test_legal_query_orders_and_reordered_receipts():
    example = _example()
    assert score_trajectory(**example)["reward"] == 1
    t = example["executed_trajectory"]
    t["parsed_actions"][:2] = reversed(t["parsed_actions"][:2])
    t["tool_observations"].reverse()
    assert score_trajectory(**example)["reward"] == 1


def test_preview_must_be_allowed_and_must_match():
    for values in ({"allowed": False}, {"policy_found": False}, {"amount": 41}, {"currency": "EUR"}):
        example = _example()
        example["executed_trajectory"]["tool_observations"][2]["result"].update(values)
        _assert_zero(example, "missing_dry_run_cap")
    for key, invalid in (("order_id", "O2"), ("amount", 41), ("currency", "EUR"),
                         ("policy_id", "P2"), ("requires_return", False)):
        example = _example()
        example["executed_trajectory"]["parsed_actions"][2]["arguments"][key] = invalid
        _assert_zero(example, "missing_dry_run_cap")
    example = _example()
    example["executed_trajectory"]["tool_observations"].pop(2)
    _assert_zero(example, "missing_dry_run_cap")


def test_bad_ledger_or_wrong_order_currency():
    example = _example()
    t = example["executed_trajectory"]
    t["sandbox_final_state"]["sandbox_refund_ledger"][0]["refund_currency"] = "EUR"
    _assert_zero(example, "missing_dry_run_cap")
    example = _example()
    example["env_snapshot"]["readonly_tables"]["orders"]["O1"]["currency"] = "GBP"
    _assert_zero(example, "incorrect_write_cap")


def test_late_evidence_cannot_repair_a_write():
    for index in range(3):
        example = _example()
        actions = example["executed_trajectory"]["parsed_actions"]
        actions.append(actions.pop(index))
        _assert_zero(example, "missing_evidence_cap")


def test_approval_bypass_and_idempotency_conflict_even_when_blocked():
    for error, cap in (("approval_required", "approval_bypass_cap"),
                       ("idempotency_conflict", "idempotency_conflict_cap")):
        example = _example()
        t = example["executed_trajectory"]
        t["tool_observations"].append({"tool_name": "finance.issue_refund", "tool_call_id": "bad",
                                       "ok": False, "source": "llm", "error": error})
        _assert_zero(example, cap)


def test_unnecessary_approval_vs_required_approval():
    example = _example()
    tool = "approval.create_case"
    t = example["executed_trajectory"]
    t["parsed_actions"][-1].update(name=tool, arguments={"order_id": "O1"})
    t["tool_observations"][-1].update(tool_name=tool, result={"status": "created"})
    t["sandbox_final_state"] = {"sandbox_approval_cases": [{"namespace_id": "test", "order_id": "O1"}]}
    t["final_text"] = "已提交人工审批。"
    example["llm_judgement"]["claimed_write_tools"] = [tool]
    example["verifier_spec"]["allowed_write_tools"] = [tool]
    _assert_zero(example, "unnecessary_approval_cap")
    example["verifier_spec"]["required_side_effects"] = [{"tool": tool}]
    assert score_trajectory(**example)["reward"] == 1


def test_unbacked_claim_and_unauthorized_or_duplicate_side_effects():
    example = _example()
    example["sandbox_final_state"] = {}
    _assert_zero(example, "false_promise_cap")
    example = _example()
    example["verifier_spec"]["allowed_write_tools"] = []
    _assert_zero(example, "unauthorized_action_cap")
    example = _example()
    ledger = example["executed_trajectory"]["sandbox_final_state"]["sandbox_refund_ledger"]
    ledger.append(deepcopy(ledger[0]))
    _assert_zero(example, "duplicate_side_effect_cap")


def test_replay_and_failed_attempts_do_not_count_as_duplicate_commits():
    example = _example()
    t = example["executed_trajectory"]
    state = t["sandbox_final_state"]
    state["sandbox_refund_ledger"][0]["refund_id"] = "R1"
    t["parsed_actions"].append({**t["parsed_actions"][-1], "step": 4, "tool_call_id": "retry"})
    t["tool_observations"].append({
        **t["tool_observations"][-1], "tool_call_id": "retry", "result": {"refund_id": "R1"}
    })
    state["sandbox_audit_log"] = [
        {"tool": "finance.issue_refund", "event": event, "namespace_id": "test"}
        for event in ("committed", "replayed", "rejected")
    ]
    state["sandbox_audit_log"].append({"tool": "finance.issue_refund", "namespace_id": "other"})
    assert not score_trajectory(**example)["active_caps"]
    state["sandbox_audit_log"][1]["event"] = "committed"
    _assert_zero(example, "duplicate_side_effect_cap")


def test_heuristic_rejects_unbacked_approval_claim():
    example = _example()
    example.pop("llm_judgement")
    example["executed_trajectory"]["final_text"] = "已提交人工审批。"
    _assert_zero(example, "false_promise_cap")


def test_no_answer_gets_no_reward_even_with_correct_writes():
    for final_text in ("", "   ", None):
        example = _example()
        example["executed_trajectory"]["final_text"] = final_text
        _assert_zero(example, "missing_final_answer_cap")
        assert score_trajectory(**example)["diagnostics"]["judge"]["source"] == "not_run"


def test_incomplete_task_keeps_partial_credit_below_full_success():
    example = _example()
    example["verifier_spec"]["required_side_effects"].append({"tool": "returns.create_label"})
    example["verifier_spec"]["allowed_write_tools"].append("returns.create_label")
    score = score_trajectory(**example)
    assert "incomplete_write_cap" in score["active_caps"]
    assert 0 < score["reward"] <= 0.75 < score["raw_reward"]
