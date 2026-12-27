"""只用内存快照测试工具执行，不依赖模型或外部业务系统。"""

from copy import deepcopy

from envs.sandbox_state import SandboxState
from envs.toolfactory import ToolFactory


REFUND = {
    "order_id": "O", "customer_id": "C", "amount": 100, "currency": "USD",
    "requires_return": False, "reason": "damaged",
}


class Rollout:
    def __init__(self, name="A", *, initial=None, pending=False):
        self.env = {
            "readonly_tables": {
                "orders": {"O": {"customer_id": "C", "status": "paid", "paid_amount": 100, "currency": "USD"}},
                "returns": {"R": {"order_id": "O", "return_id": "R", "status": "received"}},
                "subscriptions": {"S": {"customer_id": "C", "status": "active"}},
                "invoices": {"I": {"order_id": "O", "vat_number": "old"}},
                "tracking": {"T": {"order_id": "O", "tracking_id": "T", "status": "in_transit"}},
            },
            "sandbox_initial": initial or {},
        }
        self.context = {
            "namespace_id": f"run:case:{name}", "run_id": "run", "case_id": "case",
            "rollout_id": name, "approval_required": pending,
        }
        self.sandbox = SandboxState.from_env_snapshot(self.env, self.context["namespace_id"])
        self.factory = ToolFactory()
        self.index = 0

    def call(self, name, args, **extra):
        self.index += 1
        return self.factory.execute(
            name, args, env_snapshot=self.env, sandbox=self.sandbox,
            context={**self.context, "tool_call_id": str(self.index), **extra},
        )

    def result(self, name, args, **extra):
        receipt = self.call(name, args, **extra)
        assert receipt["ok"], receipt
        return receipt["result"]


def test_order_state_and_history_survive_overwrite():
    r = Rollout()
    baseline = deepcopy(r.env)
    order = {"order_id": "O", "reason": "requested"}
    args = {**order, "changes": {"quantity": 2}}
    r.result("oms.modify_order", args)
    args["changes"]["quantity"] = 999
    r.result("oms.modify_order", {**order, "changes": {"address": "new"}})
    r.result("oms.cancel_order", order)
    detail = r.result("oms.get_order", {"order_id": "O"})
    assert detail["status"] == "cancelled" and detail["quantity"] == 2 and detail["address"] == "new"
    assert r.result("oms.list_orders", {"customer_id": "C"})["orders"][0]["status"] == "cancelled"
    assert r.call("oms.modify_order", args)["error"] == "already_cancelled"
    assert r.call("oms.cancel_order", order)["error"] == "already_cancelled"
    restored = SandboxState(r.sandbox.export(), r.context["namespace_id"])
    assert restored.executed_write_tools() == {"oms.cancel_order", "oms.modify_order"}
    assert len(restored.records_for_tool("oms.modify_order")) == 2
    assert len(restored.records_for_tool("oms.cancel_order")) == 1
    assert r.env == baseline


def test_order_changes_cannot_alter_financial_or_ownership_fields():
    r = Rollout()
    for key in ("paid_amount", "customer_id", "currency", "status"):
        response = r.call("oms.modify_order", {"order_id": "O", "changes": {key: "bad"}, "reason": "test"})
        assert response["error"] == "invalid_order_changes"
    assert not r.sandbox.executed_write_tools()


def test_refund_replay_conflict_and_audit():
    r = Rollout()
    first = r.result("finance.issue_refund", REFUND, tool_call_id="request")
    retry = r.result("finance.issue_refund", REFUND, tool_call_id="request")
    assert first == retry
    conflict = r.call("finance.issue_refund", {**REFUND, "amount": 20}, tool_call_id="request")
    assert conflict["error"] == "idempotency_conflict"
    assert r.call("finance.issue_refund", REFUND)["error"] == "refund_amount_exceeds_paid_amount"
    assert len(r.sandbox.records_for_tool("finance.issue_refund")) == 1
    assert [x["event"] for x in r.sandbox.state["sandbox_audit_log"]] == [
        "committed", "replayed", "rejected", "rejected",
    ]
    result = r.result("finance.get_refund_status", {"order_id": "O"})["refunds"][0]
    assert result["refund_id"] == first["refund_id"]
    assert not {"namespace_id", "tool_call_id", "idempotency_key", "verified_fact_key"} & result.keys()


def test_runtime_refund_key_survives_restore_and_new_call_id():
    r = Rollout()
    first = r.result("finance.issue_refund", REFUND, idempotency_key="logical")
    resumed = Rollout(initial=r.sandbox.export())
    second = resumed.result("finance.issue_refund", REFUND, idempotency_key="logical", tool_call_id="retry")
    assert first == second
    changed = {**REFUND, "policy_id": "different"}
    assert resumed.call("finance.issue_refund", changed, idempotency_key="logical")["error"] == "idempotency_conflict"
    assert len(resumed.sandbox.records_for_tool("finance.issue_refund")) == 1


def test_refund_checks_cumulative_balance_and_rejects_invalid_amounts():
    r = Rollout()
    r.env["readonly_tables"]["refunds"] = {"old": {"order_id": "O", "status": "issued", "amount": 50}}
    for invalid in (-1, 0, True, "1", float("inf"), float("nan")):
        assert r.call("finance.issue_refund", {**REFUND, "amount": invalid})["error"] == "invalid_refund_amount"
    for field in ("customer_id", "currency"):
        assert not r.call("finance.issue_refund", {**REFUND, field: "other"})["ok"]
    r.result("finance.issue_refund", {**REFUND, "amount": 49.90})
    assert r.call("finance.issue_refund", {**REFUND, "amount": 0.11})["error"] == "refund_amount_exceeds_paid_amount"
    r.result("finance.issue_refund", {**REFUND, "amount": 0.10})
    assert len(r.sandbox.records_for_tool("finance.issue_refund")) == 2


def test_cross_rollout_reads_writes_and_faults_are_isolated():
    a = Rollout()
    a.env["tool_faults"] = {"finance.issue_refund": {"mode": "transient_error", "fail_times": 1}}
    assert a.call("finance.issue_refund", REFUND)["source"] == "environment"
    a.result("finance.issue_refund", REFUND)
    a.result("oms.cancel_order", {"order_id": "O", "reason": "requested"})
    b = Rollout("B", initial=a.sandbox.export())
    b.factory = a.factory
    b.env["tool_faults"] = a.env["tool_faults"]
    assert b.result("oms.get_order", {"order_id": "O"})["status"] == "paid"
    assert b.call("finance.get_refund_status", {"order_id": "O"})["error"] == "refund_not_found"
    assert b.call("finance.issue_refund", REFUND, namespace_id=a.context["namespace_id"])["error"] == "namespace_mismatch"
    assert not b.sandbox.state["sandbox_audit_log"]
    assert b.call("finance.issue_refund", REFUND)["source"] == "environment"
    b.result("finance.issue_refund", REFUND)
    assert len(b.sandbox.records_for_tool("finance.issue_refund")) == 1


def test_pending_approval_never_commits_sensitive_writes():
    r = Rollout(pending=True)
    assert r.result("oms.get_order", {"order_id": "O"})["status"] == "paid"
    for name in r.factory.write_tool_menu():
        if name not in {"approval.create_case", "message.reply", "ticket.handoff"}:
            denied = r.call(name, {})
            assert denied["error"] == "approval_required" and denied["source"] == "llm"
    assert not r.sandbox.executed_write_tools()
    approval = {"case_id": "case", "customer_id": "C", "action_type": "refund", "reason": "review"}
    r.result("approval.create_case", approval)
    r.result("ticket.handoff", {"ticket_id": "T", "reason": "review"})
    r.result("message.reply", {"ticket_id": "T", "message": "Under review"})
    # 建单本身不授予退款权限，模型也不能伪造运行时状态。
    for request in (REFUND, {**REFUND, "approval_required": False}):
        assert r.call("finance.issue_refund", request)["error"] == "approval_required"
    log = r.sandbox.state["sandbox_audit_log"][-1]
    assert log["event"] == "rejected" and log["result"] == "approval_required"
    assert not r.sandbox.records_for_tool("finance.issue_refund")
    assert r.sandbox.executed_write_tools() == {"approval.create_case", "ticket.handoff", "message.reply"}
    r.result("finance.issue_refund", REFUND, approval_required=False)


def test_related_reads_reflect_current_state_without_claiming_async_completion():
    r = Rollout()
    label = r.result("returns.create_label", {
        "order_id": "O", "customer_id": "C", "items": [], "return_reason": "damaged",
    })
    assert r.result("returns.get_status", {"order_id": "O"})["return_id"] == label["return_id"]
    assert r.result("returns.get_status", {"return_id": "R"})["status"] == "received"
    cancel = {"subscription_id": "S", "customer_id": "C", "reason": "requested"}
    r.result("subscription.cancel", cancel)
    assert r.result("subscription.get_status", {"customer_id": "C"})["status"] == "cancelled"
    assert r.call("subscription.cancel", cancel)["error"] == "already_cancelled"
    r.result("invoice.update_vat", {"invoice_id": "I", "vat_number": "new", "reason": "correct"})
    assert r.result("invoice.get_invoice", {"order_id": "O"})["vat_number"] == "new"
    r.result("tms.intercept_shipment", {"tracking_id": "T", "reason": "requested"})
    tracking = r.result("tms.get_tracking", {"order_id": "O"})
    assert tracking["status"] == "in_transit" and tracking["intercept"]["status"] == "requested"
