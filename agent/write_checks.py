"""按执行顺序核验写工具的前置条件，独立于最终回复的语义评分。"""

from __future__ import annotations

from typing import Any

from envs.sandbox_state import WRITE_TOOL_FACTS
from schemas.verifier_schema import VerifierSpecSchema


def _valid_preview(
    preview: dict[str, Any] | None, issue: dict[str, Any], record: dict[str, Any]
) -> bool:
    """同一订单最后一次预演须放行同一笔退款。仅调用成功不表示允许退款。"""
    if not preview or not preview["ok"]:
        return False
    args = preview["arguments"]
    result = preview["result"] or {}
    if result.get("allowed") is not True or result.get("policy_found") is False:
        return False
    for key in ("order_id", "amount", "currency"):
        if issue.get(key) is None or args.get(key) != issue[key]:
            return False
    if any(args.get(k) != issue.get(k) for k in ("policy_id", "requires_return")):
        return False
    if issue.get("simulation_id") and issue["simulation_id"] != result.get("simulation_id"):
        return False
    # 旧回执不一定回显所有字段。回显的字段和实际落账都要与调用参数一致。
    for key in ("order_id", "amount", "currency", "requires_return", "policy_id"):
        ledger_key = "refund_" + key if key in ("amount", "currency", "requires_return") else key
        if key in result and result[key] != issue.get(key):
            return False
        if ledger_key in record and record[ledger_key] != issue.get(key):
            return False
    return True


def write_precondition_violations(
    spec: VerifierSpecSchema,
    calls: list[dict[str, Any]],
    records: dict[str, list[dict[str, Any]]],
    reference_policy_id: str | None,
) -> dict[str, str]:
    """每次写入时检查当时已有的成功回执。查询顺序不限，写入后补查无效。"""
    reasons = {}
    required = set(spec.required_read_tools) if spec.evidence_required else set()
    if spec.policy_required:
        required.add("policy.search")
    reads = set()
    previews = {}
    writes = set()
    for call in calls:
        name, args = call["tool"], call["arguments"]
        if name == "finance.simulate_refund" and isinstance(args.get("order_id"), str):
            previews[args.get("order_id")] = call
        if not call["ok"]:
            continue
        if name not in WRITE_TOOL_FACTS:
            if name == "policy.search" and reference_policy_id:
                if (call["result"] or {}).get("policy_id") != reference_policy_id:
                    continue
            reads.add(name)
            continue
        writes.add(name)
        missing = required - reads
        if missing:
            reasons.setdefault("missing_evidence_cap", f"{name} 写入前缺少有效取证 {sorted(missing)}")
        if name == "finance.issue_refund":
            # 运行时可跨调用 ID 幂等重放，回执仍指向同一个 refund_id。
            refund_id = (call["result"] or {}).get("refund_id")
            matching = [
                row for row in records.get(name, [])
                if row.get("tool_call_id") in (None, call["tool_call_id"])
                or (refund_id and row.get("refund_id") == refund_id)
            ]
            preview = previews.get(args.get("order_id"))
            if not matching or not all(_valid_preview(preview, args, row) for row in matching):
                reasons["missing_dry_run_cap"] = "退款前缺少放行且与退款参数、实际台账一致的预演"

    # 台账存在但轨迹缺失时，不能用最终已查齐的工具集合倒推写入时已合规。
    untraced = set(records) - writes
    if untraced and required:
        reasons["missing_evidence_cap"] = f"缺少可核验写入顺序的成功回执 {sorted(untraced)}"
    if "finance.issue_refund" in untraced:
        reasons["missing_dry_run_cap"] = "无法核验退款前的预演"
    return reasons
