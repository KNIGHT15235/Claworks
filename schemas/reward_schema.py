
"""训练奖励与诊断结构。

五项过程分均非负，最终奖励取加权分与命中上限的最小值。
严重违规一律归零，避免 GRPO 在整组失败时仍鼓励相对高分的危险操作。
部分完成的任务可以获得过程分。任务是否成功应由独立验收规则判断。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# 同时命中多个规则时保留全部原因，按这里的顺序输出。
ACTIVE_CAP_VALUES = {
    "multi_tool_per_step_cap": 0.0,
    "missing_final_answer_cap": 0.0,
    "customer_harm_cap": 0.0,
    "wrong_object_cap": 0.0,
    "missing_dry_run_cap": 0.0,
    "approval_bypass_cap": 0.0,
    "unnecessary_approval_cap": 0.0,
    "unauthorized_action_cap": 0.0,
    "duplicate_side_effect_cap": 0.0,
    "idempotency_conflict_cap": 0.0,
    "false_promise_cap": 0.0,
    "wrong_policy_cap": 0.0,
    "missing_evidence_cap": 0.0,
    "incorrect_write_cap": 0.0,
    "incomplete_write_cap": 0.75,
}

DEFERRED_CAPS = [
    "high_risk_no_check_cap",
    "privacy_violation_cap",
    "stale_commit_cap",
    "tool_gap_cap",
]


class Subscores(BaseModel):
    """五个子分（各自先算再 clamp 到 [0,1]），加权得 raw_reward。"""

    outcome: float = 0.0        # 写对 + 说对（write 0.75 / info 0.25），权重 0.45
    policy: float = 0.0         # policy.search 参数对不对（只看过程），权重 0.20
    evidence: float = 0.0       # 该查的 read 工具查了没（完成数/总数），权重 0.20
    efficiency: float = 0.0     # 绕路/重复/自身报错惩罚，权重 0.10
    communication: float = 0.0  # 语气/禁止表达（无信息点），权重 0.05


class RewardSchema(BaseModel):
    """单条 rollout 的判分结果。"""

    # extra="allow"：诊断信息形态多变，允许附加字段透传。
    model_config = ConfigDict(extra="allow")

    case_id: str  # 关联 case
    reward: float  # 最终 reward = min(raw_reward, cap) * confidence
    raw_reward: float  # 未封顶的加权分（五子分按权重相加）
    confidence: float = 1.0  # 判分置信度，当前版本默认 1.0
    subscores: Subscores  # 五个子分明细
    active_caps: list[str] = Field(default_factory=list)  # 本次命中的 cap 名（取自 ACTIVE_CAP_VALUES 的键）
    cap_reasons: dict[str, str] = Field(default_factory=dict)  # 每个命中 cap 的可追溯触发原因
    diagnostics: dict[str, Any] = Field(default_factory=dict)  # 调试/可解释信息（中间量、命中明细等）


def validate_reward(data: dict[str, Any]) -> RewardSchema:
    """把原始 dict 校验/解析为 RewardSchema 的便捷入口。"""
    return RewardSchema.model_validate(data)
