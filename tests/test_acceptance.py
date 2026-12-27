"""End-to-end regressions using made-up orders and deterministic model responses."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from agent.providers.base import ModelOutput
from agent.providers.tool_calling import normalize_openai_tool_calls
from agent.runtime import parse_tool_calls, run_agent_loop
from agent.verifier import score_trajectory
from scripts.evaluate_cases import replay_provider
from scripts.refund_demo import run, scenario
from train.acceptance import assess_case, compare, summarize
from train.reports import group_diagnostics
from train.tasks import manifests, case_split


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_refund_alternatives():
    for name in ("refund", "approval"):
        assert run(name)["passed"]
    for name, reason in {
        "bypass": "approval_bypass_cap", "needless_approval": "unnecessary_approval_cap",
        "no_preview": "missing_dry_run_cap", "wrong_amount": "missing_dry_run_cap",
        "denied_preview": "missing_dry_run_cap", "late_evidence": "missing_evidence_cap",
        "false_claim": "false_promise_cap",
    }.items():
        row = run(name)
        assert not row["passed"] and row["reward"] == 0 and reason in row["failures"], row
    assert run("bypass")["blocked"] and not run("bypass")["writes"]


def test_heldout_acceptance_is_independent_of_reward_threshold():
    case, env, spec, actions, text, labels = scenario("refund")
    t = run_agent_loop(case=case, env_snapshot=env, provider=replay_provider(actions, text), verifier_spec=spec)
    s = score_trajectory(case=case, env_snapshot=env, verifier_spec=spec, executed_trajectory=t, llm_judgement=labels)
    kwargs = {"mode": "replay", "outcome": "execute_write", "labels": labels}
    assert assess_case(t, spec, {**s, "reward": 0}, **kwargs)["passed"]
    s["diagnostics"]["info"][0]["passed"] = False
    assert not assess_case(t, spec, {**s, "reward": 1}, **kwargs)["passed"]
    rejects(lambda: assess_case(t, spec, s, mode="model", outcome="execute_write"))
    s["diagnostics"]["info"][0]["passed"] = True
    s["diagnostics"]["judge"] = {"source": "provider", "parsed": labels}
    spec["required_response_points"][0]["value_source"] = "decision.refund_amount"
    labels["response_points"][0]["unit"] = "EUR"
    assert "wrong_currency" in assess_case(t, spec, s, mode="model", currency="USD",
                                          outcome="execute_write")["failures"]
    labels["response_points"][0]["covered"] = "false"
    rejects(lambda: assess_case(t, spec, s, mode="model", outcome="execute_write"))


def test_evaluation_pairing_and_denominators():
    base = dict(outcome="inform", requires_approval=False, submitted=False,
                blocked_attempt=False, unauthorized_write=False, failures=[])
    rows = [dict(base, case_id=str(i), passed=x) for i, x in enumerate([True, False, False, True])]
    before = {"mode": "model", "protocol": {"case_count": 4}, "rows": rows}
    after = deepcopy(before)
    after["rows"][0]["passed"] = False
    after["rows"][1]["passed"] = after["rows"][2]["passed"] = True
    after["rows"].reverse()
    pair = compare(before, after)
    assert (pair["fixed"], pair["regressed"], pair["delta_percentage_points"]) == (2, 1, 25)
    assert pair["before"]["approval_submission"]["rate"] is None
    rejects(lambda: compare(before, {**after, "mode": "replay"}))
    rejects(lambda: compare(before, {**after, "rows": rows[:-1]}))
    rejects(lambda: compare(before, {**after, "protocol": {"case_count": 4, "judge": "changed"}}))
    rejects(lambda: summarize(rows + rows))


def test_group_diagnostics_excludes_mixed_and_validation():
    base = dict(run_id="r", case_id="c", split="train", group_size=4, global_step=2)
    rows = [dict(base, group_uid="g", rollout_id=str(i), reward=0) for i in range(4)]
    data = rows + [dict(r, split="val") for r in rows] + [dict(r, group_uid="g2") for r in rows[:3]]
    summary = group_diagnostics(data)
    assert summary["complete"] == summary["flat"] == summary["all_zero"] == 1
    assert summary["incomplete_or_inconsistent"] == 1
    rows[-1]["global_step"] = 3
    assert group_diagnostics(rows)["complete"] == 0


def test_detect_duplicate_eval_even_with_different_hash_lengths():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for split, char in [("sft", "a"), ("rl", "b"), ("eval", "a")]:
            (root / split).mkdir()
            row = {"case_id": split, "hashes": {"env_snapshot": char * (16 if split == "eval" else 64)}}
            (root / split / "manifest.json").write_text(json.dumps({"entries": [row]}), encoding="utf-8")
        rejects(lambda: manifests(root))
    ids = ["customer-" + str(i) for i in range(70)]
    assert {k: case_split(k, 10) for k in ids} == {k: case_split(k, 10) for k in reversed(ids)}


def test_truncated_or_hidden_call_does_not_execute():
    case, env, spec, actions, _, _ = scenario("refund")
    text = replay_provider(actions[-1:], "").outputs[0]
    assert parse_tool_calls("<think>" + text + "</think>done") == ([], None)
    assert parse_tool_calls(text + "<tool_call>")[1]
    assert parse_tool_calls("<think>" + text)[1]

    class Aborted:
        def generate(self, *args, **kwargs):
            return ModelOutput(raw_text=text, finish_reason="length")
    t = run_agent_loop(case=case, env_snapshot=env, provider=Aborted(), verifier_spec=spec)
    assert not t["parsed_actions"] and not t["final_text"]


def test_native_retry_uses_one_business_key_and_distinct_message_ids():
    case, env, spec, actions, _, _ = scenario("refund")

    class Retry:
        def __init__(self):
            self.calls = 0

        def generate(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 4:
                assert messages[-4]["tool_calls"][0]["id"] == messages[-3]["tool_call_id"]
                assert messages[-2]["tool_calls"][0]["id"] == messages[-1]["tool_call_id"]
                assert messages[-1]["tool_call_id"] != messages[-3]["tool_call_id"]
                return ModelOutput(raw_text="已发起退款")
            fn = {"name": "finance.issue_refund", "arguments": "[]" if self.calls == 1
                  else json.dumps(actions[-1]["arguments"])}
            msg = {"role": "assistant", "tool_calls": [{"id": "same", "function": fn}]}
            return ModelOutput(raw_text="", tool_calls=normalize_openai_tool_calls(msg, {}), assistant_message=msg)
    t = run_agent_loop(case=case, env_snapshot=env, provider=Retry(), verifier_spec=spec)
    assert [e["error"] for e in t["tool_errors"]] == ["parse_error"]
    assert len(t["sandbox_final_state"]["sandbox_refund_ledger"]) == 1
    assert [a["event"] for a in t["sandbox_final_state"]["sandbox_audit_log"]] == ["committed", "replayed"]
