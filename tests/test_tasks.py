"""Decision-time import, policy and judge boundary regressions."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.providers.base import StaticProvider
from agent.runtime import run_agent_loop
from agent.task_policy import hold_sensitive_writes
from agent.verifier import score_trajectory
from scripts.evaluate_cases import replay_provider
from scripts.refund_demo import scenario
from train.grpo_builder import build_grpo_dataset
from train.import_tickets import import_tasks, prepare_ticket
from train.tasks import load_task, read_json
from train.verl_reward_adapter import score_and_persist_rollout


def test_history_to_rl_keeps_future_out_of_prompt_and_snapshot():
    case, env, spec, _, _, _ = scenario("refund")
    ticket = {**case, "decision_at": "2026-08-01T08:00:00Z", "verifier_spec": spec,
              "final_reply": "DO_NOT_LEAK", "snapshots": [
                  {**env, "as_of": "2026-08-01T07:59:00Z"},
                  {"readonly_tables": {"refunds": {"future": {}}}, "policies": [],
                   "as_of": "2026-08-01T08:02:00Z"}]}
    ticket["customer_message"] = "请帮我查该退哪一笔订单"
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        src = folder / "ticket.jsonl"
        src.write_text(json.dumps(ticket), encoding="utf-8")
        import_tasks(src, folder / "tasks")
        entry = read_json(folder / "tasks/manifest.json")["entries"][0]
        current, snapshot, _ = load_task(folder / "tasks", entry)
        assert "refunds" not in snapshot["readonly_tables"] and "final_reply" not in current
        assert current["entities"]["order_id"] == "O1" and "order_id" not in current
        build_grpo_dataset(batch_dir=folder / "tasks", out_dir=folder / "rl", write_parquet=False)
        row = json.loads((folder / "rl/all.jsonl").read_text(encoding="utf-8"))
        assert "O1" not in row["prompt"][1]["content"] and "DO_NOT_LEAK" not in str(row)
        assert "gold_path" not in row["extra_info"] and "gold_reward" not in row["extra_info"]
    ticket["snapshots"] = ticket["snapshots"][1:]
    try:
        prepare_ticket(ticket)
    except ValueError:
        return
    raise AssertionError("post-decision snapshot should never be used as the initial state")


def test_threshold_does_not_force_premature_approval():
    case, env, spec, actions, reply, _ = scenario("refund")
    env["policies"][0]["decision_rule"] = {"approval_required_above_amount": 42}
    assert not hold_sensitive_writes(case, env, spec)
    env["policies"][0]["decision_rule"]["approval_required_above_amount"] = 41
    assert hold_sensitive_writes(case, env, spec)
    t = run_agent_loop(case=case, env_snapshot=env, provider=replay_provider(actions, reply), verifier_spec=spec)
    assert t["tool_observations"][-1]["error"] == "approval_required"
    assert not t["sandbox_final_state"]["sandbox_refund_ledger"]
    assert not t["sandbox_final_state"]["sandbox_approval_cases"]


def test_approval_ticket_identity_and_case_are_not_interchangeable():
    case, env, spec, actions, reply, labels = scenario("approval")
    actions[-1]["arguments"]["case_id"] = "wrong-ticket"
    t = run_agent_loop(case=case, env_snapshot=env, provider=replay_provider(actions, reply), verifier_spec=spec)
    s = score_trajectory(case=case, env_snapshot=env, verifier_spec=spec, executed_trajectory=t,
                         llm_judgement=labels)
    assert s["reward"] == 0 and "wrong_object_cap" in s["active_caps"]


def test_broken_judge_never_becomes_a_training_reward():
    case, env, spec, actions, reply, labels = scenario("refund")
    t = run_agent_loop(case=case, env_snapshot=env, provider=replay_provider(actions, reply), verifier_spec=spec)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        info = {"rollout_artifact_root": str(folder)}
        for key, data in [("case", case), ("env_snapshot", env), ("verifier_spec", spec)]:
            path = folder / (key + ".json")
            path.write_text(json.dumps(data), encoding="utf-8")
            info[key + "_path"] = str(path)
        labels["response_points"][0]["covered"] = "false"
        for reply in ["not JSON", json.dumps(labels)]:
            with patch("train.verl_reward_adapter.verifier_provider_from_env", return_value=StaticProvider([reply])):
                try:
                    score_and_persist_rollout(trajectory=deepcopy(t), extra_info=info, token_trace={})
                except ValueError:
                    continue
                raise AssertionError("invalid judge returned a trainable reward")
        assert not list(folder.rglob("scores.jsonl"))
