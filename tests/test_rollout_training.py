"""Offline adapter tests. Stub verl's GPU interfaces, keep the actual loop and verifier."""

import asyncio
import importlib.util
import json
import sys
import threading
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from envs.toolfactory import ToolFactory
from scripts import train_grpo_verl, train_sft
from train import verl_reward_adapter as rewards

ROOT = Path(__file__).resolve().parents[1]


def _load(name, dependencies):
    spec = importlib.util.spec_from_file_location(name, ROOT / "train" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(module)
    return module


def _sample(ids, step=7):
    return NS(token_ids=ids, log_probs=[-0.2] * len(ids), stop_reason="completed",
              extra_fields={"global_steps": step}, routed_experts=None, num_preempted=0)


def _run(samples, budget, *, logprobs=True):
    adapter = _load("verl_agent_loop_adapter", {
        "verl.experimental.agent_loop.agent_loop": NS(
            AgentLoopBase=object, AgentLoopOutput=NS, register=lambda name: lambda cls: cls),
        "verl.utils.profiler": NS(simple_timer=lambda *args: nullcontext()),
        "verl.utils.rollout_trace": NS(rollout_trace_op=lambda f: f),
        "verl.workers.rollout.replica": NS(TokenOutput=NS),
    })
    loop = object.__new__(adapter.IndustrialPosttrainAgentLoop)
    loop.run_id = "test"
    loop.rollout_config = NS(n=4)
    loop.config = NS(actor_rollout_ref=NS(model=NS(path="models/sft_example")))
    loop.response_length = budget
    loop.max_assistant_turns = loop.max_user_turns = 12
    loop.tool_schemas = ToolFactory().tool_schemas()
    loop.tool_schema_hash = "unit"
    loop.process_multi_modal_info = AsyncMock(return_value={})
    loop._get_mm_processor_kwargs = lambda _: {}
    loop.apply_chat_template = AsyncMock(side_effect=lambda messages, **kw: [8, 8] if kw.get("remove_system_prompt") else [0])
    texts = {1: '<tool_call>{"name":"oms.get_order","arguments":{}}</tool_call>',
             2: "<tool_call>invalid</tool_call>", 3: "Please check the order."}
    loop.tokenizer = NS(eos_token_id=9, decode=lambda ids, **kw: texts[ids[0]])
    loop.server_manager = NS(generate=AsyncMock(side_effect=samples))
    loop.tool_factory = NS(execute=Mock(return_value={
        "ok": True, "tool_name": "oms.get_order", "result": {}, "namespace_id": "internal"
    }))
    event_thread = threading.get_ident()

    def local_judge():
        assert threading.get_ident() != event_thread, "verifier blocks the event loop"
        return None

    with TemporaryDirectory() as tmp, patch.object(rewards, "verifier_provider_from_env", local_judge):
        info = {"rollout_artifact_root": tmp, "split": "val", "batch_dir": "data/batches/rl"}
        for key, data in {"case": {"case_id": "case"}, "env_snapshot": {},
                          "verifier_spec": {"required_side_effects": [{"tool": "approval.create_case"}]}}.items():
            path = Path(tmp) / f"{key}.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            info[key + "_path"] = str(path)
        result = asyncio.run(loop.run({"logprobs": logprobs}, raw_prompt=[
            {"role": "system", "content": "agent"}, {"role": "user", "content": "order"}
        ], extra_info=info, uid="same-prompt"))
        row = json.loads((Path(tmp) / "test/scores.jsonl").read_text(encoding="utf-8"))
        meta = json.loads((Path(row["artifact_dir"]) / "metadata.json").read_text(encoding="utf-8"))
        assert all(meta[key] == row[key] for key in ("split", "global_step", "initial_checkpoint", "termination"))
        return result, loop, row


def test_feedback_observation_and_policy_tokens_stay_aligned():
    result, loop, row = _run([_sample([2, 9]), _sample([1, 9]), _sample([3, 9])], 10)
    calls = loop.server_manager.generate.await_args_list
    assert [call.kwargs["sampling_params"]["max_tokens"] for call in calls] == [10, 6, 2]
    assert result.response_ids == [2, 9, 8, 8, 1, 9, 8, 8, 3, 9]
    assert result.response_mask == [1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
    assert result.response_logprobs == [-0.2 * bit for bit in result.response_mask]
    assert loop.tool_factory.execute.call_args.kwargs["context"]["approval_required"] is True
    trace = result.extra_fields["token_trace"]
    assert "namespace_id" not in trace["segments"][4]["messages"][0]["content"]
    assert row["split"] == "val" and row["initial_checkpoint"] == "models/sft_example"
    assert row["global_step"] == 7 and row["termination"] == "final"
    assert row["group_uid"] == "same-prompt" and row["group_size"] == 4


def test_truncated_tool_call_is_not_executed_or_rewarded():
    result, loop, row = _run([_sample([1, 1])], 2)
    assert row["termination"] == "generation_truncated"
    loop.tool_factory.execute.assert_not_called()
    assert result.reward_score == 0
    assert result.extra_fields["reward_extra_info"]["response_truncated"] == 1
    assert result.extra_fields["reward_extra_info"]["max_step_hit"] == 0


def test_nine_actions_leave_room_for_reply_and_turn_limit_is_distinct():
    calls = [_sample([1, 9]) for _ in range(12)]
    _, loop, row = _run(calls[:9] + [_sample([3, 9])], 64)
    assert row["termination"] == "final" and loop.tool_factory.execute.call_count == 9
    result, _, row = _run(calls, 64)
    assert row["termination"] == "turn_limit" and result.reward_score == 0
    assert result.extra_fields["reward_extra_info"]["max_step_hit"] == 1
    assert result.extra_fields["reward_extra_info"]["response_truncated"] == 0


def test_overflow_never_adds_partial_environment_messages():
    for token, reason in [(1, "observation_overflow"), (2, "feedback_overflow")]:
        result, _, row = _run([_sample([token, 9])], 3, logprobs=False)
        assert result.response_ids == [token, 9] and result.response_logprobs is None
        assert row["termination"] == reason and result.reward_score == 0


def test_generator_violation_fails_before_reward():
    bad = _sample([3, 9])
    bad.log_probs = [-0.1]
    for samples, error, hint in [
        ([bad], ValueError, "log_probs"),
        ([_sample([1, 1, 1, 1, 1, 1, 1])], ValueError, "budget"),
        ([_sample([1, 9]), _sample([3, 9], step=8)], RuntimeError, "policy version"),
    ]:
        try:
            _run(samples, 6)
        except error as exc:
            assert hint in str(exc)
        else:
            raise AssertionError(f"missing failure for {hint}")


def test_sft_schema_restores_real_properties_and_parses_json_objects():
    class Dataset:
        def _read_files_and_process(self):
            pass

        def _build_messages(self, example):
            return example

    dataset = _load("sft_dataset", {
        "verl.utils.dataset.multiturn_sft_dataset": NS(MultiTurnSFTDataset=Dataset)
    }).ClaworksSFTDataset()
    schema = ToolFactory().tool_schemas()
    dataset.tools = [deepcopy(schema)]
    dataset.tools[0][0]["function"]["parameters"]["properties"]["other_tool_arg"] = None
    dataset.enable_thinking = [False]
    dataset._read_files_and_process()
    assert dataset.tools == [schema]
    message = {"tool_calls": [{"function": {"arguments": '{"a":null,"qty":1}'}}]}
    decoded = dataset._build_messages([message])
    assert decoded[0]["tool_calls"][0]["function"]["arguments"] == {"a": None, "qty": 1}


def test_training_launchers_link_sft_and_keep_heldout_out_of_training():
    with TemporaryDirectory() as tmp, patch.object(train_grpo_verl, "ROOT", Path(tmp)):
        exported = Path(tmp) / "models/sft_example"
        exported.mkdir(parents=True)
        (exported / "config.json").write_text("{}", encoding="utf-8")
        pointer = exported.parent / "latest_sft.txt"
        try:
            train_grpo_verl.resolve_model(None, dry_run=False)
        except ValueError as exc:
            assert "latest_sft" in str(exc)
        else:
            raise AssertionError("missing SFT export must not silently fall back to base")
        pointer.write_text(str(exported), encoding="utf-8")
        assert train_grpo_verl.resolve_model(None, dry_run=False) == exported.resolve()
        assert train_grpo_verl.resolve_model("override", dry_run=True) == (Path(tmp) / "override").resolve()


def _launch(launcher, *args):
    with patch.object(sys, "argv", ["train", "--dry-run", *args]), patch("builtins.print") as output:
        assert launcher.main() == 0
    command = output.call_args.args[0].replace("\\", "/")
    assert "/v2/val.parquet" in command and "/eval/" not in command
    assert "+data.apply_chat_template_kwargs.enable_thinking=False" in command
    return dict(item.split("=", 1) for item in command.split() if "=" in item)


def test_training_sample_caps_are_independent_of_step_counts():
    sft, grpo = _launch(train_sft), _launch(train_grpo_verl)
    for params in (sft, grpo):
        assert params["trainer.total_training_steps"] == "null"  # computed from actual rows
        assert params["trainer.total_epochs"] == params["trainer.nnodes"] == "1"
        assert params["trainer.n_gpus_per_node"] == "4"
    assert sft["data.custom_cls.name"] == "ClaworksSFTDataset"
    assert sft["engine"] == "fsdp" and sft["engine.model_dtype"] == "bfloat16"
    assert (sft["data.train_max_samples"], sft["data.val_max_samples"]) == ("272", "28")
    assert (sft["data.train_batch_size"], sft["data.micro_batch_size_per_gpu"]) == ("4", "1")
    assert float(sft["optim.lr"]) == 1e-5
    assert (sft["trainer.test_freq"], sft["trainer.save_freq"]) == ("20", "-1")
    assert (grpo["data.train_max_samples"], grpo["data.val_max_samples"]) == ("2048", "192")
    assert (grpo["data.train_batch_size"], grpo["data.val_batch_size"], grpo["data.seed"]) == ("8", "32", "42")
    assert (grpo["trainer.test_freq"], grpo["trainer.save_freq"], grpo["trainer.val_before_train"]) == ("64", "128", "true")


def test_grpo_sampling_batch_and_correction_defaults():
    params = _launch(train_grpo_verl)
    expected = {
        "actor.strategy": "fsdp", "actor.fsdp_config.model_dtype": "bfloat16",
        "ref.fsdp_config.model_dtype": "bfloat16", "actor.optim.lr": "1e-6",
        "actor.ppo_mini_batch_size": "8", "actor.ppo_micro_batch_size_per_gpu": "1",
        "actor.ppo_epochs": "1", "actor.use_kl_loss": "True", "actor.kl_loss_coef": "0.001",
        "rollout.name": "vllm", "rollout.dtype": "bfloat16", "rollout.tensor_model_parallel_size": "1",
        "rollout.n": "4", "rollout.temperature": "1.0", "rollout.do_sample": "True",
        "rollout.val_kwargs.n": "1", "rollout.val_kwargs.do_sample": "false",
        "rollout.val_kwargs.temperature": "0.0", "rollout.calculate_log_probs": "True",
        "rollout.multi_turn.max_assistant_turns": "12",
    }
    for key, value in expected.items():
        assert params[f"actor_rollout_ref.{key}"] == value, key
    assert params["algorithm.rollout_correction.rollout_is"] == "sequence"
    assert params["algorithm.rollout_correction.rollout_is_threshold"] == "2.0"


def test_custom_batches_and_correction_opt_out():
    grpo = _launch(train_grpo_verl, "--train-batch-size", "1", "--train-max-samples", "1",
                   "--val-max-samples", "-1", "--total-training-steps", "1", "--seed", "19",
                   "--val-before-train", "false", "--rollout-correction", "0", "--rollout-temperature", "0.7")
    assert grpo["actor_rollout_ref.actor.ppo_mini_batch_size"] == grpo["data.train_batch_size"] == "1"
    assert grpo["data.seed"] == "19" and grpo["data.val_max_samples"] == "-1"
    assert grpo["trainer.total_training_steps"] == "1" and grpo["trainer.val_before_train"] == "false"
    assert grpo["actor_rollout_ref.rollout.temperature"] == "0.7"
    assert "algorithm.rollout_correction.rollout_is" not in grpo
    assert "actor_rollout_ref.rollout.calculate_log_probs" not in grpo
    sft = _launch(train_sft, "--nproc-per-node", "1", "--train-max-samples", "-1", "--total-epochs", "2")
    assert sft["data.train_batch_size"] == "1" and sft["data.train_max_samples"] == "-1"
    assert sft["trainer.total_epochs"] == "2"
