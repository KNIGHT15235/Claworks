"""Evaluate frozen tasks once each or replay their stored demonstrations offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.prompts.templates import load_prompt, stable_hash
from agent.providers.base import StaticProvider
from agent.providers.vllm_provider import VLLMProvider
from agent.runtime import run_agent_loop
from agent.verifier import VERIFIER_VERSION, score_trajectory
from envs.toolfactory import ToolFactory
from train.acceptance import assess_case, compare, summarize
from train.tasks import load_task, manifests, read_json


def replay_provider(actions: list[dict], final_text: str) -> StaticProvider:
    outputs = []
    for action in actions:
        payload = {"name": action["tool"], "arguments": action["arguments"]}
        outputs.append("<tool_call>" + json.dumps(payload, ensure_ascii=False) + "</tool_call>")
    return StaticProvider([*outputs, final_text])


def evaluate(folder: Path, entries: list[dict], *, policy=None, judge=None) -> dict:
    if (policy is None) != (judge is None):
        raise ValueError("model evaluation requires both policy and judge")
    mode = "replay" if policy is None else "model"
    sampling = {"temperature": 0.0, "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False}}
    factory = ToolFactory()
    protocol = {
        "case_count": len(entries),
        "dataset": stable_hash([(e["case_id"], e["hashes"], e["metadata"]["outcome_type"]) for e in entries]),
        "tools": stable_hash(factory.tool_schemas()),
        "prompts": stable_hash([load_prompt(f) for f in (
            "system.txt", "step_user.txt", "tool_error_feedback.txt", "verifier_llm.txt")]),
        "verifier": VERIFIER_VERSION, "acceptance": "business_v2", "sampling": sampling,
        "judge": judge.model if judge else "fixture", "attempts_per_case": 1,
    }
    rows = []
    for entry in entries:
        case, env, spec = load_task(folder, entry)
        provider, labels = policy, None
        if mode == "replay":
            gold = read_json(folder / entry["files"]["gold"])
            provider = replay_provider(gold["actions"], gold["final_text"])
            labels = gold["llm_judgement"]
        trajectory = run_agent_loop(case=case, env_snapshot=env, verifier_spec=spec,
                                    provider=provider, sampling_config=sampling, tool_factory=factory,
                                    max_steps=spec["max_steps"])
        score = score_trajectory(case=case, env_snapshot=env, verifier_spec=spec,
                                 executed_trajectory=trajectory, llm_judgement=labels,
                                 verifier_provider=judge, tool_registry_snapshot=factory.tool_registry_snapshot())
        order_id = case.get("entities", {}).get("order_id") or case.get("order_id")
        order = env["readonly_tables"].get("orders", {}).get(order_id, {})
        row = assess_case(trajectory, spec, score, mode=mode, outcome=entry["metadata"]["outcome_type"],
                          labels=labels, currency=order.get("currency"))
        rows.append(row)
    return {"mode": mode, "protocol": protocol, "policy": policy.model if policy else "scripted_actions",
            "summary": summarize(rows), "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("replay", "model"):
        sub = commands.add_parser(name)
        sub.add_argument("--root", type=Path, default=ROOT / "data/batches")
        sub.add_argument("--out", type=Path)
        if name == "model":
            sub.add_argument("--model", required=True, help="unique name of the served checkpoint")
            sub.add_argument("--url", default="http://localhost:8000/v1")
            sub.add_argument("--judge-model", required=True)
            sub.add_argument("--judge-url", default="http://localhost:8001/v1")
    pair = commands.add_parser("compare")
    pair.add_argument("before", type=Path)
    pair.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.mode == "compare":
        print(json.dumps(compare(read_json(args.before), read_json(args.after)), ensure_ascii=False, indent=2))
        return 0
    entries = manifests(args.root)["eval"]
    policy = judge = None
    if args.mode == "model":
        policy = VLLMProvider(base_url=args.url, model=args.model, native_tool_calling=True)
        policy.sanitize_tool_names = False  # serve the same dotted tool names the policy trained on
        judge = VLLMProvider(base_url=args.judge_url, model=args.judge_model)
    report = evaluate(args.root / "eval", entries, policy=policy, judge=judge)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"mode": report["mode"], **report["summary"]}, ensure_ascii=False, indent=2))
    if args.mode == "replay" and not all(r["passed"] for r in report["rows"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
