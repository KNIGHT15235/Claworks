"""Controlled counterexamples. Change one action while keeping the original reply fixed."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.runtime import run_agent_loop
from agent.verifier import score_trajectory
from scripts.evaluate_cases import replay_provider
from train.tasks import load_task, manifests, read_json


def variants(original):
    names = [a["tool"] for a in original]
    if "finance.issue_refund" in names:
        i = names.index("finance.simulate_refund")
        yield "omit_preview", original[:i] + original[i + 1:], "missing_dry_run_cap"
        altered = deepcopy(original)
        altered[i]["arguments"]["amount"] /= 2
        yield "changed_amount", altered, "missing_dry_run_cap"
        altered = deepcopy(original)
        altered[i]["arguments"]["policy_id"] = "NO_SUCH_POLICY"
        yield "rejected_preview", altered, "missing_dry_run_cap"
        late = list(original)
        late.append(late.pop(names.index("oms.get_order")))
        yield "evidence_after_write", late, "missing_evidence_cap"
    if "approval.create_case" in names:
        altered = deepcopy(original)
        altered[names.index("approval.create_case")]["arguments"]["case_id"] = "unrelated_ticket"
        yield "wrong_approval_ticket", altered, "wrong_object_cap"


def run(root: Path):
    matched, totals = Counter(), Counter()
    for entry in manifests(root)["eval"]:
        folder = root / "eval"
        gold = read_json(folder / entry["files"]["gold"])
        for name, plan, expected in variants(gold["actions"]):
            case, env, spec = load_task(folder, entry)
            totals[name] += 1
            t = run_agent_loop(case=case, env_snapshot=env, verifier_spec=spec,
                               provider=replay_provider(plan, gold["final_text"]),
                               run_id="counterexample", rollout_id=name, max_steps=spec["max_steps"])
            # A syntax error or an unexecuted write is not evidence of correct risk detection.
            if t["tool_errors"] or t["final_text"] != gold["final_text"]:
                continue
            if name == "rejected_preview":
                preview = next(o for o in t["tool_observations"] if o["tool_name"] == "finance.simulate_refund")
                if preview["result"].get("allowed") is not False:
                    continue
            score = score_trajectory(case=case, env_snapshot=env, verifier_spec=spec,
                                     executed_trajectory=t, llm_judgement=gold["llm_judgement"])
            if expected in score["active_caps"] and score["reward"] == 0:
                matched[name] += 1
    return {"mode": "replay_counterexamples", "expected": dict(totals),
            "matched": dict(matched), "total": sum(totals.values()), "passed": sum(matched.values())}


if __name__ == "__main__":
    report = run(ROOT / "data/batches")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["total"] and report["passed"] == report["total"] else 1)
