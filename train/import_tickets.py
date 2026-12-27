"""Convert normalized, de-identified historical tickets to an RL-only task manifest.

Inputs contain an explicit decision timestamp, versioned business snapshots and
reviewed assertions. Raw support logs and final replies are never copied wholesale.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from agent.prompts.templates import stable_hash
from schemas.verifier_schema import validate_verifier_spec


def instant(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("all timestamps require a UTC offset")
    return stamp


def prepare_ticket(ticket: dict) -> dict:
    cutoff = instant(ticket["decision_at"])
    eligible = [(instant(s["as_of"]), s) for s in ticket["snapshots"] if instant(s["as_of"]) <= cutoff]
    if not eligible:
        raise ValueError("no snapshot at or before the decision")
    latest = max(stamp for stamp, _ in eligible)
    candidates = [s for t, s in eligible if t == latest]
    if len(candidates) != 1:
        raise ValueError("ambiguous snapshot version")
    initial = candidates[0]
    cid = ticket["case_id"]
    if not isinstance(cid, str) or not cid.strip():
        raise ValueError("case_id must be a nonempty string")
    spec = validate_verifier_spec(ticket["verifier_spec"]).model_dump()
    case = {key: ticket[key] for key in ("case_id", "ticket_id", "market", "customer_id",
                                         "customer_message", "entities", "expected_policy_id") if key in ticket}
    if not case.get("customer_message") or not case.get("customer_id"):
        raise ValueError("missing visible request or customer")
    # The target order may be known to the annotator but not yet bound in the conversation.
    if ticket.get("visible_order_id"):
        case["order_id"] = ticket["visible_order_id"]
    case["max_steps"] = spec["max_steps"]
    env = {"case_id": cid, "reference_now": ticket["decision_at"], "snapshot_as_of": initial["as_of"],
           "readonly_tables": initial["readonly_tables"], "policies": initial["policies"],
           "sandbox_initial": {}}
    return {"case": case, "env_snapshot": env, "verifier_spec": spec}


def import_tasks(source: Path, out: Path) -> None:
    tickets = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not tickets or len({t["case_id"] for t in tickets}) != len(tickets):
        raise ValueError("empty input or duplicate case_id")
    tasks = [prepare_ticket(ticket) for ticket in tickets]
    out.mkdir(parents=True, exist_ok=False)
    entries = []
    for ticket, task in zip(tickets, tasks):
        cid = ticket["case_id"]
        stem = stable_hash(cid)
        files = {}
        for key, value in task.items():
            files[key] = f"{stem}.{key}.json"
            (out / files[key]).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        entries.append({"id": cid, "case_id": cid, "files": files,
                        "hashes": {k: stable_hash(v) for k, v in task.items()},
                        "metadata": {"outcome_type": ticket.get("outcome_type", "unspecified")}})
    (out / "manifest.json").write_text(json.dumps(
        {"manifest_id": stable_hash(entries), "entries": entries}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    import_tasks(args.source, args.out)
