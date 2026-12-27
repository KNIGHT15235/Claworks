
"""Reporting helpers for verl rollout results."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any



def group_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count flat groups only if all K distinct samples belong to one prompt and version."""
    groups = defaultdict(list)
    unknown = 0
    for row in rows:
        if row.get("split") != "train":
            continue
        if not row.get("group_uid") or not row.get("group_size"):
            unknown += 1
            continue
        groups[(row["run_id"], row["group_uid"])].append(row)
    complete = flat = all_zero = 0
    for group in groups.values():
        expected = group[0]["group_size"]
        if (expected < 2 or len(group) != expected
                or len({r["rollout_id"] for r in group}) != expected
                or any(len({r.get(key) for r in group}) != 1 for key in
                       ("group_size", "case_id", "global_step", "initial_checkpoint"))):
            continue
        rewards = {r["reward"] for r in group}
        complete += 1
        flat += len(rewards) == 1
        all_zero += rewards == {0}
    return {"complete": complete, "incomplete_or_inconsistent": len(groups) - complete,
            "missing_group_metadata_rows": unknown, "flat": flat, "all_zero": all_zero,
            "flat_fraction": flat / complete if complete else None}


def summarize_verl_scores(*, run_dir: Path, out_dir: Path, high_reward: float = 0.80) -> dict[str, Any]:
    """Summarize ``data/rollouts_verl/<run_id>/scores.jsonl`` outputs."""

    scores_path = run_dir / "scores.jsonl"
    rows = _read_jsonl(scores_path) if scores_path.exists() else []
    split_counts = Counter(r.get("split") or "unknown" for r in rows)
    # Never include validation samples in the training statistics.
    rows = [r for r in rows if r.get("split") == "train"]
    rewards = [float(row["reward"]) for row in rows]
    case_counter = Counter(row.get("case_id") for row in rows)
    summary = {
        "run_dir": str(run_dir),
        "split": "train",
        "input_by_split": dict(split_counts),
        "training_groups": group_diagnostics(rows),
        "violations": dict(Counter(reason for row in rows for reason in row.get("active_caps", []))),
        "scores_path": str(scores_path),
        "rollout_count": len(rows),
        "case_count": len(case_counter),
        "high_reward": high_reward,
        "mean_reward": round(mean(rewards), 6) if rewards else 0.0,
        "reward_std": round(pstdev(rewards), 6) if len(rewards) > 1 else 0.0,
        "min_reward": min(rewards) if rewards else 0.0,
        "max_reward": max(rewards) if rewards else 0.0,
        "high_reward_rollout_rate": round(sum(1 for reward in rewards if reward >= high_reward) / len(rewards), 6)
        if rewards
        else 0.0,
        "cases": dict(case_counter),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "summary.json", summary)
    _write_csv(out_dir / "scores.csv", rows)
    _write_markdown(out_dir / "report.md", title=f"verl Rollout Report: {run_dir.name}", summary=summary)
    return summary


def _write_markdown(path: Path, *, title: str, summary: dict[str, Any]) -> None:
    lines = [f"# {title}", ""]
    for key, value in summary.items():
        if isinstance(value, dict):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        lines.append(f"- `{key}`: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
