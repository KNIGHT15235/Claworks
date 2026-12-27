"""Manifest-backed task loading. Only replay mode needs a demonstration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.prompts.templates import stable_hash
from schemas.verifier_schema import validate_verifier_spec


def case_split(case_id: str, val_every: int) -> str:
    """Keep a case on the same side of the split in SFT and RL, regardless of sort order."""
    if val_every < 2:
        raise ValueError("val_every must be >= 2")
    return "val" if int(stable_hash(case_id)[:16], 16) % val_every == 0 else "train"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifests(root: Path) -> dict[str, list[dict]]:
    parts = {}
    for split in ("sft", "rl", "eval"):
        rows = read_json(root / split / "manifest.json")["entries"]
        if not rows or len({r["case_id"] for r in rows}) != len(rows):
            raise ValueError(f"{split}: empty manifest or duplicate case IDs")
        parts[split] = sorted(rows, key=lambda r: r["case_id"])
    # Reusing SFT cases for RL is intentional. Neither may overlap the held-out set.
    for field in ("case_id", "env_snapshot"):
        def key(row):
            return row["case_id"] if field == "case_id" else row["hashes"][field][:16]

        held_out = {key(row) for row in parts["eval"]}
        for name in ("sft", "rl"):
            if held_out.intersection(map(key, parts[name])):
                raise ValueError(f"eval overlaps {name} on {field}")
    return parts


def load_task(folder: Path, entry: dict) -> tuple[dict, dict, dict]:
    """Bind a prompt, pre-action snapshot and hidden assertions to the same manifest."""
    def checked(field):
        value = read_json(folder / entry["files"][field])
        expected = entry["hashes"][field]
        if len(expected) not in (16, 64) or stable_hash(value)[:len(expected)] != expected:
            raise ValueError(f"{entry['case_id']}: stale {field} fingerprint")
        return value

    case, env, spec = (checked(k) for k in ("case", "env_snapshot", "verifier_spec"))
    if case["case_id"] != entry["case_id"] or env["case_id"] != entry["case_id"]:
        raise ValueError("case and snapshot do not match manifest")
    validate_verifier_spec(spec)
    return case, env, spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate task manifests before building training data.")
    parser.add_argument("--root", type=Path, default=Path("data/batches"))
    args = parser.parse_args()
    for split, entries in manifests(args.root).items():
        for entry in entries:
            load_task(args.root / split, entry)
        print(f"{split}: {len(entries)} cases validated")
