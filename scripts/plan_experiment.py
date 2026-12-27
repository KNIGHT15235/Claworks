"""Budget the default SFT → GRPO → paired evaluation run, without reading results."""

from __future__ import annotations

import json
from pathlib import Path


def steps(stage: dict) -> int:
    """Plan full batches at capacity, not a count of rows available on disk."""
    size, batch = stage["train_max_samples"], stage["train_batch_size"]
    if stage["total_training_steps"] is not None or min(size, batch) <= 0 or size % batch:
        raise ValueError("Budget requires explicit sample caps, full batches and automatic steps")
    return size // batch * stage["total_epochs"]


def scheduled(last: int, frequency: int) -> list[int]:
    # verl also handles the last step when it falls between two checkpoints.
    return [*range(frequency, last, frequency), last] if frequency > 0 else []


def plan(sft: dict, grpo: dict, evaluation: dict) -> dict:
    sft_steps, rl_steps = steps(sft), steps(grpo)
    validations = scheduled(rl_steps, grpo["test_freq"])
    if grpo["val_before_train"]:
        validations.insert(0, 0)
    saves = scheduled(rl_steps, grpo["save_freq"])
    per_step = grpo["train_batch_size"] * grpo["rollout_n"]
    training = rl_steps * per_step
    validation = len(validations) * grpo["val_max_samples"] * grpo["val_n"]
    paired = 2 * evaluation["planned_cases"] * evaluation["attempts_per_case"]

    # Planning assumptions in seconds. A full RL step includes generation and judging.
    sft_seconds = sft_steps * 15 + 13 * 60
    rl_seconds = rl_steps * (40 + 50) + len(validations) * 360 + len(saves) * 180
    eval_seconds = paired * 9
    return {
        "basis": "planned capacity and estimated time, no measurements",
        "sft_steps": sft_steps,
        "grpo_steps": rl_steps,
        "trajectories_per_step": per_step,
        "training_candidates": training,
        "validation_steps": validations,
        "checkpoint_steps": saves,
        "validation_trajectories": validation,
        "paired_evaluation_attempts": paired,
        "total_executions": training + validation + paired,
        "estimated_minutes": {
            "sft": sft_seconds / 60,
            "grpo_including_validation_and_saves": rl_seconds / 60,
            "training": (sft_seconds + rl_seconds) / 60,
            "paired_evaluation": eval_seconds / 60,
            "total": (sft_seconds + rl_seconds + eval_seconds) / 60,
        },
    }


if __name__ == "__main__":
    import yaml

    configs = Path(__file__).resolve().parents[1] / "configs"
    stages = ["train_sft", "train_grpo", "eval"]
    inputs = [yaml.safe_load((configs / f"{s}.yaml").read_text(encoding="utf-8"))[s] for s in stages]
    print(json.dumps(plan(*inputs), indent=2))
