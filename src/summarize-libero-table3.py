"""Validate and summarize the published LIBERO-PRO Table 3 evaluation grid."""

import argparse
import json
from pathlib import Path
import os


PAPER = {
    "libero_object_swap": .60, "libero_object_task": .60,
    "libero_goal_swap": .39, "libero_goal_task": .38,
    "libero_spatial_swap": .25, "libero_spatial_task": .26,
}


def summarize(root, *, episodes=50):
    expected = {(suite, task, seed) for suite in PAPER for task in range(10)
                for seed in range(1, episodes + 1)}
    rows = {}
    for path in sorted(root.glob("shard-*/*/*/episode_*/result.json")):
        try:
            row = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue  # A running producer may still be writing this result.
        key = row["suite"], row["task_id"], row["seed"]
        if key not in expected or key in rows or row["init_state_index"] != row["seed"] - 1:
            raise ValueError(f"Unexpected or duplicate episode {key} at {path}")
        if type(row["success"]) is not bool:
            raise ValueError(f"Missing native success verdict at {path}")
        verdict = row.get("task_audit", {}).get("success", row["success"])
        if verdict != row["success"]:
            raise ValueError(f"Inconsistent native success verdict at {path}")
        rows[key] = row["success"]

    def count(select, count_expected):
        sample = [success for key, success in rows.items() if select(key)]
        return {"expected": count_expected, "completed": len(sample), "successes": sum(sample),
                "success_rate": sum(sample) / len(sample) if sample else None}

    suites = {suite: {**count(lambda key: key[0] == suite, 10 * episodes), "paper": paper}
              for suite, paper in PAPER.items()}
    perturbations = {
        label: {**count(lambda key: key[0].endswith(suffix), 30 * episodes), "paper": .41}
        for label, suffix in (("position", "_swap"), ("instruction", "_task"))
    }
    tasks = {f"{suite}/{task}": count(lambda key: key[:2] == (suite, task), episodes)
             for suite in PAPER for task in range(10)}
    return {**count(lambda key: True, len(expected)), "suites": suites, "perturbations": perturbations,
            "tasks": tasks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    result = summarize(args.root, episodes=args.episodes)
    name = "table3-results.json" if result["completed"] == result["expected"] else "progress.json"
    output = args.root / name
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output)
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}))
