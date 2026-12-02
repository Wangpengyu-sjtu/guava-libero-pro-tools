"""Write the LIBERO-PRO asset paths and check the 60 Table 3 tasks."""

import argparse
import json
import os
from pathlib import Path

import yaml
from libero_state import load_initial_states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libero_repo", type=Path)
    parser.add_argument("asset_snapshot", type=Path)
    args = parser.parse_args()

    benchmark_root = args.libero_repo.resolve() / "libero" / "libero"
    snapshot = args.asset_snapshot.resolve()
    paths = {
        "benchmark_root": benchmark_root,
        "bddl_files": snapshot / "bddl_files",
        "init_states": snapshot / "init_files",
        "datasets": snapshot,
        "assets": benchmark_root / "assets",
    }
    for name, path in paths.items():
        if not path.is_dir():
            parser.error(f"Missing {name}: {path}")

    if "LIBERO_CONFIG_PATH" not in os.environ:
        parser.error("Set LIBERO_CONFIG_PATH to the output configuration directory.")
    config = Path(os.environ["LIBERO_CONFIG_PATH"]).resolve()
    config.mkdir(parents=True, exist_ok=True)
    (config / "config.yaml").write_text(
        yaml.safe_dump({key: str(value) for key, value in paths.items()}),
        encoding="utf-8",
    )

    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()
    catalog = []
    for family in ("object", "goal", "spatial"):
        for perturbation in ("swap", "task"):
            suite_name = f"libero_{family}_{perturbation}"
            suite = suites[suite_name]()
            if suite.get_num_tasks() != 10:
                raise ValueError(f"{suite_name}: expected 10 tasks.")
            for task_id in range(10):
                task = suite.get_task(task_id)
                bddl = paths["bddl_files"] / task.problem_folder / task.bddl_file
                if not bddl.is_file():
                    raise FileNotFoundError(bddl)
                count = len(load_initial_states(paths["init_states"], task))
                if count < 50:
                    raise ValueError(f"{suite_name}/{task_id}: only {count} initial states.")
                catalog.append({"suite": suite_name, "task": task_id, "num_states": count})
    (config / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(catalog)} benchmark tasks in {config}")


if __name__ == "__main__":
    main()
