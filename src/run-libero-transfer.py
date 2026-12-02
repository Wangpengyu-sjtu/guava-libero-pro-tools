"""Launch independent GPU services and resumable LIBERO-PRO rollout shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from guava.inference.benchmark_engine import write
from guava.inference.run_study import prepare_bundled_cuda, ready, server_command, stop


def launch(card, gpu, specs, args):
    repo = Path(os.environ["GUAVA_REPO"])
    model = os.environ["GUAVA_WEIGHTS"]
    serve = Path(os.environ["GUAVA_SERVE"])
    cuda = serve / "lib/python3.11/site-packages/nvidia/cu13"
    child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "MUJOCO_EGL_DEVICE_ID": str(card)}
    services_env = {**child_env, "PYTHONPATH": str(repo), "CUDA_HOME": str(cuda),
                    "PATH": f"{cuda}/bin:{serve}/bin:{os.environ['PATH']}"}
    sam_port, model_port = 8114 + card, 8000 + card
    work = args.output / f"gpu-{card}"
    work.mkdir(exist_ok=True)
    command = server_command(SimpleNamespace(vllm=serve / "bin/vllm"), model, None)
    command += ["--allowed-local-media-path", str(args.output)]
    command[command.index("--port") + 1] = str(model_port)
    command[command.index("--gpu-memory-utilization") + 1] = str(args.memory_budget)
    command[command.index("--max-num-seqs") + 1] = str(args.workers)
    processes = []
    with (work / "vllm.log").open("a") as vl, (work / "sam3.log").open("a") as sl, (work / "gpu.csv").open("a") as gl:
        try:
            vllm = subprocess.Popen(command, cwd=repo, env=services_env, stdout=vl, stderr=subprocess.STDOUT)
            processes.append(vllm)
            sam = subprocess.Popen([os.environ["GUAVA_SAM3"], "-u", "-m", "guava.scripts.sam3_server",
                                    "--host", "127.0.0.1", "--port", str(sam_port)],
                                   cwd=repo, env=services_env, stdout=sl, stderr=subprocess.STDOUT)
            processes.append(sam)
            ready(f"http://127.0.0.1:{model_port}/v1/models", vllm)
            ready(f"http://127.0.0.1:{sam_port}/health", sam)
            gl.write("timestamp,index,utilization_percent,memory_used_mib,memory_total_mib\n")
            gl.flush()
            monitor = subprocess.Popen(["nvidia-smi", "-i", gpu, "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
                                        "--format=csv,noheader,nounits", "-l", "2"], stdout=gl, stderr=subprocess.STDOUT)
            processes.append(monitor)
            print(f"READY card={card} gpu={gpu} parallel={args.workers} specs={specs}", flush=True)

            def task(spec):
                suite, task_id = spec
                target = args.output / suite / str(task_id)
                target.mkdir(parents=True, exist_ok=True)
                entry = args.runner
                runner = [sys.executable, "-u", str(entry),
                          suite, str(task_id), str(target), "--episodes", str(args.episodes),
                          "--model-port", str(model_port), "--sam-port", str(sam_port)]
                for attempt in range(1, 3):
                    if vllm.poll() is not None or sam.poll() is not None:
                        break
                    print(f"DISPATCH card={card} {suite}/{task_id} attempt={attempt}", flush=True)
                    with (target / "runner.log").open("a") as log:
                        rc = subprocess.run(runner, cwd=repo, env=child_env, stdout=log,
                                            stderr=subprocess.STDOUT).returncode
                    if rc == 0:
                        summary = json.loads((target / "summary.json").read_text())
                        print(f"COMPLETE card={card} {suite}/{task_id} {summary['successes']}/{summary['episodes']}", flush=True)
                        return summary["results"]
                print(f"FAILED card={card} {suite}/{task_id}", flush=True)
                return None

            with ThreadPoolExecutor(max_workers=args.workers) as workers:
                return list(workers.map(task, specs))
        finally:
            for proc in reversed(processes):
                try:
                    stop(proc)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=lambda x: Path(x).absolute())
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--paper-case", action="append", default=[], metavar="SUITE/TASK",
                        help="Run a specific official suite/task pair; repeat for multiple pairs")
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"), default=(0, 1))
    args = parser.parse_args()
    args.runner = Path(__file__).resolve().with_name("libero-transfer.py")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    args.memory_budget = 0.68
    args.output.mkdir(parents=True, exist_ok=True)
    gpu_list = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu_list:
        gpu_list = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                           text=True).strip().replace("\n", ",")
    gpus = gpu_list.split(",")
    if len(gpus) < args.gpus:
        raise RuntimeError(f"Requested {args.gpus} GPUs, visible {gpus}")
    catalog_file = Path(os.environ["LIBERO_CONFIG_PATH"]) / "catalog.json"
    catalog = json.loads(catalog_file.read_text())
    if len(catalog) != 60 or min(row["num_states"] for row in catalog) < args.episodes:
        raise RuntimeError("The Table 3 catalog is incomplete for this episode count")
    specs = [(row["suite"], row["task"]) for row in catalog]
    if args.paper_case:
        names = {f"{suite}/{task}" for suite, task in specs}
        missing = set(args.paper_case) - names
        if missing:
            parser.error(f"Unknown Table 3 case: {', '.join(sorted(missing))}")
        specs = [(suite, task) for suite, task in specs if f"{suite}/{task}" in args.paper_case]
    shard_index, shard_count = args.shard
    if not 0 <= shard_index < shard_count <= len(specs):
        parser.error("--shard requires 0 <= INDEX < COUNT <= number of tasks")
    specs = specs[shard_index::shard_count]
    manifest = {"benchmark": "LIBERO-PRO", "suite_revision": "eafdb809426b13153aa1e4c42d6601844217dfec",
                "dataset_revision": "c86fc3b8293185a6f373677018ff3e37f8391602",
                "robosuite_revision": "a498b087d4bc5a3981e3d27030d09bc537a537f3",
                "model_revision": "19a8c77544cf7c161966f49bbb2654b85c6b2fa3",
                "seeds": list(range(1, args.episodes + 1)), "specs": specs, "gpus": args.gpus,
                "shard": {"index": shard_index, "count": shard_count},
                "workers_per_gpu": args.workers, "vllm_memory_fraction": args.memory_budget,
                "target_gpu_free_fraction": 0.10, "horizon": 4000, "model_turn_limit": 25,
                "policy": "released Guava-4B, no tuning; benchmark-specific simulator adapter",
                "perception": "agentview RGB-D with SAM3; RGB only in model observations",
                "ik": "native MuJoCo Panda with best joint-limited solution; residuals logged without rejecting moves",
                "joint_control": "displacement-dependent motion budget at 20 Hz within the benchmark horizon",
                "tcp_tracking": "passive simulator telemetry against the solved joint pose",
                "scoring": "benchmark check_success at episode end"}
    manifest.update(motion="35 mm and 15 degree Cartesian waypoints with live-joint IK",
                    tcp_tracking="requested, solved and measured TCP poses",
                    free_space_intermediate_pose_tolerance={"position_mm": 2, "orientation_deg": 1},
                    direct_move_routing="collision-checked endpoint-preserving detours",
                    skill_variant="rgbd_grounding_contact_aware_v1")
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != json.loads(json.dumps(manifest)):
        raise RuntimeError("Run parameters differ from existing manifest")
    write(manifest_path, manifest)
    prepare_bundled_cuda(Path(os.environ["GUAVA_SERVE"]) / "lib/python3.11/site-packages/nvidia/cu13")
    with ThreadPoolExecutor(max_workers=args.gpus) as lanes:
        futures = [lanes.submit(launch, card, gpus[card], specs[card::args.gpus], args)
                   for card in range(args.gpus) if specs[card::args.gpus]]
        results = [summary for future in futures for summary in future.result()]
    episodes = [row for group in results if group is not None for row in group]
    success = sum(row["success"] for row in episodes)
    summary = {"expected": len(specs) * args.episodes, "completed": len(episodes), "successes": success,
               "results": episodes}
    summary["by_suite"] = {
        suite: {"expected": sum(name == suite for name, _ in specs) * args.episodes,
                "episodes": len(rows), "successes": sum(row["success"] for row in rows),
                "success_rate": sum(row["success"] for row in rows) / len(rows) if rows else None}
        for suite in dict.fromkeys(name for name, _ in specs)
        for rows in [[row for row in episodes if row["suite"] == suite]]
    }
    write(args.output / "summary.json", summary)
    if len(episodes) != summary["expected"]:
        raise SystemExit("Incomplete evaluation. See per-task logs and partial results.")
    print(f"ALL COMPLETE {success}/{len(episodes)}", flush=True)


if __name__ == "__main__":
    main()
