"""Run the four-tissue archived score replay with bounded CPU concurrency."""

import argparse
import concurrent.futures as futures
import itertools
import os
import subprocess
import sys

from check_reuse import ARMS, CONTEXTS, FOLDS, HERE


def run_task(task, threads, log_dir):
    tissue, arm, fold = task
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
                        "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
                        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    log = log_dir / f"{tissue}_{arm}_fold{fold}.stdout"
    # Keep receipts from any previous attempt; a complete fold has five independently replayed slots.
    complete = HERE / f"tissues/picture_scores/{tissue}/{arm}/fold_{fold}_receipt.json"
    scores = complete.with_name(f"fold_{fold}.parquet")
    if complete.is_file() and scores.is_file():
        return task, "present"
    with log.open("a") as stream:
        result = subprocess.run(
            [sys.executable, "-u", str(HERE / "score_tissues.py"), "--tissue", tissue, "--arm", arm,
             "--fold", str(fold), "--threads", str(threads)],
            env=env, stdout=stream, stderr=subprocess.STDOUT, check=False,
        )
    if result.returncode:
        raise RuntimeError(f"{task} returned {result.returncode}. See {log}")
    return task, "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    log_dir = HERE / "tissues/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(itertools.product(CONTEXTS[:-1], ARMS, FOLDS))
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_task, task, args.threads, log_dir) for task in tasks}
        failures = []
        for job in futures.as_completed(pending):
            try:
                print(*job.result(), flush=True)
            except RuntimeError as exc:
                failures.append(str(exc))
                print(f"Failed: {exc}", flush=True)
                for remaining in pending:
                    remaining.cancel()
            except futures.CancelledError:
                pass
    if failures:
        raise RuntimeError(f"{len(failures)} score tasks failed. Check the per-task logs.")


if __name__ == "__main__":
    main()
