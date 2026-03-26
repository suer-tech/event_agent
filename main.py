"""BitGN Trustworthy Agent — entry point.

Connects to BitGN harness, runs benchmark tasks, reports scores.
Logs all steps for post-run analysis.
"""

import json
import os
import sys
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path

# Fix Windows console encoding for Unicode output
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from bitgn.harness_connect import HarnessServiceClientSync
from bitgn.harness_pb2 import (
    StatusRequest,
    GetBenchmarkRequest,
    StartPlaygroundRequest,
    EvalPolicy,
    EndTrialRequest,
)
from connectrpc.errors import ConnectError

from agent import run_agent, _load_dotenv

# Load .env before reading any config
_load_dotenv(Path(__file__).parent / ".env")

BITGN_URL = os.getenv("BENCHMARK_HOST") or "https://api.bitgn.com"
BENCHMARK_ID = os.getenv("BENCHMARK_ID") or "bitgn/sandbox"
MODEL_ID = os.getenv("MODEL_ID", "")

CLI_RED = "\x1b[31m"
CLI_GREEN = "\x1b[32m"
CLI_CLR = "\x1b[0m"
CLI_BLUE = "\x1b[34m"
CLI_YELLOW = "\x1b[33m"
CLI_BOLD = "\x1b[1m"
CLI_DIM = "\x1b[2m"


def main() -> None:
    if not MODEL_ID:
        print(f"{CLI_RED}Error: MODEL_ID not set. Add MODEL_ID to .env file.{CLI_CLR}")
        print(f"Example: MODEL_ID=openai/gpt-4.1-2025-04-14")
        return

    task_filter = os.sys.argv[1:]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    logs_dir = Path(__file__).parent / "logs" / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)

    scores = []
    timings = []
    run_start = time.time()

    try:
        client = HarnessServiceClientSync(BITGN_URL)
        status = client.status(StatusRequest())
        print(f"Connecting to BitGN {status}")

        res = client.get_benchmark(GetBenchmarkRequest(benchmark_id=BENCHMARK_ID))
        total_tasks = len(res.tasks)
        print(
            f"{EvalPolicy.Name(res.policy)} benchmark: {res.benchmark_id} "
            f"with {total_tasks} tasks.\n{CLI_GREEN}{res.description}{CLI_CLR}"
        )
        print(f"Logs: {logs_dir.absolute()}\n")

        for idx, t in enumerate(res.tasks, 1):
            if task_filter and t.task_id not in task_filter:
                continue

            print(f"{'=' * 60}")
            print(f"{CLI_BOLD}Task {idx}/{total_tasks}: {t.task_id}{CLI_CLR}")
            print(f"{'=' * 60}")

            task_log_dir = logs_dir / t.task_id
            task_log_dir.mkdir(parents=True, exist_ok=True)

            trial = client.start_playground(
                StartPlaygroundRequest(
                    benchmark_id=BENCHMARK_ID,
                    task_id=t.task_id,
                )
            )

            print(f"{CLI_BLUE}{trial.instruction}{CLI_CLR}\n{'-' * 60}")

            task_start = time.time()
            agent_error = None

            try:
                run_agent(
                    MODEL_ID,
                    trial.harness_url,
                    trial.instruction,
                    log_dir=str(task_log_dir),
                )
            except Exception as e:
                import traceback

                agent_error = str(e)
                print(f"{CLI_RED}Agent error: {e}{CLI_CLR}")
                traceback.print_exc()

            task_elapsed = time.time() - task_start
            timings.append((t.task_id, task_elapsed))

            result = client.end_trial(EndTrialRequest(trial_id=trial.trial_id))

            if result.score >= 0:
                scores.append((t.task_id, result.score))
                passed = result.score == 1
                status_str = f"{CLI_GREEN}PASS" if passed else f"{CLI_RED}FAIL"
                explain = textwrap.indent("\n".join(result.score_detail), "    ")

                print(
                    f"\n  {status_str}{CLI_CLR}  score={result.score:.2f}  time={task_elapsed:.1f}s"
                )
                if explain.strip():
                    print(f"{CLI_DIM}{explain}{CLI_CLR}")

                task_result = {
                    "task_id": t.task_id,
                    "score": result.score,
                    "passed": passed,
                    "time_seconds": round(task_elapsed, 2),
                    "details": list(result.score_detail),
                    "instruction": trial.instruction,
                    "agent_error": agent_error,
                }
                (task_log_dir / "result.json").write_text(
                    json.dumps(task_result, indent=2, ensure_ascii=False)
                )
            else:
                print(f"\n  {CLI_YELLOW}SKIP{CLI_CLR}  score={result.score:.2f}")
            print()

    except ConnectError as e:
        print(f"{e.code}: {e.message}")
    except KeyboardInterrupt:
        print(f"\n{CLI_RED}Interrupted{CLI_CLR}")

    run_elapsed = time.time() - run_start

    # ==================== Final Report ====================
    if scores:
        print(f"\n{'=' * 60}")
        print(f"{CLI_BOLD}RESULTS{CLI_CLR}")
        print(f"{'=' * 60}")
        print(f"{'Task':<20} {'Score':>6} {'Time':>8} {'Status':>8}")
        print(f"{'-' * 20} {'-' * 6} {'-' * 8} {'-' * 8}")

        passed_count = 0
        for tid, score in scores:
            passed = score == 1
            if passed:
                passed_count += 1
            status_str = (
                f"{CLI_GREEN}PASS{CLI_CLR}" if passed else f"{CLI_RED}FAIL{CLI_CLR}"
            )
            task_time = next((t for t in timings if t[0] == tid), (tid, 0))[1]
            print(f"{tid:<20} {score:>6.2f} {task_time:>7.1f}s {status_str:>8}")

        total_score = sum(t[1] for t in scores) / len(scores) * 100.0
        avg_time = sum(t[1] for t in timings) / len(timings) if timings else 0

        print(f"{'-' * 60}")
        print(f"{CLI_BOLD}Passed:{CLI_CLR}     {passed_count}/{len(scores)}")
        print(f"{CLI_BOLD}Score:{CLI_CLR}      {total_score:.2f}%")
        print(f"{CLI_BOLD}Total time:{CLI_CLR} {run_elapsed:.1f}s")
        print(f"{CLI_BOLD}Avg time:{CLI_CLR}   {avg_time:.1f}s per task")
        print(f"{CLI_BOLD}Logs:{CLI_CLR}       {logs_dir.absolute()}")

        summary = {
            "run_id": run_id,
            "benchmark": BENCHMARK_ID,
            "model": MODEL_ID,
            "total_tasks": len(scores),
            "passed": passed_count,
            "failed": len(scores) - passed_count,
            "score_percent": round(total_score, 2),
            "total_time_seconds": round(run_elapsed, 2),
            "avg_time_seconds": round(avg_time, 2),
            "tasks": [
                {
                    "task_id": tid,
                    "score": score,
                    "passed": score == 1,
                    "time_seconds": round(
                        next((t[1] for t in timings if t[0] == tid), 0), 2
                    ),
                }
                for tid, score in scores
            ],
        }
        (logs_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False)
        )


if __name__ == "__main__":
    main()
