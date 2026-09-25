"""Compute unbiased pass@k from complete Verifiers evaluation episodes."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from verifiers.v1.episode import WireEpisode


def pass_at_k(n: int, c: int, k: int) -> float:
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def load_rewards(traces_path: Path, expected_tasks: int, expected_rollouts: int) -> dict[int, list[float]]:
    rewards: dict[int, list[float]] = defaultdict(list)
    failed_episodes = 0
    failed_traces = 0

    with traces_path.open(encoding="utf-8") as lines:
        for line in lines:
            if not line.strip():
                continue
            episode = WireEpisode.model_validate_json(line)
            failed_episodes += not episode.ok
            for trace in episode.traces:
                failed_traces += not trace.ok
                task_idx = trace.task.data.idx
                if task_idx is None:
                    raise ValueError("Evaluation trace has no task.data.idx")
                reward = trace.reward
                if reward not in {0.0, 1.0}:
                    raise ValueError(f"Task {task_idx} has non-binary reward {reward}")
                rewards[task_idx].append(reward)

    if failed_episodes or failed_traces:
        raise ValueError(
            f"Eval contains {failed_episodes} failed episodes and {failed_traces} failed traces; "
            "resume the evaluation before computing metrics"
        )
    if len(rewards) != expected_tasks:
        raise ValueError(f"Expected {expected_tasks} tasks, found {len(rewards)}")

    incomplete = {task_idx: len(values) for task_idx, values in rewards.items() if len(values) != expected_rollouts}
    if incomplete:
        preview = dict(list(sorted(incomplete.items()))[:10])
        raise ValueError(f"Expected {expected_rollouts} rollouts per task; mismatched counts (first 10): {preview}")
    return rewards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--tasks", type=int, required=True)
    parser.add_argument("--rollouts", type=int, required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 4, 8])
    args = parser.parse_args()
    if any(k < 1 or k > args.rollouts for k in args.k):
        parser.error("each k must lie between 1 and --rollouts")
    rewards = load_rewards(args.traces, args.tasks, args.rollouts)
    metrics = {
        f"pass@{k}": sum(pass_at_k(args.rollouts, int(sum(values)), k) for values in rewards.values()) / len(rewards)
        for k in args.k
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
