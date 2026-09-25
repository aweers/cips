"""Generate fixed, leakage-free Countdown train/test datasets."""

import argparse
import json
import random
from pathlib import Path

from countdown_v1.taskset import _generate_synthetic_task
from countdown_v1.verify import verify_expression

DEFAULT_OUTPUT_DIR = Path(__file__).parents[1] / "countdown_v1" / "data"


def generate_rows(num_numbers: int, size: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    seen_number_multisets: set[tuple[int, ...]] = set()
    rows: list[dict[str, object]] = []
    while len(rows) < size:
        numbers, target, answer = _generate_synthetic_task(rng, num_numbers, num_numbers, (1, 100))
        key = tuple(sorted(numbers))
        if key in seen_number_multisets:
            continue
        if not verify_expression(answer, numbers, target):
            raise AssertionError(f"invalid generated task: {numbers=} {target=} {answer=}")
        seen_number_multisets.add(key)
        rows.append({"numbers": numbers, "target": target, "answer": answer})
    return rows


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=2_500)
    parser.add_argument("--test-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    for num_numbers in (3, 4, 5, 6):
        rows = generate_rows(num_numbers, args.train_size + args.test_size, args.seed + num_numbers)
        write_jsonl(args.output_dir / str(num_numbers) / "train.jsonl", rows[: args.train_size])
        write_jsonl(args.output_dir / str(num_numbers) / "test.jsonl", rows[args.train_size :])


if __name__ == "__main__":
    main()
