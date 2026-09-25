"""Unit tests for countdown_v1's synthetic task generation."""

import random

from countdown_v1.taskset import CountdownConfig, CountdownTaskset, _generate_synthetic_task
from countdown_v1.verify import verify_expression


def test_generate_synthetic_task_is_solvable_across_many_seeds():
    for seed in range(200):
        rng = random.Random(seed)
        numbers, target, answer = _generate_synthetic_task(rng, min_numbers=5, max_numbers=6, number_pool=(1, 100))
        assert verify_expression(answer, numbers, target)


def test_generate_synthetic_task_respects_number_count_and_pool():
    rng = random.Random(0)
    for _ in range(200):
        numbers, _target, _answer = _generate_synthetic_task(rng, min_numbers=5, max_numbers=6, number_pool=(1, 100))
        assert 5 <= len(numbers) <= 6
        assert all(1 <= n <= 100 for n in numbers)


def test_generate_synthetic_task_uses_every_number_exactly_once():
    rng = random.Random(1)
    for _ in range(50):
        numbers, target, answer = _generate_synthetic_task(rng, min_numbers=5, max_numbers=6, number_pool=(1, 100))
        # verify_expression only requires a subset; check the stronger property that the
        # generator's own construction actually uses every source number.
        remaining = list(numbers)
        for token in answer.replace("(", " ").replace(")", " ").split():
            if token in "+-*/":
                continue
            leaf = int(token)
            assert leaf in remaining
            remaining.remove(leaf)
        assert not remaining
        assert verify_expression(answer, numbers, target)


def test_taskset_synthetic_train_and_test_splits_are_sized_and_disjoint_streams():
    train_config = CountdownConfig(
        synthetic=True,
        dataset_split="train",
        min_numbers=5,
        max_numbers=6,
        synthetic_train_size=50,
        seed=7,
    )
    test_config = CountdownConfig(
        synthetic=True,
        dataset_split="test",
        min_numbers=5,
        max_numbers=6,
        synthetic_test_size=20,
        seed=7,
    )
    train_tasks = CountdownTaskset(train_config).load()
    test_tasks = CountdownTaskset(test_config).load()

    assert len(train_tasks) == 50
    assert len(test_tasks) == 20
    for task in [*train_tasks, *test_tasks]:
        assert verify_expression(task.data.answer, task.data.numbers, task.data.target)
        assert 5 <= len(task.data.numbers) <= 6

    train_keys = {(tuple(sorted(t.data.numbers)), t.data.target) for t in train_tasks}
    test_keys = {(tuple(sorted(t.data.numbers)), t.data.target) for t in test_tasks}
    assert train_keys.isdisjoint(test_keys)


def test_taskset_synthetic_generation_is_deterministic_given_a_seed():
    config = CountdownConfig(synthetic=True, min_numbers=5, max_numbers=6, synthetic_train_size=30, seed=3)
    first = [(t.data.numbers, t.data.target, t.data.answer) for t in CountdownTaskset(config).load()]
    second = [(t.data.numbers, t.data.target, t.data.answer) for t in CountdownTaskset(config).load()]
    assert first == second
