# countdown-v1

The Countdown Numbers Game: combine source numbers using +, -, *, / (each
number used at most once, every intermediate result a positive integer) to
reach a target value exactly. The model explains its reasoning and puts its
final expression in `\boxed{}`; reward is 1.0
for a verifiably correct expression, else 0.0. Scoring parses and evaluates
the expression directly (no sandbox — pure, trusted arithmetic).

## Taskset

- **Source:** [`asingh15/countdown_tasks_3to4-dpo`](https://huggingface.co/datasets/asingh15/countdown_tasks_3to4-dpo)
- **Splits:** `train` (48,311 rows) for training, `test` (138 rows, disjoint) for eval.
- **Filtering:** the source dataset provides `numbers`/`target` plus a DPO pair
  of model rollouts reasoning over the puzzle in `<think>`/`<answer>` tags — no curated gold solution
  expression. A row is kept only if the "winning" response's (`response_ws`)
  last `<answer>` block is an ASCII arithmetic expression that verifiably
  solves the puzzle; that expression becomes the task's canonical `answer`
  field (the ground-truth anchor for `contrastive_potential`'s correct-answer
  bank). ~94% of rows pass this filter.

### Synthetic (higher-difficulty) tasks

`env.taskset.synthetic = true` generates tasks instead of loading the HF
dataset above — the dataset only covers 3-4 source numbers, and no dataset of
comparable size/quality exists for harder difficulty levels (the one 5-6 HF
dataset found, `khuang2/Countdown-Tasks-5to6`, has under 1K rows). Each task
is forward-constructed: `min_numbers`-`max_numbers` (default 3-4, same as the
HF dataset) random numbers from `number_pool` (default 1-100) are repeatedly
combined pairwise with a randomly chosen valid operator until one value
remains, which becomes `target`; the combination history is a solving
expression by construction (re-verified with `verify_expression` before being
accepted), so every generated task is solvable. `seed` controls the RNG (the
`test` split draws from an independent stream, `seed + 1`); `synthetic_train_
size`/`synthetic_test_size` control how many tasks are generated per split.

```toml
env.taskset = { id = "countdown-v1", synthetic = true, min_numbers = 5, max_numbers = 6 }
```

### Fixed train/test datasets

The package bundles separately generated datasets for exactly 3, 4, 5, and 6
source numbers. Each number count has 2,500 training tasks and 500 test tasks.
Rows are JSONL objects with `numbers`, `target`, and a verified canonical
`answer`. A sorted source-number multiset occurs at most once across both
splits for its number count, preventing both exact duplicates and
permutation/same-input near duplicates from crossing the train/test boundary.

Set `prebuilt = true`, choose a single number count by setting `min_numbers`
and `max_numbers` to the same value, and select the file with `dataset_split`:

```toml
# Training environment with exactly five source numbers.
env.taskset = { id = "countdown-v1", prebuilt = true, min_numbers = 5, max_numbers = 5 }

# Evaluation environment over its held-out split.
env.taskset = { id = "countdown-v1", prebuilt = true, min_numbers = 5, max_numbers = 5, dataset_split = "test" }
```

A range such as `min_numbers = 3, max_numbers = 4` concatenates both fixed
datasets. Regenerate all eight files deterministically from the repository
root with:

```bash
uv run --no-sync python deps/research-environments/environments/reasoning/countdown_v1/scripts/generate_prebuilt_data.py
```
