# math-env-v1

Math tasks with a boxed final answer. The model reasons through each task and boxes its final answer, scored by math equivalence (`math-verify`) of the boxed answer against the gold.

## Taskset

- **Source:** [`PrimeIntellect/Hendrycks-Math`](https://huggingface.co/datasets/PrimeIntellect/Hendrycks-Math)
- **Size:** 7474 tasks

The dataset source and its question/answer columns are configurable. For large Parquet datasets,
set `streaming = true` to read only the projected question, answer, and filter columns. An optional
inclusive numeric filter supports difficulty-aware slices:

```toml
[taskset]
dataset_name = "zwhe99/DeepMath-103K"
question_key = "question"
answer_key = "final_answer"
streaming = true
filter = { column = "difficulty", min = 7.0 }
```

## Changelog

- 2026-08-23: Added projected streaming loads and an optional inclusive numeric row filter.
- 2026-06-23: Initial v1 taskset.
