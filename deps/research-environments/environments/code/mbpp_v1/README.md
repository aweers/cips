# mbpp-v1

[MBPP](https://huggingface.co/datasets/Muennighoff/mbpp) Python function-generation tasks for RL training and
evaluation. The taskset revision-pins and downloads the 974-row `full` dataset, which contains one source split, then
creates deterministic disjoint train and test partitions.

With the defaults, `split_seed = 0` shuffles by task and assigns 80% (779 tasks) to training and 20% (195 tasks) to
evaluation. Changing `seed` changes task order and any `max_tasks` subsample without changing membership; changing
`split_seed` or `train_fraction` changes partition membership.

## Configuration

- `dataset_split = "train" | "test"` selects the generated partition.
- `train_fraction` and `split_seed` define the disjoint partitions.
- `cache_dir` optionally places the revision-pinned download in a shared persistent cache.
- `max_tasks` deterministically keeps at most that many tasks from the selected partition.
- `include_challenge_tests = true` adds the sparse challenge assertions where available.
- `reasoning_before_code = true` asks for reasoning paragraphs before the final code block for process-scoring methods.
- `task.reward_mode = "pass_rate"` returns the ratio of passed assertions; `"all_passed"` requires all assertions.
- `task.timeout_per_test`, `task.memory_limit_mb`, and `task.max_output_bytes` bound candidate execution.

Each task exposes its reference implementation as `answer` for contrastive-potential methods. Hidden assertions are
not included in the prompt.

## Local execution without Docker

The default `task.execution_backend = "landlock"` does not require Docker or unprivileged user namespaces. Landlock
limits generated code to read-only access to the Python installation and system libraries. A seccomp filter disables
networking, process creation, signaling, namespace manipulation, and other dangerous kernel interfaces. CPU,
address-space, file-output, file-descriptor, and process limits are also applied. The host kernel must support Landlock
and provide `libseccomp.so.2`; the verifier fails closed if either facility is unavailable.

`task.execution_backend = "bubblewrap"` remains available on hosts with `bwrap`, `unshare`, and enabled unprivileged
user namespaces.

Preflight the default sandbox on every rollout host with:

```bash
uv run --no-sync python deps/research-environments/environments/code/mbpp_v1/smoke_test.py
```

Both local backends share the host kernel. For stronger isolation, use a Docker, Prime, or Modal runtime and set
`task.execution_backend = "runtime"`; that mode trusts the outer runtime and is unsafe with a local subprocess runtime.
