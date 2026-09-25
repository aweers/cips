# apps-v1

[APPS](https://huggingface.co/datasets/codeparrot/apps) Python code-generation tasks for RL training and evaluation.
The taskset downloads the revision-pinned raw train or test split into the Hugging Face cache, removes rows without a
valid non-empty test specification, and retains each problem's `introductory`, `interview`, or `competition` difficulty.
On first load it writes a filtered, compressed test sidecar beside the snapshot. Tasks retain offsets into that sidecar,
so loading all 5,000 tasks does not hold the roughly 1.16 GB test split in memory.

At the pinned revision, filtering retains 4,450 of 5,000 train rows (2,398 introductory, 1,692 interview, 360
competition) and all 5,000 test rows (1,000 introductory, 3,000 interview, 1,000 competition).

## Configuration

- `dataset_split = "train" | "test"` selects the original 5,000-row split.
- `cache_dir` optionally places the revision-pinned download in a shared persistent cache.
- `max_tasks` deterministically samples at most 5,000 eligible rows (`seed` controls the sample).
- `difficulties = ["introductory", "interview", "competition"]` selects any difficulty subset; omit it for all levels.
- `require_canonical_solution = true` keeps only tasks with a reference implementation and exposes it as `answer`.
- `reasoning_before_code = true` asks for reasoning paragraphs before the final code block for process-scoring methods.
- `task.reward_mode = "pass_rate"` returns the ratio of passed tests; `"all_passed"` returns 1 only when all tests pass.
- `task.timeout_per_test`, `task.memory_limit_mb`, and `task.max_output_bytes` bound each candidate test execution.

The `pass_rate`, `all_passed`, `num_test_cases`, and `worker_failures` metrics are recorded regardless of reward mode.
If the reusable sandbox worker exits unexpectedly, the verifier records its stderr in `worker_failures`, restarts it
once for the current test, and keeps the rollout scoreable instead of failing the entire rollout.

## Local execution without Docker

The default `task.execution_backend = "bubblewrap"` uses `unshare` and Bubblewrap to run submitted code in new Linux
user, mount, PID, IPC, UTS, cgroup, and network namespaces. It exposes only the Python installation and system libraries read-only, gives the
candidate a private temporary directory, drops capabilities, and enforces per-test CPU, address-space, file-output,
file-descriptor, and process limits. Expected outputs remain in the verifier process and are never mounted into the
candidate sandbox. Install `bwrap` and `unshare` on every rollout host; unprivileged user namespaces must be enabled.

Bubblewrap reduces the attack surface but still shares the host kernel. For stronger isolation, use a Docker, Prime, or
Modal runtime and set `task.execution_backend = "runtime"`; that mode relies on the outer runtime and is unsafe with the
local subprocess runtime.
