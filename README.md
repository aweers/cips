# CIPS: Correct–Incorrect Prefix Score

CIPS supplies a prefix-dependent baseline for reinforcement learning with verifiable rewards. This repository implements CIPS on [Prime Intellect's prime-rl](https://github.com/PrimeIntellect-ai/prime-rl), retaining its asynchronous rollout pipeline, FSDP2 trainer, vLLM inference, Verifiers environments, and multi-node deployment support. See the [upstream overview](README.prime-rl.md) and [framework documentation](docs/overview.md).

## Method

For each rollout, construct a positive answer bank from the reference answer and correct peer answers, and a negative bank from incorrect peer answers. Exclude the rollout's own answer by identity; preserve repeated peer answers as a multiset. At a reasoning boundary, a frozen copy of the initial policy scores each candidate answer as a continuation of the prefix.

```text
ℓ(a | prefix) = mean token log probability of the rendered answer
Φ(prefix) = log-mean-exp(positive answer scores)
          − log-mean-exp(negative answer scores)
A(reasoning segment) = R − c Φ(prefix before segment)
```

The scalar coefficient is fitted online to predict binary rewards from prefix scores, clipped to `[0, 1]`, and smoothed with EMA decay `0.95`. Each group uses the previously fitted coefficient. Mixed-outcome sampling and a PPO clipped surrogate complete the training objective. CIPS requires no process reward model and no additional rollouts.

The implementation is in [`cips.py`](src/prime_rl/orchestrator/algo/cips.py), with settings in [`CIPSAlgoConfig`](packages/prime-rl-configs/src/prime_rl/configs/algorithm.py). It supports single-turn tasks with short, verifiable answers.

## Installation

Use Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), and NVIDIA GPUs compatible with the pinned PyTorch/vLLM CUDA wheels. The default training example allocates one trainer GPU and two rollout GPUs; the scorer command below uses a fourth GPU. GPU memory requirements depend on model size and context length.

From this repository's root:

```bash
bash scripts/install.sh
```

This installs locked dependencies and the math/Countdown environments. Dependency source snapshots are included in `deps/`; submodule initialization and GitHub SSH access are unnecessary. The upstream CUDA and optional kernel requirements still apply; see [installation](skills/install/SKILL.md).

## Train CIPS

Start the frozen scorer in one terminal:

```bash
CUDA_VISIBLE_DEVICES=3 uv run --no-sync inference @ configs/cips/scorer.toml
```

In another terminal, start training:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 uv run --no-sync rl @ configs/cips/dapo.toml \
  --output-dir outputs/cips-dapo-seed0 --inference.seed 0
```

The server must use this repository's `inference` entrypoint: CIPS calls the included `/inference/v1/prompt_logprobs` endpoint. A generic OpenAI chat endpoint is insufficient. Both processes must see the same model/tokenizer vocabulary. For a remote scorer, override `--orchestrator.algo.scorer.base-url '["http://HOST:8100/v1"]'`.

Validate configuration without launching training:

```bash
uv run --no-sync rl @ configs/cips/dapo.toml --dry-run --output-dir /tmp/cips-config
```

The config trains `Qwen/Qwen3-1.7B-Base` on the English DAPO-Math-17k split for 240 steps: 128 accepted rollouts per update, eight rollouts per prompt, 2,048 completion tokens, temperature/top-p 1.0, AdamW learning rate `1e-6`, and ratio clipping `[0.8, 1.2]`. It evaluates every 30 steps and saves checkpoints every 120 steps. Optional W&B logging uses `--wandb.project PROJECT --wandb.name NAME`.

Additional recipes:

| Run | Config arguments after `rl` |
| --- | --- |
| Qwen3-4B on DAPO | `@ configs/cips/dapo.toml @ configs/cips/qwen4b.toml` |
| Qwen3-1.7B on Countdown (4 numbers) | `@ configs/cips/dapo.toml @ configs/cips/countdown4.toml` |
| Qwen3-4B on Countdown (5 numbers) | `@ configs/cips/dapo.toml @ configs/cips/qwen4b.toml @ configs/cips/countdown5.toml` |
| Outcome-only clipped GRPO baseline | `@ configs/cips/dapo-grpo.toml` |
| Sequence-sum CIPS scoring | `@ configs/cips/dapo.toml @ configs/cips/sequence-sum.toml` |

For 4B runs, start the scorer with `--model.name Qwen/Qwen3-4B-Base`. Repeat training with `--inference.seed 0`, `1`, and `2`, using distinct output directories. Asynchronous scheduling and hardware can affect reproducibility. Set `--max-steps 120` for shorter comparisons. For fewer GPUs, `--deployment.num-infer-gpus 1` uses one trainer and one rollout GPU, plus the separate scorer.

Countdown includes fixed, disjoint training/test data (2,500/500 tasks per difficulty). All four mathematics evaluations and Countdown use deterministic verifiers; no external LLM judge or API key is required.

## Evaluate a checkpoint

Serve a saved Hugging Face checkpoint (replace the path with the weights directory actually written by your run):

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync inference \
  --model.name outputs/cips-dapo-seed0/weights/step_240 \
  --model.max-model-len 8192 --server.port 8000
```

In another terminal:

```bash
uv run --no-sync eval @ configs/cips/eval/math500.toml \
  --model outputs/cips-dapo-seed0/weights/step_240 --output-dir outputs/eval/math500
uv run --no-sync python scripts/cips_eval_metrics.py outputs/eval/math500/traces.jsonl \
  --tasks 500 --rollouts 8 --k 1 4
```

Use `aime2024.toml`, `aime2025.toml`, `minerva.toml`, `countdown4.toml`, or `countdown5.toml` for the other benchmarks. AIME has 30 tasks per year, Minerva has 272, and Countdown has 500; these configs use 16 rollouts per task and report `--k 1 8` (use `--k 1 4 8` for Countdown). Average the two equally sized AIME evaluations to obtain the combined AIME result. The metric script checks that all expected tasks and rollouts succeeded and computes `1 − C(n−c,k)/C(n,k)` per task. Aggregate results across the three training seeds; report the sample standard deviation divided by √3 as the standard error.

The public default uses length-normalized scoring and an explicit 2,048-token completion cap. Sequence-sum scoring is available through the overlay above. Changing scoring normalization or generation limits changes the experiment; the public defaults should not be treated as bitwise reproduction of every development run.

## Use your own problem

Implement a [Verifiers taskset](deps/verifiers/skills/create-environments/SKILL.md) with a single-turn prompt, a short canonical answer in `task.data.answer`, and a binary reward named `correct`. Install the taskset, replace `[[orchestrator.train.env]]`, and replace or remove the evaluation environments in a copy of the config. Keep `taskset`, `agent.harness`, and `agent.runtime` together when replacing an environment list.

The model should emit its final answer in `oxed{...}` by default. Set `answer_field`, `correctness_reward`, and `target_template` under `[orchestrator.algo]` for a different task schema or answer format, e.g. `target_template = "<answer>{answer}</answer>"`. TOML literal strings are convenient for backslashes: `target_template = '\boxed{{{answer}}}'` renders a single boxed answer. The braces around the answer are doubled for Python string formatting.

Natural paragraphs are split at blank lines, with a 256-token maximum segment length. A missing peer bank falls back to the group-relative advantage. `cips/scored` and `cips/skipped/*` metrics make unsupported or unparseable completions visible. Inspect these when adapting a new task. Frozen scorer weights must remain fixed throughout training.

## Framework and attribution

This release is based on prime-rl commit [`15f5355f5f42bd0266fdcc025cfede46f6d492c6`](https://github.com/PrimeIntellect-ai/prime-rl/commit/15f5355f5f42bd0266fdcc025cfede46f6d492c6). The [source provenance](PROVENANCE.md) records dependency snapshots and the included fixes. Prime-rl's original examples, documentation, license, and [citation](CITATION.cff) are retained. The upstream README's clone/install commands refer to upstream prime-rl; use the installation instructions above for CIPS.

The added infrastructure includes batched target-span scoring, prefix-cache reuse restricted to tokens before the scored answer, ordered application of asynchronously prepared groups, and the multi-GPU weight-broadcast topology correction. The framework's training dtype defaults are preserved.

See [LICENSE](LICENSE) for prime-rl's Apache-2.0 license and each dependency's own license in `deps/`.
