# Release validation

- 34 focused tests passed: CIPS math and token assignment, scorer transport, vLLM target spans and cache boundaries, and ordered concurrent group processing.
- Differential comparison against the experiment implementation: 4,032 token advantages across 32 groups matched exactly with length normalization enabled in both implementations. Included tagged/untagged reasoning, repeated answers, empty peer banks, mixed/uniform groups, and coefficient warmup.
- Both clipped-surrogate loss tests passed on CPU.
- All seven documented training config combinations, the scorer config, and all six final-checkpoint evaluation configs parsed and validated.
- The DAPO `rl --dry-run` command completed and derived a two-worker inference broadcast group.
- Fixed Countdown data: 2,500 training and 500 test tasks at each published difficulty (4 and 5), with no overlapping number multisets.
- `uv lock --check --offline` passed. Frozen installation planning passed for the framework, all extras, and required tasksets.
- Pydantic-config, Renderers, and Verifiers wheels built successfully from the vendored source directories without submodule Git metadata.
- Changed Python code passed Ruff; source and TOML syntax checks passed. Trainer configuration, including training dtype defaults, matches the upstream base byte for byte.

GPU inference and end-to-end training were not run: the validation host has no NVIDIA runtime. Frozen installation was checked with `uv sync --dry-run`; the complete CUDA dependency environment was not installed afresh.

Focused tests (after installation):

```bash
uv run --no-sync pytest --noconftest tests/unit/orchestrator/test_cips.py tests/unit/utils/test_client.py tests/unit/inference/test_serving_tokens.py tests/unit/orchestrator/test_orchestrator_setup.py -q
```
