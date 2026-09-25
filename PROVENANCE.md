# Source provenance

- Framework: PrimeIntellect-ai/prime-rl, `15f5355f5f42bd0266fdcc025cfede46f6d492c6`.
- CIPS and infrastructure: implementation and fixes included in this release.
- Verifiers: PrimeIntellect-ai/verifiers, `d0bb0ffe5326ff9cfff9513c0e046bd0977ac1e0`.
- Renderers: PrimeIntellect-ai/renderers, `bdb96b0c84a307e2b71c6a366c9d718c3ac7fe78`.
- Pydantic config: PrimeIntellect-ai/pydantic-config, `4f5ae373582ceffdbf7e6bd1998c9ad568fcc1ad`.
- Research environments: vendored snapshot from the experiment source, based on PrimeIntellect-ai/research-environments `6a2dee6fcd805f41128dba0024f7073afd496169`, including math/Minerva and fixed Countdown tasks/data.

The dependency directories contain source snapshots, not Git submodules. Their license files are preserved. Vendored package fallback versions are pinned so installation also works outside a Git checkout. The lockfile retains the experiment dependency resolution.

## CIPS additions

- `src/prime_rl/orchestrator/algo/cips.py`: peer answer multisets, paragraph planning, scoring, lagged regression baseline.
- `configs/cips/`: training, model/task overlays, frozen scorer, and final-checkpoint evaluation.
- `scripts/cips_eval_metrics.py`: complete-cohort pass@k evaluation.
- `src/prime_rl/trainer/rl/custom_losses.py`: PPO clipped surrogate.
- `src/prime_rl/inference/vllm/`: compact target-span scoring with exact cached/uncached token alignment.
- `src/prime_rl/inference/patches.py`: target-span-safe KV-cache reads.
- `src/prime_rl/utils/{client,elastic}.py`: batched scoring transport, request deduplication, prefix affinity.
- Orchestrator group worker: overlap scoring I/O and apply group updates in arrival order.
- RL configuration: derive weight-broadcast world size after inference parallelism is resolved.

Experimental alternative algorithms, sweeps, cluster launchers, run artifacts, and private machine paths are excluded from the framework additions.
