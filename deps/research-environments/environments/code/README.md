# Code Tasksets

Standalone code-generation and program-synthesis tasksets.

| Taskset | Description |
| --- | --- |
| [`apps_v1`](apps_v1/) | APPS Python code generation with difficulty filtering and partial or binary hidden-test rewards. |
| [`forth_lang_v1`](forth_lang_v1/) | multi-turn Forth code-execution agent (submit_code/run_code/lookup_doc tools in a sandboxed gforth image), binary reward on hidden test cases. |
| [`humaneval_v1`](humaneval_v1/) | HumanEval with the OpenAI simple-evals prompt and direct in-runtime functional scoring. |
| [`i3_code_v1`](i3_code_v1/) | single-turn code generation scored by running hidden test cases (in-runtime). |
| [`livecodebench_v1`](livecodebench_v1/) | LiveCodeBench competitive-programming code generation (single-turn, in-runtime test-case scoring). |
| [`mbpp_v1`](mbpp_v1/) | MBPP entry-level Python function generation with partial or binary sandboxed test rewards. |
| [`nl2repobench_v1`](nl2repobench_v1/) | generate a Python repo from an NL spec, graded by a hidden pytest suite in a sandbox. |
| [`programbench_v1`](programbench_v1/) | agentic program reconstruction from an opaque reference binary, hidden-test graded in a sandbox. |
| [`scicode_v1`](scicode_v1/) | research-grade scientific Python code generation, graded in a sandbox. |
