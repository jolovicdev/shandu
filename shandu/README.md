# Shandu package

Start at `engine.py`, the public API, then `orchestrator.py`, which drives a run.
[`ARCH.md`](../ARCH.md) explains the design and maps every module.

Three rules hold the layers apart:

- Agents decide, code checks. Quotes, coverage, budgets, and citations are
  verified in plain Python, whatever the model claims.
- Every model call goes through `runtime.models.ModelRuntime.call`, so deadlines,
  metering, and failure handling exist once.
- Everything a run learns is stored as it happens, so any run can be resumed or
  its report rewritten.
