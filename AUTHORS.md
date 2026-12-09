# Authors

**楊元蓁 (Price Yang)** — author and maintainer of edge-ai-toolkit.

Copyright 2026 楊元蓁 (Price Yang). Licensed under the Apache License,
Version 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Where this attribution appears

The author is recorded in the places that travel with the work, not only in this file.
Paths below describe a full working copy: `results/` and `deliverables/` are produced by
running the pipeline and are not committed.

| Location | What carries it |
|---|---|
| `core/__init__.py` | `__author__`, `AUTHOR`, `PRODUCER`, `provenance()` — the single source used everywhere else |
| Exported models | every `.onnx` gets `producer_name` plus `author` / `copyright` / `toolkit` metadata entries (survives copying the model out of this repo) |
| `results/<run>/summary.json` | `produced_by`, `author` fields |
| `deliverables/<run>/REPORT.md`, `metadata.json` | author line in the report handed in with the model |
| `results/edge_ai_toolkit_report.xlsx` | workbook creator property and a footer line |
| Git history | commit author of every change |
| `tests/test_attribution.py` | fails if the attribution is removed from the code or from a produced artefact |

Note: source code can always be edited by whoever holds a copy — this is attribution, not a technical lock.
Git history and the metadata embedded inside already-produced model files are the durable records.
