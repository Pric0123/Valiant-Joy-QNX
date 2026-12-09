# Valiant Joy

A compressed land-cover classifier, and the host tooling that cross-compiles it, images
it, runs it and measures it on QNX 8.0 — where it is served as a resource manager at
`/dev/edgeai`, so a caller reaches the model with `open()` and `devctl()` and links no
runtime at all.

The toolkit half takes a trained model and produces compressed versions across a sweep of
settings, measures each one on real hardware, and plots the accuracy-versus-cost frontier
so you pick the trade-off for your deployment. `Valiant Joy` is the model that sweep
selected: `release/valiant_joy_int8.onnx`.

**[Open the interactive results explorer →](https://pric0123.github.io/Valiant-Joy-QNX/)**

---

## Results

EuroSAT 10-class land-cover classification, MobileNetV2. Baseline is the distilled
student model we were given as the starting point, measured by us under the same
conditions as the final model.

|                       | Baseline | Submitted | Result                    |
| --------------------- | -------- | --------- | ------------------------- |
| Accuracy              | 99.09%   | 97.15%    | 98.04% of baseline retained |
| Model size            | 8.77 MB  | 0.60 MB   | **14.51× smaller**        |
| Parameters            | 2.24 M   | 0.40 M    | 5.58× fewer               |
| MACs                  | 0.326 G  | 0.080 G   | 4.10× fewer               |
| Latency (x86 CPU)     | 3.50 ms  | 1.12 ms   | 3.13× faster              |
| Peak RAM              | 78.9 MB  | 62.1 MB   | 1.27× less                |
| Energy per inference  | 0.218 J  | 0.071 J   | 3.07× less                |

### On the target hardware

Dragonwing RB3 Gen 2 Vision Kit (Qualcomm QCS6490), ONNX CPU, profiled through Qualcomm
AI Hub, job IDs `jp3o60znp` and `jprxwv90p`.

|              | Baseline | Submitted | Result           |
| ------------ | -------- | --------- | ---------------- |
| Latency      | 27.97 ms | 3.13 ms   | **8.94× faster** |
| Peak memory  | 32.33 MB | 19.45 MB  | 1.66× less       |

The board gains 8.94× from the same two files that gain 3.13× on the laptop. Compression
returns more on constrained hardware than on a desktop-class core.

### On QNX 8.0

Cross-compiled from the official qnx-ports ONNX Runtime 1.23.2 recipe and measured on the
target. Batch 1, one thread, three sessions per configuration, median of the per-session
medians.

|                      | Baseline | Submitted | Result           |
| -------------------- | -------- | --------- | ---------------- |
| Latency              | 8.535 ms | 2.148 ms  | **3.97× faster** |
| Worst observed run   | 12.49 ms | 3.171 ms  | 3.94× faster     |
| Resident data        | 53.0 MB  | 21.0 MB   | 2.52× less       |

Every element of every output tensor — 160 of them, 16 validation tiles by 10 classes —
is bit-identical to the result the same ONNX Runtime release produces on x86. Not close:
equal.

### The model as a resource manager

`qnx/edgeai_resmgr.cpp` attaches the model to `/dev/edgeai` and answers `open`, `read` and
`devctl` the way a device driver does. A `devctl` is a `MsgSend`, and QNX runs the serving
thread at the *caller's* priority for the duration of the message. With four threads
spinning on every core:

| client priority | p50      | p99      | worst    |
| --------------- | -------- | -------- | -------- |
| 10              | 3.983 ms | 6.049 ms | 6.984 ms |
| 50              | 2.265 ms | 2.452 ms | 2.565 ms |

Same server, same resident weights, and the server was never told about priorities. The
priority-50 caller under full load stays within 1.0% of its own idle-machine median, and
its worst observed run is lower than the idle machine's.

Build, image, boot and measurement scripts are in [`qnx/`](qnx/README.md); the numbers and
the raw per-run records are in [`results/qnx/`](results/qnx/README.md).

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

```bash
# baseline measurement table (under 5 minutes on CPU)
python scripts/measure.py --task classification --quick

# full sweep plus the Pareto front
python scripts/sweep.py --config configs/classification.yaml

# measure a model file you already have
python scripts/measure.py --task classification --model your_model.onnx
```

The first run downloads the dataset to `data/` and pretrained weights to `weights/`.
After that everything runs offline. It uses a GPU if one is present and the CPU
otherwise.

---

## How it works

1. **Structured channel pruning.** Removes whole convolution channels rather than
   scattered weights, so the speedup holds on hardware without sparse kernels.

2. **Batch-norm recalibration.** Pruning invalidates the batch-norm statistics.
   Recalibrating them before fine-tuning recovers most of the pruning loss at negligible
   compute cost.

3. **Knowledge-distillation recovery.** Fine-tunes the pruned student against the
   full-size teacher (T=4, α=0.7). On the submitted configuration this is worth
   **+7.8 points on the weakest class** compared with recovering on hard labels alone.

4. **Static INT8 quantization.** Per-channel weight quantization in QDQ format,
   calibrated on a held-out split, exported to ONNX.

Selection is on the **weakest of the ten per-class recalls**, not the mean. Aggregate
accuracy hides which class pays; the explorer shows the per-class breakdown for every
configuration in the sweep.

---

## Repository layout

```
core/          compression and measurement, no task-specific code
adapters/      datasets, models and metrics, one module per task
configs/       per-task YAML: sweep grid, scoring weights, hardware profile
scripts/       command-line entry points
release/       the released model: ONNX files, metrics, report, figures
tests/         including the test that enforces the core/adapters boundary
index.html     the interactive results explorer
LICENSE        Apache 2.0; NOTICE sets out what it does and does not cover
```

`core/` contains no task-specific code. Datasets, models and metrics live in `adapters/`,
and `tests/test_core_is_task_agnostic.py` enforces the boundary automatically, so a new
task requires one new adapter and no change to the compression pipeline.

---

## Measurement conditions

Every reported figure traces to the CSV of the run that produced it.

- 13th Gen Intel Core i7-13620H, 16 GB, Windows 11
- CPU-only ONNX Runtime 1.30.0, 4 intra-op threads
- Machine otherwise idle, on AC power, one measurement at a time
- Medians over repeated sessions
- Train and validation splits disjoint; the split file is `val_split.json`
- Energy via CodeCarbon in TDP-estimate mode, labelled as such wherever it appears

**Runtime versions are pinned deliberately.** An INT8 speedup belongs to the model, the
hardware and the runtime release together: a sweep of ONNX Runtime releases 1.16 through
1.30 across 38 unchanged model files found that a single-release upgrade moves a file's
latency by 7% or more in 10–16% of cells, with the files and the hardware unchanged. One
mechanism is localised exactly: element size sets the width of the block a `Transpose`
moves, and from release 1.24 a routing change sends two-byte blocks to a multi-threaded
transpose. A benchmark that does not pin its runtime version reports a number that cannot
be reproduced.

---

## Qualcomm AI Hub profiling

On-device profiling is optional and needs an API token, read from the environment
variable `QAIHUB_API_TOKEN` or from `~/.qai_hub/client.ini`. The token is never written
to code, config or git.

```bash
python scripts/aihub_profile.py --check          # verifies everything that needs no network
python scripts/aihub_profile.py --list-devices
```

---

## Credits

- **Dataset:** EuroSAT (Helber et al.), 27,000 Sentinel-2 patches, 10 land-cover classes,
  used under its original licence.
- **Architectures:** MobileNetV2 and ResNet-50 from torchvision. The distilled MobileNetV2
  student used as the baseline was supplied with the benchmark task, not trained by us.
- **AI assistance:** Claude (Anthropic) was used during development for code review,
  refactoring and documentation drafting. Experimental design, measurement procedure and
  interpretation of results are the authors' own.

See [AUTHORS.md](AUTHORS.md).

---

## Licence

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 楊元蓁 (Price Yang).

The licence covers the source code. The released model files in `release/` derive
from a baseline supplied with the benchmark task, and the EuroSAT dataset and the
torchvision architectures carry their own terms; [NOTICE](NOTICE) sets out which
is which.
