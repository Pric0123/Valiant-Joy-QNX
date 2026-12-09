# QNX 8.0 measurements

Everything here comes from a run of a script in `qnx/`; nothing is hand-entered.

| file | written by | what it is |
|---|---|---|
| `qnx_bench.jsonl` | `qnx/run_matrix.sh` | one JSON object per measured session, every knob echoed |
| `target_info.txt` | `qnx/run_matrix.sh` | the machine, and the command line of the QEMU process that produced the rows |
| `gemm_defect.csv` | `qnx/run_defect_matrix.sh` | the single-operator arithmetic check, swept over shape, operator, batch, weight source and packing |

## Environment

QNX 8.0.0, SDP 8.0 Build 141, x86_64 target. ONNX Runtime 1.23.2, built by the
`qnx-ports` recipe from branch `qnx-v1.23.2`, with `qnx/patches/0002` applied -
without it the runtime's fp32 GEMM kernels are miscompiled, see below. QEMU
with KVM, `--cpu host`, 4 vCPU, 2048 MB, on a 13th Gen Intel Core i7-13620H.
Batch 1, EuroSAT 224x224 tiles, 10 warmup runs, 100 timed runs, three sessions
per configuration, median of the per-session p50 reported.

`prepack` is ONNX Runtime's session-level rewrite of initializer weights into
the GEMM kernel's blocked layout. `on` is the default any user gets; `off` sets
`session.disable_prepacking`. Both are measured because the second was the
application-side stopgap before the build was fixed.

## Latency and memory

Median over three sessions. `vs x86` compares the full output tensor of all 16
tiles against the same ONNX Runtime release on x86.

| model | prepack | threads | p50 (ms) | session spread | code (KB) | data (KB) | argmax | max abs diff |
|---|---|---|---|---|---|---|---|---|
| baseline fp32 | on | 1 | **8.535** | 8.467 - 8.573 | 39,936 | 54,272 | 16/16 | **0** |
| baseline fp32 | on | 4 | 7.479 | 7.392 - 8.670 | 39,936 | 55,296 | 16/16 | **0** |
| baseline fp32 | off | 1 | 8.672 | 8.580 - 8.987 | 39,936 | 44,032 | 16/16 | 1.9e-06 |
| baseline fp32 | off | 4 | 7.371 | 7.274 - 7.377 | 39,936 | 44,032 | 16/16 | 1.9e-06 |
| valiant_joy_int8 | on | 1 | **2.148** | 2.108 - 2.157 | 39,936 | 21,504 | 16/16 | **0** |
| valiant_joy_int8 | on | 4 | 3.012 | 3.005 - 3.258 | 39,936 | 22,528 | 16/16 | **0** |
| valiant_joy_int8 | off | 1 | 3.033 | 2.989 - 3.038 | 39,936 | 22,528 | 16/16 | **0** |
| valiant_joy_int8 | off | 4 | 4.024 | 3.969 - 4.079 | 39,936 | 23,552 | 16/16 | **0** |

In the default configuration, single thread:

- latency **8.535 ms -> 2.148 ms, 3.97x**
- resident data **54,272 KB -> 21,504 KB, 2.52x**
- every element of every output tensor **bit-identical** to x86, for both models

Three further readings the table supports:

**More threads is not faster for the compressed model.** 2.148 ms at one
thread, 3.012 ms at four. The fp32 model has enough work to pay for the thread
pool (8.535 -> 7.479 ms); the int8 model does not. On a four-core target the
useful setting for this model is one intra-op thread.

**Weight pre-packing is worth 41% to the int8 model.** 2.148 ms against 3.033
ms. It costs 10 MB of resident data in the fp32 case, where it buys nothing.

**The gain holds at the worst run, not just the median.** Taking the slowest
of the 100 timed runs in a session and the median of that across sessions:
12.492 ms against 3.171 ms, **3.94x**, beside 3.97x at the median and 4.18x at p90.
The worst-to-median ratio is 2.02 for the fp32 model and 3.04 for the int8 one,
so this says the compressed model is faster everywhere in the distribution that
was measured - not that it is steadier.

**Pre-packing is also the more faithful path.** With it the fp32 model matches
x86 exactly; without it the result differs by 1.9e-06, which is the unpacked
kernel accumulating in a different order. The compressed model is exact either
way.

## The single-operator check

`gemm_defect.csv` runs one `Gemm` or `MatMul` per row and compares it against
the same product recomputed in-process. Every tensor is a dyadic rational
generated from a stated formula, so a correct implementation is bit-exact on
any IEEE-754 machine; `bias_only` counts output elements that came back exactly
equal to `bias[n]`, which is what an output column that was never written looks
like.

With `qnx/patches/0002` applied: **34 rows, 0 elements missing**, across output
widths 1 to 32, reduction lengths 64 to 1280, batches 1 to 8, `Gemm` and
`MatMul`, weights as initializers and as run-time inputs, pre-packing on and
off.

### What the patch is for

QNX's x86_64 GNU assembler treats `/` as the start of a comment unless
`--divide` is passed. MLAS computes its kernel element counts by division:

```asm
        .equ    .LFgemmXmmElementCount, 16 / .LFgemmElementSize
```

so without the flag those constants assemble as 16, 32 and 64 instead of 4, 8
and 16, and every AVX and FMA3 SGEMM kernel is built with the wrong block size.
Models load and run without error; only the numbers are wrong. Reported and
diagnosed in [qnx-ports/build-files#355](https://github.com/qnx-ports/build-files/issues/355),
which is where the fix comes from.

On this toolchain:

```
$ printf '.equ X, 32 / 4\nmov eax, X\n' > div.s
$ ntox86_64-as          -msyntax=intel -mnaked-reg div.s -o a.o   # mov eax,0x20
$ ntox86_64-as --divide -msyntax=intel -mnaked-reg div.s -o b.o   # mov eax,0x8
GNU assembler (GNU Binutils) 2.43.0 20240804 [STABLE qnx800]
```

Run against a runtime built without the flag, the same sweep reports 15 of 34
rows losing output elements: widths 1 to 8 correct, 10, 12, 16 and 32 losing 4,
8, 16 and 24, unchanged by the reduction length, the operator, the optimization
level or the thread count. At batch 1 `session.disable_prepacking` avoids it
from the application side; at batch above 1 the kernel packs its weight per
call and nothing short of the rebuild helps.

## The model as a resource manager

`resmgr.jsonl` is written by `qnx/run_resmgr_matrix.sh`, which drives
`qnx/measure_resmgr.sh` on the target.

Cross-compiling a benchmark shows the model runs. It says nothing about how an
inference service should be built on this operating system. On QNX a service
other programs call is a resource manager: it owns a path, it answers the same
`open`/`read`/`devctl` messages a device driver answers, and callers reach it
with ordinary file calls instead of linking a library. `qnx/edgeai_resmgr.cpp`
serves the compressed model at `/dev/edgeai`; `qnx/edgeai_client.cpp` calls it
and links no runtime at all.

That shape has a property worth measuring. A `devctl` is a `MsgSend`, and QNX
runs the receiving thread at the sending thread's priority for the duration of
the message. So the server needs no knowledge of priorities: a caller that
matters runs the model at its own priority, through one server and one resident
copy of the weights.

Four cells, three sessions, median of the per-session figures. The load is four
threads spinning on every core at priority 10 - the low client's own priority,
so both cells finish. The server is started at the default priority and is
never told any of this.

| cell | client priority | server ran at | median (ms) | p90 | p99 | worst |
|---|---|---|---|---|---|---|
| quiet machine | 10 | 10 | 2.270 | 2.342 | 2.548 | 2.921 |
| quiet machine | 50 | 50 | 2.287 | 2.380 | 2.652 | 3.001 |
| every core loaded | 10 | 10 | 3.983 | 4.988 | 6.049 | 6.984 |
| every core loaded | 50 | 50 | **2.265** | 2.354 | 2.452 | 2.565 |

Times are the client's full round trip - message out, inference, reply back -
because that is what a caller waits for. The server's own time around
`Session::Run` is in the same rows as `srv_ms_p50`.

- With every core occupied, the priority-50 caller sees **2.265 ms**, against
  **3.983 ms** for the priority-10 caller: **1.76x**. At p99 it is 2.452 against
  6.049, **2.47x**; at the worst observed run, 2.565 against 6.984, **2.72x**.
- The priority-50 caller under full load is within 1.0% of the same caller on
  an idle machine (2.287 ms), and its worst observed run is **lower** than the
  idle machine's (2.565 against 3.001 ms) - at that priority nothing left on the
  machine can take the core away part-way through an inference.
- `priority_inherited` is true in all 12 rows: the serving thread's own
  priority, read inside the handler, equalled the caller's every time.
  `qnx/run_resmgr_matrix.sh` fails if any row says otherwise.

The same two programs build for `aarch64le` from the same tree.
