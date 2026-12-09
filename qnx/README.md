# Running the compressed model on QNX 8.0

This directory takes the two ONNX files the compression pipeline produces and
runs them on QNX, the real-time operating system used in automotive, medical
and industrial systems. Nothing about the models changes on the way: the same
bytes that are measured on an x86 laptop and on a Qualcomm QCS6490 are the
bytes that run here.

**Software under test:** QNX Software Development Platform 8.0, baseline
`8.0 Build 141`. ONNX Runtime 1.23.2, cross-compiled from the
[qnx-ports](https://github.com/qnx-ports) recipe, branch `qnx-v1.23.2`.
Target architectures `x86_64` and `aarch64le`.

---

## What is here

| File | What it does |
|---|---|
| `ort_bench.cpp` | The measurement program that runs on QNX. Fixed warmup, fixed number of timed runs, median reported, every setting echoed into the JSON it prints. |
| `build.sh` | Cross-compiles the benchmark, the reproducer and the resource manager with `q++`, for `x86_64` or `aarch64le`. The architecture is the argument. |
| `make_fixtures.py` | Builds `fixtures/`: validation tiles as raw float32, plus the outputs this machine computes for them. |
| `make_refs.py` | Recomputes the reference outputs with whichever ONNX Runtime release the interpreter has, naming the file after that release. |
| `mkimage.sh` | Builds a QNX image with the benchmark, the models, the fixtures and the runtime libraries already in its data partition. |
| `runqemu.sh` | Boots that image under QEMU, detached, with the serial console on a TCP socket and no network device. Reads the architecture out of the image and picks the emulator, machine model and virtio bus to match. |
| `qnxsh.py` | Runs a command on the machine's serial console and prints what it said. |
| `measure_on_target.sh` | Runs on QNX. Measures one model and samples its memory from outside the process, because QNX does not fill in `getrusage`'s `ru_maxrss`. |
| `run_matrix.sh` | The full measurement matrix - both models, both thread counts, both weight-packing settings, three sessions each - into `results/qnx/`. |
| `run_defect_matrix.sh` | The fp32 `Gemm` defect below, swept over shape, operator, batch, weight source and packing, into `results/qnx/gemm_defect.csv`. |
| `edgeai_resmgr.cpp` | The model served as a QNX resource manager at `/dev/edgeai`: loaded once, answering `read()` and `devctl()`, so callers reach it the way they reach a device driver. |
| `edgeai_client.cpp` | A caller for it, over `open`/`devctl`. Links no ONNX Runtime - the whole point of putting the model behind a path. Also carries the `--hog` mode that supplies the competing load. |
| `edgeai.h` | The `devctl` ABI the two share. |
| `measure_resmgr.sh` | Runs on QNX. Four cells: quiet and loaded, each at a low and a high client priority, through one server. |
| `run_resmgr_matrix.sh` | Three sessions of that, into `results/qnx/resmgr.jsonl`. Exits non-zero if any row shows the server not running at the caller's priority. |
| `repro/` | Single-op models and a self-contained runner for that defect, in a form that can be sent upstream. |
| `patches/` | Fixes to the upstream port, in a form that can be sent back to it. |

## Why the measurement carries its own reference outputs

`fixtures/` holds sixteen tiles of the supplied validation split as raw
float32, together with the logits an x86 build produces for them. `ort_bench
--ref` compares the QNX outputs against that file element by element and
reports the largest absolute difference, how many of the 160 values differ, and
how many of the sixteen predicted classes agree.

This turns "it runs on QNX" from an assertion into a measurement. A screenshot
of a program printing numbers shows that a program printed numbers; a reference
file says whether they are the right ones.

Reference files are named after the release that produced them
(`ref_<model>_ort1232.bin`), because comparing a QNX run against an x86 run of
a *different* release would confound two things at once.

## Build and run

Prerequisites: QNX SDP 8.0 installed on a Linux host (the ports are supported
from Linux only), `cmake`, `ninja-build`, `qemu-system-x86`, and a writable
`/dev/kvm`.

```sh
# 1. The ONNX Runtime port and its dependencies
mkdir -p ~/qnx_workspace && cd ~/qnx_workspace
git clone https://github.com/qnx-ports/build-files.git
git clone -b qnx-v1.23.2 https://github.com/qnx-ports/onnxruntime.git
cd onnxruntime && git submodule update --init --depth 1 && cd ..

# Three fixes the upstream recipe needs: two for a machine with no passwordless
# sudo and a mix of make versions, and one for the x86_64 assembler, without
# which the runtime computes fp32 Gemm incorrectly. See the two sections below.
patch -p1 -d build-files < /path/to/qnx/patches/0001-flatbuffers-host-install-root.patch
patch -p1 -d build-files < /path/to/qnx/patches/0002-onnxruntime-x86_64-asm-divide.patch
mkdir -p shim && ln -sf ~/qnx800/host/linux/x86_64/usr/bin/make shim/gmake

source ~/qnx800/qnxsdp-env.sh
export PATH=~/qnx_workspace/shim:$PATH
export CMAKE_GENERATOR_MAKE_PROGRAM=~/qnx_workspace/shim/gmake

JLEVEL=6 ./build-files/ports/onnxruntime/install_all.sh
JLEVEL=4 make -C build-files/ports/onnxruntime install -j4

# 2. The benchmark, the image, the machine
cd /path/to/qnx
./build.sh x86_64
./mkimage.sh
./runqemu.sh

# 3. Measure
python3 qnxsh.py "cd /data/vj && LD_LIBRARY_PATH=/data/vj/lib ./ort_bench \
    valiant_joy_int8.onnx --label valiant_joy_int8 --threads 1 \
    --warmup 10 --runs 100 \
    --inputs fixtures/inputs.bin --ref fixtures/ref_valiant_joy_int8_ort1232.bin"
```

`ort_bench` prints one JSON object:

```json
{"label":"valiant_joy_int8","platform":"qnx","threads":1,"spin":false,
 "prepack":"on","warmup":10,"runs":100,"untimed_tail_runs":857,"window_s":2.001,
 "min_time_s":2.000,"fixture_tiles":16,"timed_on_tile":0,
 "latency_ms_p50":2.1364,"peak_rss_kb":0,"ort_version":"1.23.2",
 "verify_max_abs_diff":0,"verify_argmax_match":16,"verify_elems_differing":0,
 "verify_elems_total":160}
```

`fixture_tiles` is how many tiles the verification pass ran; `timed_on_tile` is
the one the timed loop used, because cycling inputs would time a cold cache on
every call and the QNX row would stop being comparable with the x86 and QCS6490
rows beside it. `untimed_tail_runs` are inferences made after the timed ones
purely to carry the window past `min_time_s`, which is what gives the external
memory sampler and the coarse OS counters something to see. `peak_rss_kb` is
zero because QNX does not fill in `getrusage`'s `ru_maxrss`; `measure.sh`
samples `pidin mem` from outside the process instead and appends
`qnx_code_kb`, `qnx_data_kb` and `qnx_stack_kb`.

## The model as a resource manager

Cross-compiling a benchmark shows the model runs. It says nothing about how an
inference service should be built here. On QNX a service other programs call is
a resource manager: it owns a path, it answers the same `open`/`read`/`devctl`
messages a device driver answers, and callers reach it with ordinary file calls
rather than by linking a library.

```
$ ./edgeai_resmgr valiant_joy_int8.onnx --inputs fixtures/inputs.bin &
$ cat /dev/edgeai
model valiant_joy_int8.onnx
ort 1.23.2
tiles 16
load_ms 47.309
served 0
$ ./edgeai_client --prio 50 --runs 100
{"label":"prio50",...,"server_priority":50,"priority_inherited":true,...}
```

The shape has one property worth measuring. A `devctl` is a `MsgSend`, and QNX
runs the receiving thread at the sending thread's priority for the duration of
the message. So the server needs no knowledge of priorities at all: a caller
that matters runs the model at its own priority, through one server and one
resident copy of the weights. `edgeai_resmgr` reads both numbers inside the
handler - the sender's, out of `ctp->info.priority`, and its own, out of
`pthread_getschedparam` - and returns them in the reply, so the claim is in
every row rather than in the prose.

`measure_resmgr.sh` puts that under load. The numbers, and what they support,
are in [`../results/qnx/README.md`](../results/qnx/README.md).

Two implementation notes for anyone reading the source:

- `<sys/iofunc.h>` has to be included before anything that pulls in
  `<sys/resmgr.h>`, or `RESMGR_OCB_T` resolves to `void` and every handler
  loses its open control block. `<sys/dispatch.h>` pulls it in, so include
  order is load-bearing.
- `THREAD_POOL_PARAM_T` must be defined to `union _dispatch_context` before
  `<sys/dispatch.h>`. Without it the pool's callback types are declared over
  `void`, and C++ will not assign the dispatch functions to them.

## Two things the port needs

Both are properties of the upstream recipe rather than of this project, and
both are written up in `patches/` in a form that can be sent back to it.

**The flatbuffers host build asks for `sudo`.** That port builds `flatc` twice,
once for the target and once for the build host, and the host half inherits
`INSTALL_ROOT ?= $(INSTALL_ROOT_$(OS))`. For `OS=nto` that resolves to
`$QNX_TARGET`; for the host build `OS` is `linux`, nothing defines
`INSTALL_ROOT_linux`, and the variable expands to the empty string. The recipe
then tests `[ -w "/" ]`, finds the root directory unwritable, and falls back to
`sudo make install`. Defaulting it to a staging directory under the port fixes
it without touching the target install. Nothing downstream reads the installed
host `flatc` — `common.mk` points `HOST_FLATC_PATH` at the build tree.

**Two GNU make versions disagree about jobservers.** After `qnxsdp-env.sh`, the
`make` on `PATH` is the SDP's GNU Make 4.4.1, which hands work to sub-makes
through a FIFO jobserver. CMake's host sub-build in the flatbuffers port picks
`/usr/bin/gmake`, which on Ubuntu 24.04 is GNU Make 4.3 and only understands
the older file-descriptor protocol:

```
gmake[2]: *** internal error: invalid --jobserver-auth string 'fifo:/tmp/GMfifo28624'.
```

Putting a `gmake` that *is* 4.4.1 first on `PATH` makes both ends speak the
same protocol. `CMAKE_GENERATOR_MAKE_PROGRAM` covers the case where a stale
`CMakeCache.txt` has already recorded the absolute path of the other one.

## A third thing it needs, which does not fail the build

QNX's x86_64 GNU assembler treats `/` as the start of a comment unless
`--divide` is passed. MLAS computes its kernel element counts by division, in
`onnxruntime/core/mlas/lib/x86_64/FgemmKernelCommon.h`:

```asm
        .equ    .LFgemmXmmElementCount, 16 / .LFgemmElementSize
```

Without the flag those constants assemble as 16, 32 and 64 instead of 4, 8 and
16, so every AVX and FMA3 SGEMM kernel is built with the wrong block size.
Nothing fails: the model loads, runs, and returns wrong numbers. A fp32 `Gemm`
wider than eight output columns comes back holding the bias term alone in part
of its output, the same value for every input. On a MobileNetV2 classifier that
is four of the ten logits and the predicted class changes on fourteen of
sixteen tiles.

This is [qnx-ports/build-files#355](https://github.com/qnx-ports/build-files/issues/355),
where it was reported and diagnosed. `patches/0002` carries the fix here until
it lands upstream. On this toolchain:

```sh
printf '.equ X, 32 / 4\nmov eax, X\n' > div.s
ntox86_64-as          -msyntax=intel -mnaked-reg div.s -o a.o   # mov eax,0x20
ntox86_64-as --divide -msyntax=intel -mnaked-reg div.s -o b.o   # mov eax,0x8
```

`repro/` reduces the consequence to one operator. Every tensor is a dyadic
rational generated from a stated formula, so a correct implementation is
bit-exact on any IEEE-754 machine, and `repro/gemm_repro.cpp` recomputes the
same product in-process - which makes each row a statement about one machine
rather than a comparison between two.

```sh
python3 repro/make_gemm_models.py        # models/ and expected.json
./build.sh x86_64                        # builds repro/gemm_repro.x86_64 too
./mkimage.sh && ./runqemu.sh
./run_defect_matrix.sh                   # results/qnx/gemm_defect.csv
```

With the patch: 34 rows, zero missing output elements, across widths 1 to 32,
reduction lengths 64 to 1280, batches 1 to 8, both operators, weights as
initializers and as run-time inputs. Without it, 15 of those 34 rows lose
elements.

A binary that cannot be rebuilt has one way out at batch 1, which keeps the
runtime off the packed kernels:

```cpp
so.AddConfigEntry("session.disable_prepacking", "1");
```

`ort_bench --no-prepack` and `gemm_repro --no-prepack` set it. At batch above 1
the kernel packs its weight per call and the setting does not reach it, so it
is a stopgap rather than a fix. On a correctly built runtime it is not needed,
and `results/qnx/README.md` shows it is also slightly less faithful: pre-packed,
the fp32 model matches x86 exactly; unpacked, it differs by 1.9e-06.

## Why the virtual machine is configured the way it is

**No network device at all.** `mkqnximage`'s own `runimage` attaches the guest
to a host bridge, which needs a setuid `qemu-bridge-helper`, `brctl`, and a
`dnsmasq` serving DHCP on that bridge - root-owned host setup for a guest whose
measurement reads only local files. `runqemu.sh` gives the machine no network
interface, so nothing is listening on the host's behalf while it runs; `NET=1`
adds a user-mode interface with an ssh forward bound to loopback for anyone who
wants one.

**The payload is in the image, not copied over the network.** The stock image
has no `sshd`, so `mkimage.sh` puts the benchmark, the models, the fixtures and
the ONNX Runtime libraries into the data partition through `mkqnximage`'s
`data_files.custom` hook. A measurement that reads local files needs no network
stack in the guest at all.

**The serial console is a TCP socket.** `qnxsh.py` can then both read it and
type into it, which is how the machine is driven without `sshd`.

**KVM is required for any timing.** Without a writable `/dev/kvm` QEMU emulates
every instruction, and `runqemu.sh` says so in its banner. The difference is
not a matter of degree: the FP32 baseline measures 3.5 ms per inference on an
x86 laptop and 35,417 ms under software emulation, four orders of magnitude
apart. Numbers from an unaccelerated boot say nothing about QNX and are not
reported.
