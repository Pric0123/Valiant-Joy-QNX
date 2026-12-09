#!/bin/sh
# One pass over the whole thing, paced to be watched rather than read.
#
#   source ~/qnx800/qnxsdp-env.sh
#   ./demo.sh                 # boots the machine and runs everything
#   PAUSE=4 ./demo.sh         # slower, for recording
#
# Every command here is the real one. Nothing is staged and no output is
# printed that the machine did not produce.
#
# The image must already be built: ./build.sh x86_64 && ./mkimage.sh
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
PAUSE="${PAUSE:-3}"

say() {
  printf '\n\033[1m%s\033[0m\n' "$1"
  [ -n "$2" ] && printf '%s\n' "$2"
  sleep 1
}

run() {
  printf '\n\033[2m$ %s\033[0m\n' "$1"
  sh -c "$1"
  sleep "$PAUSE"
}

clear

say "1. The assembler flag the x86_64 port needs" \
   "QNX's as treats '/' as a comment, so MLAS's kernels assemble with the
wrong block sizes. qnx-ports/build-files issue 355; the fix is carried in
patches/0002."
cd /tmp && rm -rf demo_asm && mkdir demo_asm && cd demo_asm
printf '.equ X, 32 / 4\nmov eax, X\n' > div.s
run "ntox86_64-as -msyntax=intel -mnaked-reg div.s -o a.o && ntox86_64-objdump -d -M intel a.o | grep -o 'mov.*'"
run "ntox86_64-as --divide -msyntax=intel -mnaked-reg div.s -o b.o && ntox86_64-objdump -d -M intel b.o | grep -o 'mov.*'"
cd "$HERE"

say "2. The machine" \
   "QNX 8.0, x86_64, booted from an image that carries the models, the
fixtures and the runtime libraries in its data partition. No network device."
run "./runqemu.sh stop >/dev/null 2>&1; ./runqemu.sh"
run "python3 qnxsh.py --wait --timeout 240"
run "python3 qnxsh.py 'uname -a'"

say "3. The compressed model" \
   "Batch 1, one thread, 10 warmup runs, 100 timed runs, median reported.
The verification pass compares every output element against the same ONNX
Runtime release on x86."
run "python3 qnxsh.py \"cd /data/vj && WARMUP=10 RUNS=100 ./measure.sh valiant_joy_int8.onnx valiant_joy_int8 1 fixtures/ref_valiant_joy_int8_ort1232.bin\""

say "4. The uncompressed baseline, same machine, same procedure"
run "python3 qnxsh.py \"cd /data/vj && WARMUP=10 RUNS=100 ./measure.sh baseline.onnx baseline 1 fixtures/ref_baseline_ort1232.bin\""

say "5. The single-operator check that the arithmetic is right" \
   "Generated from stated formulas and recomputed in-process, so this is a
statement about this machine rather than a comparison with another one."
run "python3 qnxsh.py 'cd /data/vj/repro && LD_LIBRARY_PATH=/data/vj/lib ./gemm_repro gemm_n10_k1280.onnx --threads 1 --opt all 2>/dev/null'"

say "Done." "Full matrix: ./run_matrix.sh    Defect sweep: ./run_defect_matrix.sh"
