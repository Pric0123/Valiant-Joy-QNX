#!/bin/sh
# Run the full measurement matrix on the QNX machine and collect it.
#
#   source ~/qnx800/qnxsdp-env.sh
#   ./runqemu.sh          # the machine must already be up
#   ./run_matrix.sh       # writes results/qnx/
#
# Every configuration is measured in its own process, as on the host: a session
# that has already allocated an arena for one model is not a clean place to
# time the next one.
#
# REPEATS sessions per configuration; the analysis takes the median across
# them, and the spread is what says whether a difference is real.
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
OUT="${OUT:-$REPO/results/qnx}"
VMDIR="${VMDIR:-$HOME/qnx_workspace/vm}"
REPEATS="${REPEATS:-3}"
THREADS="${THREADS:-1 4}"
PREPACK="${PREPACK:-on off}"
WARMUP="${WARMUP:-10}"
RUNS="${RUNS:-100}"
MIN_TIME="${MIN_TIME:-2.0}"

mkdir -p "$OUT"
JSONL="$OUT/qnx_bench.jsonl"

q() { python3 "$HERE/qnxsh.py" --timeout "${1:-900}" "$2"; }

# Answer before the matrix starts, not after it finishes. The full matrix is
# 2 models x 2 thread counts x REPEATS sessions; finding out at the end that the
# console was never answering wastes all of it.
echo "checking the machine answers"
probe=$(q 60 "uname -s" 2>&1 || true)
case "$probe" in
  *QNX*) ;;
  *) echo "the machine is not answering on the console (got: $probe)" >&2
     echo "boot it with ./runqemu.sh and check python3 qnxsh.py 'uname -a'" >&2
     exit 1 ;;
esac

: > "$JSONL"

echo "recording what the machine is"
{
  echo "# uname"
  q 60 "uname -a"
  echo "# cpu"
  q 60 "pidin info"
  echo "# qemu"
  # The command line of the process that is actually running, read from the
  # kernel rather than re-derived here: whether these timings had KVM is a fact
  # about that process, and a host-side check of /dev/kvm would only say what a
  # fresh boot *would* get. Everything in results/qnx/ has to trace to the run
  # that produced it.
  if [ -f "$VMDIR/output/qemu.pid" ] &&
     p=$(cat "$VMDIR/output/qemu.pid") &&
     [ -r "/proc/$p/cmdline" ]; then
    echo "pid $p"
    tr '\0' ' ' < "/proc/$p/cmdline"; echo
    if tr '\0' '\n' < "/proc/$p/cmdline" | grep -qx -- '--enable-kvm'; then
      echo "acceleration: KVM"
    else
      echo "acceleration: SOFTWARE EMULATION - timings from this run are not valid"
    fi
  else
    echo "acceleration: UNKNOWN - no readable qemu process, timings unattributable"
  fi
  echo "# host"
  uname -srm
  echo "# onnxruntime"
  echo "1.23.2 (qnx-ports branch qnx-v1.23.2), QNX SDP 8.0 Build 141"
} > "$OUT/target_info.txt" 2>&1
grep -a '^acceleration:' "$OUT/target_info.txt" || true

# Both weight-packing settings. "on" is what any user gets by default; "off"
# adds session.disable_prepacking, which is the workaround for the fp32 Gemm
# defect. Running both means the default and the workaround are measured under
# the same conditions instead of being argued about.
for pp in $PREPACK; do
  for t in $THREADS; do
    for rep in $(seq 1 "$REPEATS"); do
      for m in baseline:ref_baseline_ort1232.bin valiant_joy_int8:ref_valiant_joy_int8_ort1232.bin; do
        name=${m%%:*}; ref=${m##*:}
        echo "  $name  threads=$t  prepack=$pp  session $rep/$REPEATS"
        q 3600 "cd /data/vj && WARMUP=$WARMUP RUNS=$RUNS MIN_TIME=$MIN_TIME PREPACK=$pp ./measure.sh $name.onnx $name $t fixtures/$ref" \
          | grep -a '^{' | sed "s/^{/{\"session\":$rep,/" >> "$JSONL"
      done
    done
  done
done
echo
echo "wrote $JSONL"
grep -c '^{' "$JSONL" | sed 's/^/rows: /'
