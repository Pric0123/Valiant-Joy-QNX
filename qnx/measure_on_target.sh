#!/bin/sh
# Runs on the QNX machine. Measures one model and reports memory alongside the
# latency, because QNX does not fill in getrusage's ru_maxrss.
#
#   measure.sh <model.onnx> <label> <threads> <ref.bin>
#
# Memory comes from `pidin mem`, sampled from outside the process while it runs
# and reduced to the maximum seen - the same shape as the host harness, which
# also samples a running process rather than trusting it to report on itself.
# code, data and stack are kept separate: code is dominated by the mapped
# runtime library, data is what the model and its arena actually cost, and a
# single summed number would hide which of the two moved.

cd /data/vj || exit 1

MODEL="$1"
LABEL="${2:-$1}"
THREADS="${3:-1}"
REF="$4"

REFARG=""
[ -n "$REF" ] && REFARG="--ref $REF"

# PREPACK=off adds --no-prepack, which turns off ONNX Runtime's session-level
# rewrite of initializer weights into the GEMM kernel's blocked layout.
PREPACKARG=""
if [ "${PREPACK:-on}" = off ]; then PREPACKARG="--no-prepack"; fi

LD_LIBRARY_PATH=/data/vj/lib ./ort_bench "$MODEL" \
    --label "$LABEL" --threads "$THREADS" \
    --warmup "${WARMUP:-10}" --runs "${RUNS:-100}" \
    --min-time-s "${MIN_TIME:-2.0}" \
    --inputs fixtures/inputs.bin $REFARG $PREPACKARG > /data/vj/last.json 2>/dev/null &
p=$!

peak_code=0
peak_data=0
peak_stack=0
samples=0

while kill -0 "$p" 2>/dev/null; do
  set -- $(pidin -p "$p" mem 2>/dev/null | awk '
    NR==2 {
      c=$6; d=$7; s=$8
      sub(/\/.*$/, "", s)
      if (c ~ /M$/) { sub(/M$/,"",c); c=c*1024 } else { sub(/K$/,"",c) }
      if (d ~ /M$/) { sub(/M$/,"",d); d=d*1024 } else { sub(/K$/,"",d) }
      if (s ~ /M$/) { sub(/M$/,"",s); s=s*1024 } else { sub(/K$/,"",s) }
      printf "%d %d %d\n", c, d, s
    }')
  if [ -n "$1" ]; then
    [ "$1" -gt "$peak_code" ]  && peak_code=$1
    [ "$2" -gt "$peak_data" ]  && peak_data=$2
    [ "$3" -gt "$peak_stack" ] && peak_stack=$3
    samples=$((samples + 1))
  fi
  # Without this the sampler spins on a core and competes with the process it
  # is measuring. 0.1s is the interval the host harness samples at.
  sleep "${SAMPLE_INTERVAL:-0.1}"
done

wait "$p"

sed "s/}\$/,\"qnx_code_kb\":$peak_code,\"qnx_data_kb\":$peak_data,\"qnx_stack_kb\":$peak_stack,\"mem_samples\":$samples,\"mem_source\":\"pidin mem\"}/" /data/vj/last.json
