#!/bin/sh
# Runs on the QNX target. Measures what a client's own priority does to the
# latency it sees from the /dev/edgeai resource manager.
#
#   cd /data/vj && ./measure_resmgr.sh [model.onnx]
#
# Four cells, one server, one loaded copy of the weights:
#
#   quiet machine, client at priority 10
#   quiet machine, client at priority 50
#   four spinning threads at priority 10, client at priority 10
#   four spinning threads at priority 10, client at priority 50
#
# The load is placed at the low client's own priority so both cells finish: at
# equal priority they share the cores round-robin, and at priority 50 the
# client preempts the load outright. The server is started once, at the default
# priority, and is never told about any of this - the serving thread runs at
# whatever priority the caller had, because a devctl is a message send and QNX
# hands the receiver the sender's priority for the duration of the message.
#
# One JSON object per cell on stdout.
set -e

cd "$(dirname "$0")"

MODEL="${1:-valiant_joy_int8.onnx}"
RUNS="${RUNS:-100}"
WARMUP="${WARMUP:-10}"
LOW="${LOW:-10}"
HIGH="${HIGH:-50}"
HOG_PRIO="${HOG_PRIO:-$LOW}"
HOG_SECONDS="${HOG_SECONDS:-25}"

export LD_LIBRARY_PATH=/data/vj/lib

[ -f "$MODEL" ] || { echo "no model: $MODEL" >&2; exit 1; }

./edgeai_resmgr "$MODEL" --inputs fixtures/inputs.bin --threads 1 2>/tmp/resmgr.log &
SRV=$!

cleanup() {
  kill "$SRV" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# The server has to load and optimize the graph before it attaches the path, so
# wait for the path rather than for a fixed number of seconds.
i=0
while [ ! -e /dev/edgeai ]; do
  i=$((i + 1))
  if [ "$i" -gt 40 ]; then
    echo "resmgr did not attach /dev/edgeai" >&2
    cat /tmp/resmgr.log >&2
    exit 1
  fi
  sleep 1
done

echo "# /dev/edgeai"
cat /dev/edgeai
echo "# ls"
ls -l /dev/edgeai

echo "# quiet machine"
./edgeai_client --prio "$LOW"  --runs "$RUNS" --warmup "$WARMUP" --label "quiet_prio$LOW"
./edgeai_client --prio "$HIGH" --runs "$RUNS" --warmup "$WARMUP" --label "quiet_prio$HIGH"

echo "# under load: spinning threads on every core at priority $HOG_PRIO"
for P in "$LOW" "$HIGH"; do
  ./edgeai_client --hog "$HOG_SECONDS" --prio "$HOG_PRIO" 2>/dev/null &
  HOG=$!
  sleep 2
  ./edgeai_client --prio "$P" --runs "$RUNS" --warmup "$WARMUP" --label "loaded_prio$P"
  kill "$HOG" 2>/dev/null || true
  wait "$HOG" 2>/dev/null || true
  sleep 1
done

echo "# served"
cat /dev/edgeai
