#!/bin/sh
# Collect the resource-manager measurement from the QNX machine.
#
#   source ~/qnx800/qnxsdp-env.sh
#   ./runqemu.sh            # the machine must already be up
#   ./run_resmgr_matrix.sh  # writes results/qnx/resmgr.jsonl
#
# Four cells per session - quiet and loaded, each at a low and a high client
# priority - repeated REPEATS times. The server is restarted for each session,
# as everywhere else in this project: a process that has already served 400
# inferences is not a clean place to start the next session's.
#
# Each line gets the session number added to it, so the median across sessions
# can be taken afterwards and a single line always traces back to one run.
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
OUT="${OUT:-$REPO/results/qnx}"
REPEATS="${REPEATS:-3}"
RUNS="${RUNS:-100}"
WARMUP="${WARMUP:-10}"
MODEL="${MODEL:-valiant_joy_int8.onnx}"

mkdir -p "$OUT"
JSONL="$OUT/resmgr.jsonl"

q() { python3 "$HERE/qnxsh.py" --timeout "${1:-600}" "$2"; }

echo "checking the machine answers"
probe=$(q 60 "uname -s" 2>&1 || true)
case "$probe" in
  *QNX*) ;;
  *) echo "the machine is not answering on the console (got: $probe)" >&2
     exit 1 ;;
esac

: > "$JSONL"

s=1
while [ "$s" -le "$REPEATS" ]; do
  echo "session $s/$REPEATS"
  # The on-target script starts the server, runs the four cells and stops it.
  # Lines beginning with # are its own headings and the status reads; the JSON
  # objects are the measurements.
  q 600 "cd /data/vj && RUNS=$RUNS WARMUP=$WARMUP ./measure_resmgr.sh $MODEL" \
    | tr -d '\r' \
    | while IFS= read -r line; do
        case "$line" in
          '{'*) printf '%s\n' "$line" | sed "s/^{/{\"session\":$s,/" >> "$JSONL" ;;
          *) printf '  %s\n' "$line" ;;
        esac
      done
  s=$((s + 1))
done

echo
echo "wrote $JSONL"
echo "rows: $(grep -c . "$JSONL")"
# A line that says priority_inherited is false would make the whole experiment
# meaningless, so it is checked here rather than left to the reader.
bad=$(grep -c '"priority_inherited":false' "$JSONL" || true)
echo "rows where the server did not run at the caller's priority: $bad"
[ "$bad" = 0 ] || { echo "priority inheritance did not hold - stop and look" >&2; exit 1; }
