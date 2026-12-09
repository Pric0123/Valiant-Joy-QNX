#!/bin/sh
# Characterise the fp32 Gemm output-column defect on the QNX machine.
#
#   source ~/qnx800/qnxsdp-env.sh
#   ./runqemu.sh                 # the machine must already be up
#   ./run_defect_matrix.sh       # writes results/qnx/gemm_defect.csv
#
# Every model is a single Gemm or MatMul built by repro/make_gemm_models.py
# from stated formulas, and repro/gemm_repro.cpp recomputes the same product
# in-process - so a row of this table is a statement about one machine, not a
# comparison between two.
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
OUT="${OUT:-$REPO/results/qnx}"
THREADS="${THREADS:-1}"
PREPACK="${PREPACK:-on off}"

mkdir -p "$OUT"
CSV="$OUT/gemm_defect.csv"

q() { python3 "$HERE/qnxsh.py" --timeout "${1:-300}" "$2"; }

probe=$(q 60 "uname -s" 2>&1 || true)
case "$probe" in
  *QNX*) ;;
  *) echo "the machine is not answering on the console (got: $probe)" >&2; exit 1 ;;
esac

# The model list comes from what was built on the host, so the table cannot
# silently cover fewer cases than the generator produces.
MODELS=$(ls "$HERE"/repro/models/*.onnx 2>/dev/null | while read -r f; do basename "$f" .onnx; done)
[ -n "$MODELS" ] || { echo "no models in $HERE/repro/models - run make_gemm_models.py" >&2; exit 1; }

echo "model,threads,opt,prepack,m,k,n,elems,bit_exact,bias_only" > "$CSV"
for m in $MODELS; do
  for pp in $PREPACK; do
    for t in $THREADS; do
      arg=""
      [ "$pp" = off ] && arg="--no-prepack"
      echo "  $m  prepack=$pp  threads=$t"
      q 300 "cd /data/vj/repro && LD_LIBRARY_PATH=/data/vj/lib ./gemm_repro $m.onnx --threads $t --opt all $arg" \
        | grep -a '^SUMMARY,' \
        | sed -e 's/^SUMMARY,//' -e 's/\.onnx//' \
              -e 's/threads=//' -e 's/opt=//' -e 's/prepack=//' \
              -e 's/m=//' -e 's/k=//' -e 's/n=//' \
              -e 's/elems=//' -e 's/bit_exact=//' -e 's/bias_only=//' >> "$CSV"
    done
  done
done

echo
echo "wrote $CSV"
awk -F, 'NR>1 && $9 != $8 {bad++} END {printf "rows: %d, rows with missing columns: %d\n", NR-1, bad+0}' "$CSV"
