#!/bin/sh
# Cross-compile ort_bench for QNX. Run after sourcing the SDP environment:
#
#   source ~/qnx800/qnxsdp-env.sh
#   ./build.sh x86_64        # QEMU / Dragonwing-class x86 target
#   ./build.sh aarch64le     # Raspberry Pi 5, automotive aarch64 boards
#
# ONNX Runtime must already be installed into the SDP target tree by the
# qnx-ports recipe (make -C build-files/ports/onnxruntime install).
set -e

: "${QNX_TARGET:?source qnxsdp-env.sh first}"

ARCH="${1:-x86_64}"
case "$ARCH" in
  x86_64)    CPUVAR=x86_64;    VFLAG=gcc_ntox86_64 ;;
  aarch64le) CPUVAR=aarch64le; VFLAG=gcc_ntoaarch64le ;;
  *) echo "unknown arch: $ARCH (use x86_64 or aarch64le)" >&2; exit 2 ;;
esac

# Normally the headers and the library come from the SDP target tree, where the
# qnx-ports recipe installs them. ORT_INC / ORT_LIB override that, which is how
# you build against an ONNX Runtime build tree before `make install` has run.
if [ -n "$ORT_INC" ]; then
  INC="$ORT_INC"
else
  HDR=$(find "$QNX_TARGET/usr/local/include" -name onnxruntime_cxx_api.h 2>/dev/null | head -1)
  [ -n "$HDR" ] || { echo "onnxruntime_cxx_api.h not found under $QNX_TARGET/usr/local/include" >&2; exit 1; }
  INC=$(dirname "$HDR")
fi
LIB="${ORT_LIB:-$QNX_TARGET/$CPUVAR/usr/local/lib}"
[ -e "$LIB/libonnxruntime.so" ] || echo "warning: libonnxruntime.so not in $LIB" >&2

echo "arch     : $ARCH"
echo "headers  : $INC"
echo "libs     : $LIB"

build_one() {
  echo "output   : $2"
  q++ -V"$VFLAG" -std=gnu++17 -O2 -D_QNX_SOURCE \
      -I"$INC" -isystem "$QNX_TARGET/usr/include/c++/v1/" \
      -o "$2" "$1" \
      -L"$LIB" -lonnxruntime -Wl,-rpath-link,"$LIB"
  # size and type, not owner or timestamp: this output goes into published material
  printf "%s  %s bytes  %s\n" "$2" "$(wc -c < "$2")" "$(file -b "$2" | cut -d, -f1-3)"
}

# A program that only talks to the resource manager needs the devctl ABI and
# nothing else: no ONNX Runtime, no model, no weights. That is the point of
# serving the model over a path, so the client is built without the runtime to
# keep it true.
build_plain() {
  echo "output   : $2"
  q++ -V"$VFLAG" -std=gnu++17 -O2 -D_QNX_SOURCE \
      -isystem "$QNX_TARGET/usr/include/c++/v1/" \
      -o "$2" "$1"
  printf "%s  %s bytes  %s\n" "$2" "$(wc -c < "$2")" "$(file -b "$2" | cut -d, -f1-3)"
}

build_one ort_bench.cpp "ort_bench.$CPUVAR"

# The minimal reproducer for the Gemm output-column defect, when it is present.
if [ -f repro/gemm_repro.cpp ]; then
  build_one repro/gemm_repro.cpp "repro/gemm_repro.$CPUVAR"
fi

# The model served as a resource manager, and a client that reaches it through
# open/devctl rather than by linking the runtime.
if [ -f edgeai_resmgr.cpp ]; then
  build_one   edgeai_resmgr.cpp  "edgeai_resmgr.$CPUVAR"
  build_plain edgeai_client.cpp  "edgeai_client.$CPUVAR"
fi
