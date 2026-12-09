#!/bin/sh
# Build a QNX 8.0 QEMU image with the benchmark, the models and the ONNX
# Runtime libraries already in its data partition.
#
#   source ~/qnx800/qnxsdp-env.sh
#   ./build.sh x86_64        # produces ort_bench.x86_64
#   ./mkimage.sh             # builds the image
#   ./runqemu.sh             # boots it
#   python3 qnxsh.py "ls /data/vj"
#
# The files go in at build time through mkqnximage's data_files.custom hook
# rather than over the network: the stock image has no sshd, and the guest
# needs no network stack for a measurement that reads local files.
set -e

: "${QNX_TARGET:?source qnxsdp-env.sh first}"

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
VMDIR="${VMDIR:-$HOME/qnx_workspace/vm}"
IDENT="${IDENT:-$HOME/.ssh/id_ed25519.pub}"
ARCH="${ARCH:-x86_64}"
case "$ARCH" in
  x86_64|aarch64le) ;;
  *) echo "unknown arch: $ARCH (use x86_64 or aarch64le)" >&2; exit 2 ;;
esac

BENCH="$HERE/ort_bench.$ARCH"
# The two models, looked for in the places they may live rather than in one
# fixed path: a clone of this repository on its own, the working tree it was
# split out of, or a sibling publication checkout. BASELINE and SUBMITTED still
# override. A clone that carries models/ needs nothing set.
find_model() {
  for c in "$@"; do
    [ -f "$c" ] && { echo "$c"; return 0; }
  done
  return 1
}

BASELINE="${BASELINE:-$(find_model   "$REPO/models/p00_fp32.onnx"   "$HERE/models/p00_fp32.onnx"   "$REPO/results/sec2026_real/models/p00_fp32.onnx")}"
SUBMITTED="${SUBMITTED:-$(find_model   "$REPO/release/valiant_joy_int8.onnx"   "$REPO/models/valiant_joy_int8.onnx"   "$HERE/models/valiant_joy_int8.onnx"   "$REPO/../edge-ai-toolkit-public/release/valiant_joy_int8.onnx")}"
LIBDIR="$QNX_TARGET/$ARCH/usr/local/lib"
# The runtime comes from where the qnx-ports recipe installed it, which is the
# same place for either architecture. ORT_BUILD still overrides, for the case of
# an ONNX Runtime build tree that has not been installed yet.
if [ -n "$ORT_BUILD" ]; then
  ORTLIB=$(ls "$ORT_BUILD"/libonnxruntime.so.*.* 2>/dev/null | head -1)
else
  ORTLIB=$(ls "$LIBDIR"/libonnxruntime.so.*.* 2>/dev/null | head -1)
fi

for f in "$BENCH" "$BASELINE" "$SUBMITTED" "$ORTLIB" \
         "$HERE/fixtures/inputs.bin" "$HERE/fixtures/ref_baseline.bin" \
         "$HERE/fixtures/ref_valiant_joy_int8.bin"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

mkdir -p "$VMDIR/local/snippets"
cd "$VMDIR"

SNIP=local/snippets/data_files.custom
cat > "$SNIP" <<EOF
# Written by qnx/mkimage.sh - everything the measurement needs, in /data/vj.
[uid=0 gid=0 dperms=0755 type=dir] vj
[uid=0 gid=0 dperms=0755 type=dir] vj/lib
[uid=0 gid=0 dperms=0755 type=dir] vj/fixtures

[uid=0 gid=0 perms=0755] vj/ort_bench=$BENCH
[uid=0 gid=0 perms=0755] vj/measure.sh=$HERE/measure_on_target.sh
[uid=0 gid=0 perms=0755] vj/measure_resmgr.sh=$HERE/measure_resmgr.sh
[uid=0 gid=0 perms=0755] vj/lib/libonnxruntime.so.1=$ORTLIB
[uid=0 gid=0 perms=0755] vj/lib/libiconv.so.1=$QNX_TARGET/$ARCH/usr/lib/libiconv.so.1
[uid=0 gid=0 perms=0644] vj/baseline.onnx=$BASELINE
[uid=0 gid=0 perms=0644] vj/valiant_joy_int8.onnx=$SUBMITTED
EOF

# Every fixture file, so a reference computed by another ONNX Runtime release
# can be compared on the target without rebuilding the image around it.
for f in "$HERE"/fixtures/*.bin "$HERE"/fixtures/*.json; do
  [ -e "$f" ] || continue
  echo "[uid=0 gid=0 perms=0644] vj/fixtures/$(basename "$f")=$f" >> "$SNIP"
done

# The model served as a resource manager, and the client that reaches it over
# open/devctl. The client links no runtime, so it goes in as a plain binary.
for p in edgeai_resmgr edgeai_client; do
  [ -f "$HERE/$p.$ARCH" ] || continue
  echo "[uid=0 gid=0 perms=0755] vj/$p=$HERE/$p.$ARCH" >> "$SNIP"
done

# The minimal Gemm reproducer, when it has been built. It goes in its own
# directory with its own models so the upstream report can be reproduced from
# the image without going near the benchmark or the fixtures.
REPRO="$HERE/repro/gemm_repro.$ARCH"
if [ -f "$REPRO" ]; then
  echo "[uid=0 gid=0 dperms=0755 type=dir] vj/repro" >> "$SNIP"
  echo "[uid=0 gid=0 perms=0755] vj/repro/gemm_repro=$REPRO" >> "$SNIP"
  for f in "$HERE"/repro/models/*.onnx; do
    [ -e "$f" ] || continue
    echo "[uid=0 gid=0 perms=0644] vj/repro/$(basename "$f")=$f" >> "$SNIP"
  done
fi

# libonnxruntime pulls in protobuf, re2 and some sixty abseil objects, all of
# them built by the qnx-ports recipe into the SDP target tree. Rather than
# chase the NEEDED list by hand, take the whole directory: real files as files,
# version aliases as links, which is what the loader expects to find.
for f in "$LIBDIR"/*.so*; do
  [ -e "$f" ] || continue
  b=$(basename "$f")
  if [ -L "$f" ]; then
    echo "[type=link] vj/lib/$b=$(basename "$(readlink -f "$f")")" >> "$SNIP"
  else
    echo "[uid=0 gid=0 perms=0755] vj/lib/$b=$f" >> "$SNIP"
  fi
done

echo "payload: $(grep -c 'vj/lib/' "$SNIP") libraries, $(grep -cE 'vj/(ort_bench|baseline|valiant|fixtures)' "$SNIP") data files"

mkqnximage \
  --type=qemu \
  --arch="$ARCH" \
  --cpu=4 \
  --ram=2048 \
  --data-size=2048 \
  --ip=dhcp \
  --hostname=valiantjoy \
  --ssh-ident="$IDENT" \
  --sshd-pregen=yes \
  --noprompt \
  --force \
  --build

echo "built: $VMDIR/output/disk-qemu"
