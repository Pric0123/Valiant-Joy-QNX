#!/bin/sh
# Boot the QNX image under QEMU, detached, with no network device.
#
# mkqnximage's own runimage script attaches the guest to a host bridge, which
# needs a setuid qemu-bridge-helper, brctl and a dnsmasq on the bridge - all of
# it root-owned setup. The measurement reads files that are already in the
# image, so the machine is given no network interface at all; NET=1 adds a
# user-mode one with an ssh forward bound to loopback.
#
#   ./runqemu.sh            # boot detached; console on 127.0.0.1:4555
#   ./runqemu.sh fg         # boot in the foreground (ctrl-a x to leave)
#   ./runqemu.sh stop
#   python3 qnxsh.py "uname -a"
#
# The architecture comes from the image, not from an argument: output/options
# records what mkqnximage built, and the emulator, machine model, disk
# controller and virtio bus all follow from it. x86_64 gets an IDE drive and
# PCI virtio; aarch64le gets virt-4.2 with a virtio-mmio drive, matching
# mkqnximage's own recipe.
#
# KVM is used when the guest architecture is the host's and /dev/kvm is
# writable. Otherwise QEMU emulates every instruction, which is the right tool
# for checking that the model produces the correct numbers and the wrong one
# for timing it - the banner says which one you got, and so does the
# acceleration field the measurement records.
set -e

VMDIR="${VMDIR:-$HOME/qnx_workspace/vm}"
SSH_PORT="${SSH_PORT:-2222}"
CONSOLE_PORT="${CONSOLE_PORT:-4555}"
cd "$VMDIR"

if [ "$1" = stop ]; then
  [ -f output/qemu.pid ] && kill "$(cat output/qemu.pid)" 2>/dev/null || true
  rm -f output/qemu.pid
  echo stopped; exit 0
fi

[ -f output/ifs.bin ] || { echo "no image in $VMDIR/output; build it first" >&2; exit 1; }

opt() { sed -n "s/^OPT_$1='\(.*\)'/\1/p" output/options; }

MAC=$(opt MACADDR)
RAM=$(opt RAM)
CPU=$(opt CPU)
ARCH=$(opt ARCH)
AV=$(opt AARCH64_VERSION)
: "${ARCH:=x86_64}"

# QEMU_CPU overrides the guest CPU model. Under software emulation the default
# "max" advertises wide vector extensions, ONNX Runtime selects kernels that use
# them, and the emulator has to reproduce every one of those instructions; a
# conservative model such as qemu64 keeps the runtime on narrower paths.
case "$ARCH" in
  x86_64)
    QEMU=qemu-system-x86_64
    DISK="-drive file=output/disk-qemu.vmdk,if=ide,id=drv0"
    RNG="-object rng-random,filename=/dev/urandom,id=rng0
         -device virtio-rng-pci,rng=rng0"
    NETDEV=virtio-net-pci
    if [ -w /dev/kvm ] && [ "$(uname -m)" = x86_64 ]; then
      MACHINE="--enable-kvm --cpu ${QEMU_CPU:-host}"
      echo "acceleration: KVM, cpu ${QEMU_CPU:-host}"
    else
      MACHINE="--cpu ${QEMU_CPU:-max}"
      echo "acceleration: NONE (software emulation, cpu ${QEMU_CPU:-max} - timings from this boot are not valid)"
    fi
    ;;
  aarch64le)
    QEMU=qemu-system-aarch64
    # Machine and CPU pairs come from the image's own ARMv8 level, the same
    # table mkqnximage uses, so the guest is offered the instruction set it
    # was built for and nothing wider.
    case "${AV:-8}" in
      8)   M=virt-4.2; C=cortex-a57 ;;
      8.2) M=virt-7.2; C=cortex-a76 ;;
      9)   M=virt-8.2; C=cortex-a710 ;;
      *)   echo "unknown AARCH64_VERSION: $AV" >&2; exit 1 ;;
    esac
    MACHINE="-machine $M --cpu ${QEMU_CPU:-$C}"
    # virt has no IDE controller and no PCI devices by default: the disk and
    # the entropy source attach to the virtio-mmio bus instead.
    DISK="-drive file=output/disk-qemu.vmdk,if=none,id=drv0
          -device virtio-blk-device,drive=drv0"
    RNG="-object rng-random,filename=/dev/urandom,id=rng0
         -device virtio-rng-device,rng=rng0"
    NETDEV=virtio-net-device
    echo "acceleration: NONE (aarch64 guest on a $(uname -m) host - timings from this boot are not valid)"
    ;;
  *)
    echo "unknown arch in output/options: $ARCH" >&2; exit 1 ;;
esac
echo "arch: $ARCH, $QEMU"

# No network device by default. The measurement reads files that are already in
# the image, so the guest needs no network stack, and a port forward that
# nothing answers is an open listener for no benefit. NET=1 adds a user-mode
# interface with the ssh forward bound to loopback only.
if [ "${NET:-0}" = 1 ]; then
  NETARGS="-netdev user,id=net0,hostfwd=tcp:127.0.0.1:$SSH_PORT-:22
    -device $NETDEV,netdev=net0,mac=$MAC"
  echo "network: user-mode, 127.0.0.1:$SSH_PORT -> guest 22"
else
  NETARGS=""
  echo "network: none"
fi

common="-m ${RAM:-2048} -smp ${CPU:-4} $MACHINE
  $DISK
  $NETARGS
  $RNG
  -kernel output/ifs.bin"

if [ "$1" = fg ]; then
  exec $QEMU -pidfile output/qemu.pid -nographic -serial mon:stdio $common
fi

# Detached: no controlling terminal, so a closing shell cannot take the machine
# down with it. The serial console is published on a TCP socket rather than a
# file, so qnxsh.py can both read it and type into it - which is what gets used
# when the guest's sshd is not available.
$QEMU -pidfile output/qemu.pid -display none -monitor none \
  -serial "telnet:127.0.0.1:$CONSOLE_PORT,server,nowait" -daemonize $common

echo "pid $(cat output/qemu.pid)"
echo "console: 127.0.0.1:$CONSOLE_PORT"
