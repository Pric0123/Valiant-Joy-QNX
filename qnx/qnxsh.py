"""Run a command on the QNX machine's serial console and print what it said.

The console is a TCP socket published by runqemu.sh, so this needs no network
stack inside the guest and no sshd - useful both for bringing the machine up
and for working on it when ssh is not available.

  python3 qnxsh.py "uname -a"
  python3 qnxsh.py --wait            # wait for the boot to finish
  python3 qnxsh.py --dump            # print everything the console has said
"""
from __future__ import annotations

import argparse
import socket
import sys
import time

MARK = "__done_"


def connect(host: str, port: int, timeout: float = 5.0) -> socket.socket:
    s = socket.create_connection((host, port), timeout=timeout)
    s.settimeout(0.4)
    return s


def drain(s: socket.socket, seconds: float = 1.0) -> str:
    out, end = [], time.time() + seconds
    while time.time() < end:
        try:
            b = s.recv(65536)
            if not b:
                break
            out.append(b.decode("utf-8", "replace"))
            end = time.time() + seconds
        except socket.timeout:
            pass
    return "".join(out)


def run(s: socket.socket, cmd: str, timeout: float = 120.0) -> str:
    tag = MARK + str(int(time.time() * 1000) % 100000) + "__"
    s.sendall((cmd + f" ; echo {tag}$?\n").encode())
    buf, end = "", time.time() + timeout
    while time.time() < end:
        try:
            b = s.recv(65536)
            if not b:
                break
            buf += b.decode("utf-8", "replace")
            if tag in buf.split("\n")[-1] or f"\n{tag}" in buf:
                if any(l.startswith(tag) for l in buf.splitlines()):
                    break
        except socket.timeout:
            pass
    lines = buf.splitlines()
    body, status = [], None
    for l in lines:
        if l.startswith(tag):
            status = l[len(tag):].strip()
            break
        body.append(l)
    # Drop the echo of the command itself.
    if body and cmd[:20] in body[0]:
        body = body[1:]
    return "\n".join(body).strip() + (f"\n[exit {status}]" if status not in (None, "0") else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4555)
    ap.add_argument("--wait", action="store_true", help="wait for Startup complete")
    ap.add_argument("--dump", action="store_true", help="print pending console output")
    ap.add_argument("--timeout", type=float, default=120.0)
    a = ap.parse_args()

    s = connect(a.host, a.port)
    if a.wait:
        end = time.time() + 300
        seen = ""
        while time.time() < end:
            seen += drain(s, 2.0)
            if "Startup complete" in seen:
                print("Startup complete")
                return
        print("boot did not complete in 300s", file=sys.stderr)
        sys.exit(1)
    if a.dump or not a.command:
        print(drain(s, 2.0))
        return
    s.sendall(b"\n")
    drain(s, 1.0)
    print(run(s, a.command, a.timeout))


if __name__ == "__main__":
    main()
