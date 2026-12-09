"""Compute reference outputs for the fixture tiles with whichever ONNX Runtime
this interpreter has, and name the file after that release.

Running it from two environments gives the control the QNX comparison needs:
a difference between the QNX run and an x86 run of the SAME release is the
platform; a difference against another release is the release.

  .envs/ort1232/Scripts/python.exe qnx/make_refs.py \
      --model baseline=results/sec2026_real/models/p00_fp32.onnx \
      --model valiant_joy_int8=../edge-ai-toolkit-public/release/valiant_joy_int8.onnx
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C, H, W, CLASSES = 3, 224, 224, 10
ELEMS = C * H * W


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default=str(ROOT / "qnx" / "fixtures"))
    ap.add_argument("--model", action="append", default=[], help="name=path (repeatable)")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()

    import onnxruntime as ort
    ver = ort.__version__

    fx = Path(a.fixtures)
    raw = np.frombuffer((fx / "inputs.bin").read_bytes(), dtype=np.float32)
    assert raw.size % ELEMS == 0, "inputs.bin is not a whole number of tiles"
    n = raw.size // ELEMS
    batch = raw.reshape(n, C, H, W)

    labels = json.loads((fx / "labels.json").read_text(encoding="utf-8"))["labels"]
    out = {"onnxruntime": ver, "n": int(n), "models": {}}

    for spec in a.model:
        name, _, path = spec.partition("=")
        mp = Path(path)
        if not mp.is_absolute():
            mp = (ROOT / path).resolve()
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(mp), so, providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        logits = np.concatenate(
            [sess.run(None, {iname: batch[i: i + 1]})[0] for i in range(n)]
        ).astype(np.float32)
        ref = fx / f"ref_{name}_ort{ver.replace('.', '')}.bin"
        ref.write_bytes(logits.tobytes(order="C"))
        pred = logits.argmax(1).tolist()
        out["models"][name] = {
            "model_sha256": sha256(mp),
            "ref_file": ref.name,
            "ref_sha256": sha256(ref),
            "pred": pred,
            "correct": int(sum(int(p == l) for p, l in zip(pred, labels))),
        }
        print(f"{name}: ort {ver} -> {ref.name}  ({out['models'][name]['correct']}/{n} correct)")

    (fx / f"refs_ort{ver.replace('.', '')}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
