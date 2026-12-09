"""Build the fixture files ort_bench reads on QNX.

Writes, for N tiles of the supplied EuroSAT validation split:

  inputs.bin        N * 3*224*224 float32, the exact tensors the x86 pipeline feeds
  ref_<name>.bin    N * 10 float32, that model's outputs measured here on x86
  labels.json       ground-truth labels, class names, tile indices
  manifest.json     sha256 of every file, model files included

The point of ref_*.bin is that the QNX run is checked against this machine's
numbers rather than against a claim: ort_bench --ref reports max |diff| and how
many argmaxes agree, so "the compressed model gives the same answers on QNX"
is a measurement with a number attached.

  python qnx/make_fixtures.py --out qnx/fixtures -n 16 \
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
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG = 224


def rel_to_root(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "qnx" / "fixtures"))
    ap.add_argument("-n", type=int, default=16, help="number of validation tiles")
    ap.add_argument("--data-root", default=str(ROOT / "data" / "eurosat"))
    ap.add_argument("--split", default=str(ROOT / "val_split.json"))
    ap.add_argument("--model", action="append", default=[],
                    help="name=path/to/model.onnx (repeatable)")
    args = ap.parse_args()

    import torchvision.transforms as T
    from torchvision import datasets

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tf = T.Compose([T.Resize(IMG), T.ToTensor(), T.Normalize(MEAN, STD)])
    ds = datasets.EuroSAT(root=args.data_root, download=False, transform=tf)
    val_idx = json.loads(Path(args.split).read_text(encoding="utf-8"))["val"]
    # First n of the supplied split, in the split's own order: no sampling, so
    # the selection is reproducible from val_split.json alone.
    take = val_idx[: args.n]

    tiles, labels = [], []
    for i in take:
        x, y = ds[i]
        tiles.append(x.numpy().astype(np.float32))
        labels.append(int(y))
    batch = np.stack(tiles)  # (n, 3, 224, 224)

    (out / "inputs.bin").write_bytes(batch.tobytes(order="C"))
    (out / "labels.json").write_text(json.dumps(
        {"indices": take, "labels": labels, "classes": list(ds.classes)},
        indent=2), encoding="utf-8")

    manifest = {
        "n": len(take),
        "input_shape": [1, 3, IMG, IMG],
        "preprocess": {"resize": IMG, "mean": MEAN, "std": STD, "layout": "NCHW", "dtype": "float32"},
        "split_file": str(Path(args.split).name),
        "files": {},
        "models": {},
    }

    import onnxruntime as ort
    manifest["x86_onnxruntime"] = ort.__version__

    for spec in args.model:
        name, _, path = spec.partition("=")
        mp = Path(path)
        if not mp.is_absolute():
            mp = (ROOT / path).resolve()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(mp), so, providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        outs = np.concatenate(
            [sess.run(None, {iname: batch[i: i + 1]})[0] for i in range(len(take))]
        ).astype(np.float32)
        ref = out / f"ref_{name}.bin"
        ref.write_bytes(outs.tobytes(order="C"))
        pred = outs.argmax(1).tolist()
        manifest["models"][name] = {
            "path": rel_to_root(mp),
            "bytes": mp.stat().st_size,
            "sha256": sha256(mp),
            "ref_file": ref.name,
            "x86_pred": pred,
            "x86_correct": sum(int(p == l) for p, l in zip(pred, labels)),
        }
        print(f"{name}: {mp.stat().st_size} bytes, {manifest['models'][name]['x86_correct']}/{len(take)} correct on these tiles")

    for f in sorted(out.glob("*")):
        if f.name != "manifest.json":
            manifest["files"][f.name] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
