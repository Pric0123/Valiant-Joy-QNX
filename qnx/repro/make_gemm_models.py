#!/usr/bin/env python3
"""Emit minimal Gemm/MatMul ONNX models that isolate the QNX x86_64 defect.

On QNX 8.0 with ONNX Runtime 1.23.2 a plain fp32 Gemm returns bias alone in
part of its output; the same models and the same runtime release are exact on
x86 Linux and Windows. These models strip the case down to one op and sweep the
output width, the reduction length, the batch, the operator, and whether the
weight arrives as an initializer or at run time.

Every tensor is a dyadic rational generated from a formula, so a correct
implementation is bit-exact on any IEEE-754 machine and gemm_repro.cpp can
recompute the same product in-process:

    A[m][k] = (((m*K + k) % 23) - 11) / 32
    W[n][k] = (((n*K + k) % 17) -  8) / 16
    bias[n] = n / 128

    python3 make_gemm_models.py        # writes models/ and expected.json
"""
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "models")

K_MAIN = 1280

# name, M, N, K, op, weight_is_input
CASES = [("gemm_n%d_k%d" % (n, K_MAIN), 1, n, K_MAIN, "Gemm", False)
         for n in (1, 2, 4, 6, 8, 10, 12, 16, 32)] + [
    ("gemm_n10_k64", 1, 10, 64, "Gemm", False),
    ("gemm_n10_k256", 1, 10, 256, "Gemm", False),
    ("gemm_m4_n10_k1280", 4, 10, K_MAIN, "Gemm", False),
    ("gemm_m2_n10_k1280", 2, 10, K_MAIN, "Gemm", False),
    ("gemm_m8_n10_k1280", 8, 10, K_MAIN, "Gemm", False),
    ("gemm_m4_n10_k1280_winput", 4, 10, K_MAIN, "Gemm", True),
    ("matmul_n10_k1280", 1, 10, K_MAIN, "MatMul", False),
    ("gemm_n10_k1280_winput", 1, 10, K_MAIN, "Gemm", True),
]


def a_arr(m, k):
    idx = np.arange(m * k).reshape(m, k)
    # (m*K + k) is exactly the row-major index, so the formula is index % 23.
    return (((idx % 23) - 11) / 32.0).astype(np.float32)


def w_arr(n, k):
    idx = np.arange(n * k).reshape(n, k)
    return (((idx % 17) - 8) / 16.0).astype(np.float32)


def b_arr(n):
    return (np.arange(n) / 128.0).astype(np.float32)


def build(name, m, n, k, op, w_is_input):
    w = w_arr(n, k)
    b = b_arr(n)
    inputs = [helper.make_tensor_value_info("A", TensorProto.FLOAT, [m, k])]
    inits = []

    if op == "Gemm":
        if w_is_input:
            inputs.append(helper.make_tensor_value_info("W", TensorProto.FLOAT, [n, k]))
        else:
            inits.append(numpy_helper.from_array(w, "W"))
        inits.append(numpy_helper.from_array(b, "B"))
        nodes = [helper.make_node("Gemm", ["A", "W", "B"], ["Y"], transB=1)]
    else:
        # MatMul wants the weight as K x N and the bias through an explicit Add.
        inits.append(numpy_helper.from_array(np.ascontiguousarray(w.T), "W"))
        inits.append(numpy_helper.from_array(b, "B"))
        nodes = [helper.make_node("MatMul", ["A", "W"], ["M"]),
                 helper.make_node("Add", ["M", "B"], ["Y"])]

    graph = helper.make_graph(
        nodes, name, inputs,
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def main():
    os.makedirs(OUT, exist_ok=True)
    import onnxruntime as ort

    report = {"onnxruntime": ort.__version__, "cases": {}}
    worst = 0.0
    for name, m, n, k, op, w_is_input in CASES:
        model = build(name, m, n, k, op, w_is_input)
        path = os.path.join(OUT, name + ".onnx")
        onnx.save(model, path)

        a = a_arr(m, k)
        feed = {"A": a}
        if w_is_input:
            feed["W"] = w_arr(n, k)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        got = sess.run(None, feed)[0].reshape(m, n)

        exact = (a_arr(m, k).astype(np.float64) @ w_arr(n, k).astype(np.float64).T
                 + b_arr(n).astype(np.float64))
        d = float(np.max(np.abs(got - exact)))
        worst = max(worst, d)

        report["cases"][name] = {
            "m": m, "n": n, "k": k, "op": op, "weight_is_input": w_is_input,
            "ort": [[float(v) for v in row] for row in got],
            "float64": [[float(v) for v in row] for row in exact],
            "max_abs_diff_ort_vs_float64": d,
        }
        print("%-24s m=%-2d n=%-3d k=%-5d %-7s w_input=%-5s max|ort-f64|=%.3g"
              % (name, m, n, k, op, w_is_input, d))

    with open(os.path.join(HERE, "expected.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nworst over all cases: %.3g" % worst)
    print("wrote", os.path.join(HERE, "expected.json"))


if __name__ == "__main__":
    main()
