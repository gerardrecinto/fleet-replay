"""Export the trained model to ONNX, check it matches PyTorch, quantize to int8, time both."""
import os
import time

import numpy as np

from .predict import FEATURES


def export(model, path):
    import torch
    model.eval()
    torch.onnx.export(model, torch.zeros(1, FEATURES), str(path), input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, opset_version=17, dynamo=False)


def quantize(src, dst):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


def _latency_ms(sess, x, runs=500):
    for _ in range(20):
        sess.run(None, {"x": x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {"x": x})
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 99))


def report(model, fp32, int8, sample):
    import onnxruntime as ort
    import torch
    with torch.no_grad():
        ref = model(torch.tensor(sample)).numpy()
    s32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    out32 = s32.run(None, {"x": sample})[0]
    out8 = s8.run(None, {"x": sample})[0]
    batch = sample[:10]  # a busy scene: 10 pedestrians
    p50_32, p99_32 = _latency_ms(s32, batch)
    p50_8, p99_8 = _latency_ms(s8, batch)
    return {
        "fp32_max_abs_diff_vs_torch": float(np.abs(out32 - ref).max()),
        "int8_max_abs_diff_vs_torch_m": float(np.abs(out8 - ref).max()),
        "fp32_bytes": os.path.getsize(fp32), "int8_bytes": os.path.getsize(int8),
        "fp32_ms_p50_p99_batch10": [round(p50_32, 3), round(p99_32, 3)],
        "int8_ms_p50_p99_batch10": [round(p50_8, 3), round(p99_8, 3)],
    }
