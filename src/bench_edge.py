"""Latency of the CLIP image encoder: PyTorch vs ONNX Runtime, fp32 / fp16 / int8.

Pass rule (eval/CRITERIA.md): <= 50 ms per frame at batch 1, and a reduced-precision
model must keep cosine >= 0.98 to PyTorch fp32 on real keyframes.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ort.preload_dlls()   # use the CUDA/cuDNN libraries that ship with the PyTorch wheels
import torch
from PIL import Image

import embed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "edge"
BUDGET_MS, MIN_COS = 50.0, 0.98


class Visual(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.nn.functional.normalize(self.m.encode_image(x), dim=-1)


def frames(n: int = 64) -> torch.Tensor:
    _, pre, _, _ = embed.load()
    paths = sorted((ROOT / "data").glob("rgbd_dataset_*/rgb/*.png"))
    pick = [paths[i] for i in np.linspace(0, len(paths) - 1, n).astype(int)]
    return torch.stack([pre(Image.open(p).convert("RGB")) for p in pick])


def time_it(fn, x1, runs=100, warm=10) -> dict:
    for _ in range(warm):
        fn(x1)
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); fn(x1); ts.append(1000 * (time.perf_counter() - t))
    return {"median_ms": float(np.median(ts)), "p90_ms": float(np.percentile(ts, 90))}


def cos(a, b) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(np.min((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model, _, _, _ = embed.load("cpu")
    vis = Visual(model).eval().float()
    X = frames()
    with torch.no_grad():
        ref = vis(X).numpy()

    fp32 = OUT / "clip_visual_fp32.onnx"
    torch.onnx.export(vis, X[:1], fp32, input_names=["pixels"], output_names=["emb"],
                      dynamic_axes={"pixels": {0: "b"}, "emb": {0: "b"}}, opset_version=17, dynamo=False)
    from onnxruntime.quantization import quantize_dynamic, QuantType
    int8 = OUT / "clip_visual_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])  # ConvInteger(int8) has no CPU kernel
    # fp16: export the half-precision model from PyTorch on the GPU (graph-level fp32->fp16
    # conversion broke a Cast node in this model). Input and output are float16.
    fp16 = OUT / "clip_visual_fp16.onnx"
    if torch.cuda.is_available():
        vh = Visual(embed.load.__wrapped__("cuda")[0]).eval().half()
        torch.onnx.export(vh, X[:1].cuda().half(), fp16, input_names=["pixels"], output_names=["emb"],
                          dynamic_axes={"pixels": {0: "b"}, "emb": {0: "b"}}, opset_version=17, dynamo=False)

    rows = []
    x1 = X[:1]
    if torch.cuda.is_available():
        g = Visual(embed.load.__wrapped__("cuda")[0]).eval()
        for name, dt in [("PyTorch GPU fp32", torch.float32), ("PyTorch GPU fp16", torch.float16)]:
            m = g.to(dt)
            with torch.no_grad():
                f = lambda x: (m(x.cuda().to(dt)), torch.cuda.synchronize())
                r = time_it(f, x1)
                r["min_cos"] = cos(ref, m(X.cuda().to(dt)).float().cpu().numpy())
            rows.append({"backend": name, **r})
    for name, path, prov in [("ORT GPU fp32", fp32, "CUDAExecutionProvider"),
                             ("ORT GPU fp16", fp16, "CUDAExecutionProvider"),
                             ("ORT CPU fp32", fp32, "CPUExecutionProvider"),
                             ("ORT CPU int8", int8, "CPUExecutionProvider"),
                             ("ORT CPU fp32 1 thread", fp32, "CPUExecutionProvider")]:
        if prov not in ort.get_available_providers() or not path.exists():
            continue
        so = ort.SessionOptions()
        if "1 thread" in name:
            so.intra_op_num_threads = 1
        s = ort.InferenceSession(str(path), so, providers=[prov])
        dt = np.float16 if "fp16" in name else np.float32
        f = lambda x: s.run(None, {"pixels": x.numpy().astype(dt)})
        r = time_it(f, x1, runs=50 if "CPU" in name else 100)
        r["min_cos"] = cos(ref, np.concatenate([s.run(None, {"pixels": X[i:i + 16].numpy().astype(dt)})[0]
                                                for i in range(0, len(X), 16)]))
        rows.append({"backend": name, **r})
    for r in rows:
        r["size_mb"] = round(((fp16 if "fp16" in r["backend"] else int8 if "int8" in r["backend"] else fp32).stat().st_size
                              if "ORT" in r["backend"] else 0) / 2**20, 1) or None
        r["pass"] = r["median_ms"] <= BUDGET_MS and r["min_cos"] >= MIN_COS
    env = {"cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "ort": ort.__version__}
    (OUT / "bench.json").write_text(json.dumps({"env": env, "rows": rows}, indent=1))
    L = [f"# Edge speed: CLIP ViT-B/32 image encoder, batch 1, 224x224", "",
         f"GPU: {env['gpu']} | CPU threads: {env['threads']} (PyTorch; ONNX Runtime default = physical cores) | ONNX Runtime {env['ort']}", "",
         f"Budget: <= {BUDGET_MS:.0f} ms/frame and min cosine to fp32 >= {MIN_COS}. Times: warm median of the encoder on preprocessed input, batch 1. "
         "Cosine: 64 frames evenly spaced over all RGB frames, ORT in batches of 16 (batch-1 recheck on keyframes: checks/edge_checks.json).", "",
         "| Backend | Median | p90 | Min cosine vs fp32 | Model size | Pass |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['backend']} | {r['median_ms']:.1f} ms | {r['p90_ms']:.1f} ms | {r['min_cos']:.4f} "
                 f"| {r['size_mb'] or '–'} MB | {'PASS' if r['pass'] else 'FAIL'} |")
    (OUT / "BENCH.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
