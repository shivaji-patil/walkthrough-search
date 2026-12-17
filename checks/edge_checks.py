"""Re-check the edge-benchmark accuracy claims (Codex review 1, finding 6 and 8).

1. Cosine of ORT CPU int8 (and fp32) vs PyTorch fp32 at batch 1 (the advertised operating point)
   and at batch 16 (what bench_edge.py used), on 64 v2 *keyframes* spread over all sequences.
2. Per-channel dynamic int8: min cosine (README quoted 0.30 without committed output).
3. Text-side parity: open_clip vs Hugging Face openai/clip-vit-base-patch32 on three queries
   (README quoted cosine 1.0000 without committed output).
4. The ORT CPU thread count actually used.
Uses the ONNX models in results/edge/. Writes checks/edge_checks.json.
Run:  .venv/bin/python checks/edge_checks.py
"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "src"))

import json, os, tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

import embed
import tum

ROOT = Path(__file__).resolve().parents[1]
EDGE = ROOT / "results" / "edge"


def cos_rows(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


# 64 v2 keyframes, evenly spaced over the pooled keyframe list
kf = []
for out in sorted((ROOT / "results" / "v2").glob("freiburg*")):
    kf += [(out.name, k.name) for k in tum.read_keyframes(out / "keyframes.json")]
pick = [kf[i] for i in np.linspace(0, len(kf) - 1, 64).astype(int)]
model, pre, tok, _ = embed.load("cpu")
X = torch.stack([pre(Image.open(ROOT / "data" / f"rgbd_dataset_{s}" / n).convert("RGB")) for s, n in pick])
with torch.no_grad():
    ref = torch.nn.functional.normalize(model.float().encode_image(X), dim=-1).numpy()

res = {"frames": [f"{s}/{n}" for s, n in pick], "physical_cores": os.cpu_count() // 2, "onnx": {}}


def run_ort(path, batch):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = np.concatenate([s.run(None, {"pixels": X[i:i + batch].numpy()})[0] for i in range(0, len(X), batch)])
    return cos_rows(ref, out), s


fp32, int8 = EDGE / "clip_visual_fp32.onnx", EDGE / "clip_visual_int8.onnx"
for name, path in [("ORT CPU fp32", fp32), ("ORT CPU int8 (MatMul/Gemm, per-tensor)", int8)]:
    for b in (1, 16):
        c, s = run_ort(path, b)
        res["onnx"][f"{name}, batch {b}"] = {"min_cos": float(c.min()), "median_cos": float(np.median(c)),
                                              "frames_below_0.98": int((c < 0.98).sum())}
res["ort_intra_op_threads_default"] = ort.SessionOptions().intra_op_num_threads  # 0 = ORT picks physical cores

from onnxruntime.quantization import quantize_dynamic, QuantType
with tempfile.TemporaryDirectory() as d:
    pc = Path(d) / "pc.onnx"
    quantize_dynamic(str(fp32), str(pc), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
                     per_channel=True)
    c, _ = run_ort(pc, 1)
    res["onnx"]["ORT CPU int8 per-channel, batch 1"] = {"min_cos": float(c.min()), "median_cos": float(np.median(c)),
                                                        "frames_below_0.98": int((c < 0.98).sum())}

from transformers import CLIPTextModelWithProjection, CLIPTokenizer
qs = ["a teddy bear", "a whiteboard", "a computer monitor on a desk"]
oc = embed.embed_texts(qs)
hf = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").eval()
ht = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    he = torch.nn.functional.normalize(hf(**ht(qs, padding=True, return_tensors="pt")).text_embeds, dim=-1).numpy()
res["text_parity_open_clip_vs_hf"] = dict(zip(qs, map(float, cos_rows(oc, he))))
(Path(__file__).with_suffix(".json")).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "frames"}, indent=1))
