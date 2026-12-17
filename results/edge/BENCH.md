# Edge speed: CLIP ViT-B/32 image encoder, batch 1, 224x224

GPU: NVIDIA GeForce GTX 1080 Ti | CPU threads: 10 (PyTorch; ONNX Runtime default = physical cores) | ONNX Runtime 1.22.0

Budget: <= 50 ms/frame and min cosine to fp32 >= 0.98. Times: warm median of the encoder on preprocessed input, batch 1. Cosine: 64 frames evenly spaced over all RGB frames, ORT in batches of 16 (batch-1 recheck on keyframes: checks/edge_checks.json).

| Backend | Median | p90 | Min cosine vs fp32 | Model size | Pass |
|---|---|---|---|---|---|
| PyTorch GPU fp32 | 5.8 ms | 5.9 ms | 1.0000 | – MB | PASS |
| PyTorch GPU fp16 | 5.4 ms | 5.8 ms | 1.0000 | – MB | PASS |
| ORT GPU fp32 | 4.1 ms | 4.1 ms | 1.0000 | 335.3 MB | PASS |
| ORT GPU fp16 | 4.8 ms | 4.9 ms | 0.9999 | 167.7 MB | PASS |
| ORT CPU fp32 | 19.7 ms | 19.8 ms | 1.0000 | 335.3 MB | PASS |
| ORT CPU int8 | 11.4 ms | 14.9 ms | 0.9594 | 91.3 MB | FAIL |
| ORT CPU fp32 1 thread | 74.1 ms | 75.4 ms | 1.0000 | 335.3 MB | FAIL |
