# Walkthrough Search

Turn a handheld indoor walkthrough video into a camera path and a sparse 3D map, check the path
against ground truth with a pass/fail rule fixed in advance, and search every frame by text
("a whiteboard") to see *where* in the building it was taken.

**Live viewer:** <https://shivaji-patil.github.io/walkthrough-search/>. Drag to orbit, type a description to search. (Locally: serve the `web/` folder.)

![trajectories](results/v2/trajectories.png)

## Results

The rule is in [eval/CRITERIA.md](eval/CRITERIA.md), committed before any reconstruction ran
(see `git log`). **PASS**: at least 90% of keyframes in the largest model, and ATE RMSE of 5 cm
or less after a Sim(3) alignment. **DEGRADED**: at least 70% and 15 cm or less. Anything else
is a **FAIL**.

| Sequence (TUM RGB-D) | v1: fixed 0.2 s keyframes | v2: adaptive keyframes |
|---|---|---|
| fr1_desk | **PASS**: 95/95, 2.3 cm | **PASS**: 147/147, 3.2 cm |
| fr1_desk2 | **FAIL**: 50/98 (split in 2), 2.6 cm | **DEGRADED**: 220/220, 7.3 cm |
| fr1_room | **FAIL**: 117/207 (split in 3), 4.1 cm | **FAIL**: 285/445 (split in 7), 6.7 cm |
| fr2_xyz | **PASS**: 559/559, 0.8 cm | **PASS**: 239/239, 0.8 cm |
| fr3_long_office_household (22 m loop) | **PASS**: 405/405, 1.0 cm | **PASS**: 256/256, 1.3 cm |

v1 has 3 PASS and 2 FAIL. v2 has 3 PASS, 1 DEGRADED and 1 FAIL. Full tables:
[results/v1/REPORT.md](results/v1/REPORT.md), [results/v2/REPORT.md](results/v2/REPORT.md).

**What v2 changed, and what it cost.** v1 split both fast-moving fr1 sequences into separate
models. Each split happened at a stretch of fast motion where neighbouring keyframes, 0.2 s
apart, no longer overlapped enough. v2 tracks corners with Lucas-Kanade and starts a new
keyframe when the median flow passes 30 px, when fewer than 70% of the corners survive, or
after 0.5 s. This gave 1.5–2.2 times as many keyframes on fr1 and 0.4–0.6 times as many on the slow sequences.
fr1_desk2 now stays in one piece, but its drift is larger (7.3 cm). fr1_room is still broken.
The easy sequences lost a little accuracy (desk 2.3 → 3.2 cm, long office 1.0 → 1.3 cm). It
is a trade-off, not a free win.

### Where SfM loses frames (v2, all 1307 keyframes)

| Third of frames by … | Registered (low → high) | Median error (low → high) |
|---|---|---|
| sharpness (variance of Laplacian) | 75% → 91% → 97% | 4.2 → 2.8 → 0.8 cm |
| texture (FAST corners) | 77% → 89% → 97% | 3.9 → 2.7 → 0.8 cm |

Both claims ("blur hurts" and "blank surfaces hurt") meet the pre-set test: the worst third is
worse on both registration and error.

**Caveat: the pooled thirds mostly separate sequences.** 417 of the 436 blurriest frames come
from the three fast-motion fr1 sequences, and the sharpest third is mostly fr2_xyz and fr3.
So the pooled table largely restates "fr1 is hard". Split inside each sequence
([results/v2/within_sequence.md](results/v2/within_sequence.md), `src/within_sequence.py`),
the effect on registration remains where frames are lost: in fr1_room, 45% → 72% → 74% of
frames register from blurriest to sharpest third (texture: 53% → 67% → 72%). The effect on
error does not: fr1_room's median error is 4.2 → 4.6 → 5.1 cm, and in the sequences that
register fully it changes by a few millimetres. The supported reading is that blur and blank
surfaces cost registration; the pooled error trend is mainly a difference between sequences.

### Language search

CLIP ViT-B/32 (OpenAI weights) embeds every keyframe. A text query ranks all frames across all
sequences, and each hit is shown as a camera frustum at its reconstructed position. On the
fixed 12-query list in `eval/queries.txt`, **8 of 12** have a correct frame in the top 5, judged
by eye from the contact sheets in `results/v2/search/`:

* Hits: monitor, keyboard, chair, teddy bear, plant, poster, coffee mug, whiteboard.
* Misses: bookshelf, cardboard box, door, white wall. "Door" and "white wall" both return
  white sliding-door cabinets, so plain white surfaces confuse retrieval as they confuse SfM.
* Top-5 lists are often neighbouring frames of one view. Temporal non-maximum suppression is
  the obvious next step.

The same embeddings supply **loop-closure candidates** for SfM: frames that look alike but are
more than 30 keyframes apart get matched as well as the sequential window.

In the browser, transformers.js embeds the typed text (`Xenova/clip-vit-base-patch32`). The
Python side matches Hugging Face `openai/clip-vit-base-patch32` to cosine 1.0000, checked on
three queries. Where the model cannot be downloaded, the page falls back to precomputed query
vectors.

### Indexing speed (GTX 1080 Ti, batch 1)

| Backend | Median | Min cosine vs fp32 | Budget ≤50 ms, cos ≥0.98 |
|---|---|---|---|
| ONNX Runtime GPU fp32 | 4.1 ms | 1.0000 | PASS |
| ONNX Runtime GPU fp16 | 4.8 ms | 0.9999 | PASS |
| PyTorch GPU fp32 / fp16 | 5.8 / 5.4 ms | 1.0000 | PASS |
| ONNX Runtime CPU fp32 (10 threads) | 19.7 ms | 1.0000 | PASS |
| ONNX Runtime CPU int8 (dynamic, MatMul/Gemm) | 11.4 ms | 0.9594 | **FAIL** (accuracy) |
| ONNX Runtime CPU fp32, 1 thread | 74.1 ms | 1.0000 | **FAIL** (speed) |

Notes: fp16 is *slower* than fp32 on this Pascal GPU, whose fp16 throughput is limited.
Dynamic int8 saves 42% of CPU time but fails the accuracy gate. Per-channel dynamic int8 came
out much worse (min cosine 0.30) and was dropped. Calibrated static quantisation is the next
thing to try. Full output: [results/edge/BENCH.md](results/edge/BENCH.md).

## Calibration finding

TUM's published fr1 model has five distortion terms, with k3 = 1.1633. Passed into COLMAP's
`FULL_OPENCV` model, it registered **0 of 95** fr1_desk keyframes: every initial pair was
rejected. The 4-term `OPENCV` model (k1, k2, p1, p2) with the same numbers registered
**95 of 95**. With a k3 that large, COLMAP's iterative undistortion misbehaves. The
intrinsics are held fixed during bundle adjustment, because they are known.

## How it works

```
video frames ─► keyframes (v1 fixed clock / v2 optical-flow motion)
            ├─► SIFT + matching: 10-frame sequential window + CLIP loop candidates
            ├─► COLMAP incremental SfM (pycolmap), calibrated camera held fixed
            ├─► Umeyama Sim(3) alignment to motion-capture ground truth → ATE, rotation error
            ├─► per-frame blur / texture scores → failure breakdown
            └─► CLIP image embeddings ─► text search ─► hit frames placed in 3D
```

| File | Role |
|---|---|
| `src/tum.py` | Sequence loading, camera models, keyframe selection, quality scores |
| `src/embed.py` | CLIP embeddings, loop-closure candidates |
| `src/sfm.py` | Feature extraction, matching, incremental mapping |
| `src/evaluate.py` | Sim(3) alignment, ATE, rotation error, verdict |
| `src/report.py` | Per-run report, plots, failure breakdown |
| `src/within_sequence.py` | Failure breakdown inside each sequence |
| `src/search.py` | Text search CLI and contact sheets |
| `src/bench_edge.py` | ONNX export, quantisation, latency benchmark |
| `src/export_web.py` | Data for the web viewer |
| `web/index.html` | three.js viewer + in-browser text search |

## Reproduce

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python pycolmap open3d open_clip_torch opencv-python-headless \
    matplotlib scipy onnx onnxscript onnxruntime-gpu==1.22.0 transformers huggingface_hub
# Pascal GPUs (sm_61) need a CUDA 12 build of PyTorch:
uv pip install --python .venv/bin/python torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu126
# TUM RGB-D colour frames + ground truth (mirror of https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
.venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('voviktyl/TUM_RGBD-SLAM', \
    repo_type='dataset', local_dir='data', allow_patterns=['*/rgb/*','*/rgb.txt','*/groundtruth.txt'])"
./run.sh v1 fixed && ./run.sh v2 adaptive
(cd src && ../.venv/bin/python bench_edge.py && WS_RUN=v2 ../.venv/bin/python search.py --sheets ../eval/queries.txt \
    && WS_RUN=v2 ../.venv/bin/python export_web.py && WS_RUN=v2 ../.venv/bin/python within_sequence.py)
python3 -m http.server -d web 8000
```

Runtime on a 20-thread CPU with a GTX 1080 Ti: about 20 minutes for v2 and about 1 hour for v1
(v1's 559-keyframe fr2_xyz dominates).

## Limits

* Public benchmark sequences, not construction-site captures. Offline batch SfM, not real-time
  SLAM or VIO.
* Monocular, so metric scale comes from the evaluation's alignment, not from the method.
* The TUM data came from a Hugging Face mirror (`voviktyl/TUM_RGBD-SLAM`), because the official
  server was too slow. Every frame listed in each sequence's `rgb.txt` is present; the files were
  not checked byte for byte against the official archives. The fr3 structure/texture
  sequences were not on the mirror, so the failure breakdown uses per-frame image scores instead.
* The search hit rate is judged by one person on 12 queries.
* `eval/CRITERIA.md` names ORB corners as the texture score. The code counts corners with
  OpenCV's FAST detector (threshold 20), the corner detector ORB itself uses, and all reported
  texture numbers come from FAST. The rule file was left unchanged so its commit date still holds.

## Next

1. fr1_room: try global SfM (`pycolmap.global_mapping`) and learned features (SuperPoint +
   LightGlue) on the blurred stretch. Model merging across the split is the other route.
2. Temporal non-maximum suppression for search results, and region-level embeddings so small
   objects (mug, box) aren't drowned out by the whole frame.
3. Static int8 calibration so the CPU path passes the accuracy gate.

Data: Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012.
