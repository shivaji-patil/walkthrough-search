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

| Sequence (TUM RGB-D) | v1: keyframes ≥ 0.2 s apart | v2: adaptive keyframes |
|---|---|---|
| fr1_desk | **PASS**: 95/95, 2.3 cm | **PASS**: 147/147, 3.2 cm |
| fr1_desk2 | **FAIL**: 50/98 (split in 2), 2.6 cm | **DEGRADED**: 220/220, 7.3 cm |
| fr1_room | **FAIL**: 117/207 (split in 3), 4.1 cm | **FAIL**: 285/445 (split in 7), 6.7 cm |
| fr2_xyz | **PASS**: 559/559, 0.8 cm | **PASS**: 239/239, 0.8 cm |
| fr3_long_office_household (22 m loop) | **PASS**: 405/405, 1.0 cm | **PASS**: 256/256, 1.3 cm |

v1 has 3 PASS and 2 FAIL. v2 has 3 PASS, 1 DEGRADED and 1 FAIL. Full tables:
[results/v1/REPORT.md](results/v1/REPORT.md), [results/v2/REPORT.md](results/v2/REPORT.md).

**What v2 changed, and what it cost.** v1 split both fast-moving fr1 sequences into separate
models. The splits fall in stretches of fast camera motion; my hypothesis is that keyframes at
least 0.2 s apart (median about 0.23 s on fr1) no longer overlapped enough there. Overlap and
inliers at the split points were not measured, so this is not proven. v2 tracks corners from
the last keyframe with Lucas-Kanade and starts a new keyframe when the median flow passes
30 px, when fewer than 70% of the corners tracked into the previous frame survive into the
current one, when fewer than 20 corners are left, or after 0.5 s. (The 70% test is frame to
frame, not against the keyframe, so a slow steady loss of corners does not trigger it; the
20-corner floor and the 0.5 s limit do.) This gave 1.5–2.2 times as many keyframes on fr1 and 0.4–0.6 times as many on the slow sequences.
fr1_desk2 now stays in one piece (220/220), but its ATE is larger: 7.3 cm over 217 scored
poses, against 2.6 cm over the 50 poses of v1's largest model, so the two numbers do not cover
the same part of the path. fr1_room is still broken.
The easy sequences lost a little accuracy (desk 2.3 → 3.2 cm, long office 1.0 → 1.3 cm). It
is a trade-off, not a free win.

### Where SfM loses frames (v2, all 1307 keyframes)

| Third of frames by … | Registered (low → high) | Median error (low → high) |
|---|---|---|
| sharpness (variance of Laplacian) | 75% → 91% → 97% | 4.2 → 2.8 → 0.8 cm |
| texture (FAST corners) | 77% → 89% → 97% | 3.9 → 2.7 → 0.8 cm |

Both claims ("blur hurts" and "blank surfaces hurt") meet the pre-set directional rule: the
worst third is worse on both registration and error. (Texture is counted with FAST corners
where the rule named ORB; see Limits.)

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

CLIP ViT-B/32 (OpenAI weights) embeds every keyframe (1,307 of the 8,869 RGB frames in v2). A
text query ranks all keyframes across all sequences, and a hit on a registered keyframe is
shown as a camera frustum at its reconstructed position. On the fixed 12-query list in
`eval/queries.txt`, **8 of 12** have a correct frame in the top 5, judged by eye from the
contact sheets in `results/v2/search/`:

* Hits: monitor, keyboard, chair, teddy bear, plant, poster, coffee mug, whiteboard.
* Misses: bookshelf, cardboard box, door, white wall. "Door" and "white wall" both return
  white sliding-door cabinets, so plain white surfaces confuse retrieval as they confuse SfM.
* Top-5 lists are often neighbouring frames of one view. Temporal non-maximum suppression is
  the obvious next step.
* Retrieval is not the same as localisation: 26 of the 60 top-5 frames have no 3D position,
  because they fall in fr1_room's unregistered stretch. For two of the eight hits (poster,
  whiteboard) none of the five frames has a position.

The same embeddings supply **loop-closure candidates** for SfM: frames that look alike but are
more than 30 keyframes apart get matched as well as the sequential window.

In the browser, transformers.js embeds the typed text (`Xenova/clip-vit-base-patch32`). The
Python side matches Hugging Face `openai/clip-vit-base-patch32` to cosine 1.0000 on three
queries ([checks/edge_checks.json](checks/edge_checks.json)); the transformers.js port itself
was not compared numerically. Where the model cannot be downloaded, the page falls back to precomputed query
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

Notes: times are warm medians of the encoder alone on preprocessed input. In ONNX Runtime fp16
is *slower* than fp32 on this Pascal GPU, whose fp16 throughput is limited; in PyTorch fp16 is
slightly faster (5.4 vs 5.8 ms). The ORT CPU rows use ONNX Runtime's default thread count,
which is the 10 physical cores. Dynamic int8 saves 42% of CPU time but fails the accuracy gate.
The table's cosines were computed in batches of 16 on 64 frames spread over all RGB frames; a
recheck at batch 1 on 64 v2 keyframes gives int8 a minimum cosine of 0.969 (3 of 64 frames
below 0.98), so it still fails. Per-channel dynamic int8 came out much worse (minimum cosine
0.34 in the recheck) and was dropped. Recheck: [checks/edge_checks.py](checks/edge_checks.py).
Calibrated static quantisation is the next thing to try. Full output: [results/edge/BENCH.md](results/edge/BENCH.md).

## Calibration finding

TUM's published fr1 model has five distortion terms, with k3 = 1.1633. Passed into COLMAP's
`FULL_OPENCV` model, it registered **0 of 95** fr1_desk keyframes. The cause is a COLMAP
sanity check: the mapper rejects any camera with a distortion parameter above
`max_extra_param` (default 1.0), and k3 = 1.1633 is above it. My first explanation, that the
large k3 broke COLMAP's undistortion, was wrong; an independent review pointed to the limit.
[checks/calib_k3.py](checks/calib_k3.py) reruns fr1_desk on the same keyframes and pairs:

| Camera model | `max_extra_param` | Registered | ATE RMSE |
|---|---|---|---|
| `OPENCV`, k3 dropped (used in v1 and v2) | 1.0 | 95/95 | 2.4 cm |
| `FULL_OPENCV`, published 5 terms | 1.0 | 0/95 (camera rejected) | n/a |
| `FULL_OPENCV`, published 5 terms | 2.0 | 95/95 | 1.5 cm |

So dropping k3 let the camera pass the check but cost accuracy. All v1 and v2 results use the
4-term model, for fr2 too (its published k3 = 0.9172 was also dropped, although it is under the
limit). The first row reruns the published v1 fr1_desk result (2.3 cm) as 2.4 cm, so a rerun
moves by about 0.1 cm. The intrinsics are held fixed during bundle adjustment, because they
are known.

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
| `checks/` | Rechecks after the first review: calibration limit, edge-benchmark accuracy |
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
* Rotation errors in the reports were recomputed on 2026-12-17 after a fix: TUM quaternions
  are rounded and were not normalised, which turned small errors into 0°. Only long office
  changed noticeably (v1 0.74° → 0.61°, v2 0.77° → 0.70°). Positions and verdicts did not
  change.
* `eval/CRITERIA.md` names ORB corners as the texture score. The code counts corners with
  OpenCV's FAST detector (threshold 20), the corner detector ORB itself uses, and all reported
  texture numbers come from FAST. The rule file was left unchanged so its commit date still holds.

## Next

1. Rerun v1 and v2 with the published 5-term calibration and `max_extra_param` raised, since
   it lowered fr1_desk's ATE from 2.4 to 1.5 cm.
2. fr1_room: try global SfM (`pycolmap.global_mapping`) and learned features (SuperPoint +
   LightGlue) on the blurred stretch. Model merging across the split is the other route.
3. Temporal non-maximum suppression for search results, and region-level embeddings so small
   objects (mug, box) aren't drowned out by the whole frame.
4. Static int8 calibration so the CPU path passes the accuracy gate.

Data: Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012.
The thumbnails and contact sheets are resized frames from the TUM RGB-D dataset, used under
its licence (see <https://cvg.cit.tum.de/data/datasets/rgbd-dataset>).
