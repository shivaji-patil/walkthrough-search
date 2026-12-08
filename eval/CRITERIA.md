# Pass/fail criteria (written before any result was produced)

These rules were committed to git before the first reconstruction ran.
The git log is the proof. They are not tuned after seeing numbers.

## Per sequence

The estimated camera path is aligned to ground truth with a similarity
transform (Umeyama, rotation + translation + scale), because monocular SfM
has no metric scale. Then:

| Verdict  | Registered keyframes | ATE RMSE (after Sim(3)) |
|----------|----------------------|-------------------------|
| PASS     | >= 90 %              | <= 5 cm                 |
| DEGRADED | >= 70 %              | <= 15 cm                |
| FAIL     | anything else        |                         |

* "Registered" = keyframes that end up in the **largest** reconstructed
  model. Frames in a second, disconnected model count as lost: a site
  capture that splits in two is a failure for the user.
* ATE is computed on registered frames only, so both numbers are needed.
  A run that registers 40 % of frames with 1 cm error is still a FAIL.

## Per-frame failure breakdown

Every keyframe gets two image-quality scores computed from the image alone:

* **blur** - variance of the Laplacian (low = blurred)
* **texture** - number of detected ORB corners (low = blank wall / drywall)

Keyframes are split into thirds on each score across all sequences, and we
report, per third: registration rate and median position error. The claim
"SfM fails on blank walls and motion blur" is accepted only if the lowest
third is worse than the highest third on **both** registration rate and
median error.

## Language search

A query passes if at least one of its top-5 frames is a correct match,
judged by looking at the frames. The hit rate is reported for a fixed list of
queries written into `eval/queries.txt` before the index was built.

## Edge speed

The image encoder must embed one 224x224 keyframe in <= 50 ms on the target
device for a 10 fps walkthrough to be indexed in real time with headroom.
Reported for: PyTorch GPU, ONNX Runtime GPU fp32/fp16, ONNX Runtime CPU
fp32/int8. A quantized model passes only if its embeddings keep cosine
similarity >= 0.98 to the fp32 model on the same frames.
