# Results

Criteria: [eval/CRITERIA.md](../../eval/CRITERIA.md) (committed before any run).

| Sequence | Keyframes | Registered | ATE RMSE | ATE median | Rot RMSE | GT path | Models | Loop pairs | Time | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| freiburg1_desk | 147 | 100% | 3.2 cm | 2.3 cm | 2.7° | 9.3 m | 1 | 332 | 60 s | **PASS** |
| freiburg1_desk2 | 220 | 100% | 7.3 cm | 5.2 cm | 6.0° | 9.8 m | 1 | 502 | 81 s | **DEGRADED** |
| freiburg1_room | 445 | 64% | 6.7 cm | 4.6 cm | 6.6° | 15.9 m | 7 | 809 | 243 s | **FAIL** |
| freiburg2_xyz | 239 | 100% | 0.8 cm | 0.5 cm | 1.7° | 7.2 m | 1 | 627 | 666 s | **PASS** |
| freiburg3_long_office_household | 256 | 100% | 1.3 cm | 1.1 cm | 0.7° | 21.9 m | 1 | 236 | 103 s | **PASS** |

![trajectories](trajectories.png)

## Failure breakdown by image quality

All 1307 keyframes pooled across sequences, split into thirds per score.

### Sharpness (variance of Laplacian; low = motion blur)

| Bin | Range | Frames | Registered | Median error |
|---|---|---|---|---|
| lowest third | 15–141 | 436 | 75% | 4.2 cm |
| middle third | 141–243 | 435 | 91% | 2.8 cm |
| highest third | 243–725 | 436 | 97% | 0.8 cm |

Claim 'low sharpness hurts SfM' (worse on both registration and error): **SUPPORTED**

### Texture (FAST corners; low = blank surface)

| Bin | Range | Frames | Registered | Median error |
|---|---|---|---|---|
| lowest third | 19–700 | 436 | 77% | 3.9 cm |
| middle third | 700–1174 | 436 | 89% | 2.7 cm |
| highest third | 1174–2564 | 435 | 97% | 0.8 cm |

Claim 'low texture hurts SfM' (worse on both registration and error): **SUPPORTED**

![error vs quality](error_vs_quality.png)
