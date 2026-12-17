# Results

Criteria: [eval/CRITERIA.md](../../eval/CRITERIA.md) (committed before any run).

| Sequence | Keyframes | Registered | ATE RMSE | ATE median | Rot RMSE | GT path | Models | Loop pairs | Time | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| freiburg1_desk | 95 | 100% | 2.3 cm | 1.8 cm | 2.4° | 9.3 m | 1 | 186 | 46 s | **PASS** |
| freiburg1_desk2 | 98 | 51% | 2.6 cm | 1.8 cm | 2.8° | 9.8 m | 2 | 199 | 36 s | **FAIL** |
| freiburg1_room | 207 | 57% | 4.1 cm | 3.0 cm | 2.2° | 15.9 m | 3 | 332 | 70 s | **FAIL** |
| freiburg2_xyz | 559 | 100% | 0.8 cm | 0.5 cm | 1.6° | 7.3 m | 1 | 1472 | 2930 s | **PASS** |
| freiburg3_long_office_household | 405 | 100% | 1.0 cm | 0.8 cm | 0.6° | 22.1 m | 1 | 457 | 241 s | **PASS** |

![trajectories](trajectories.png)

## Failure breakdown by image quality

All 1364 keyframes pooled across sequences, split into thirds per score.

### Sharpness (variance of Laplacian; low = motion blur)

| Bin | Range | Frames | Registered | Median error |
|---|---|---|---|---|
| lowest third | 19–236 | 455 | 76% | 1.6 cm |
| middle third | 236–330 | 454 | 96% | 0.8 cm |
| highest third | 330–724 | 455 | 98% | 0.6 cm |

Claim 'low sharpness hurts SfM' (worse on both registration and error): **SUPPORTED**

### Texture (FAST corners; low = blank surface)

| Bin | Range | Frames | Registered | Median error |
|---|---|---|---|---|
| lowest third | 19–1099 | 455 | 77% | 1.3 cm |
| middle third | 1099–1478 | 455 | 95% | 0.7 cm |
| highest third | 1478–2536 | 454 | 98% | 0.6 cm |

Claim 'low texture hurts SfM' (worse on both registration and error): **SUPPORTED**

![error vs quality](error_vs_quality.png)
