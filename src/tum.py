"""TUM RGB-D sequence loading: keyframes, ground truth, camera models, image quality."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

# Published calibration (https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).
# fr1 images are distorted; fr3 images are already undistorted by the sensor driver.
# FINDING: the published 5-term model (k3 = 1.1633 for fr1) in COLMAP's FULL_OPENCV registers
# 0/95 fr1_desk keyframes, because COLMAP rejects cameras with a distortion parameter above
# max_extra_param (default 1.0). Dropping k3 (OPENCV: k1 k2 p1 p2) registers 95/95 at 2.4 cm;
# keeping k3 with the limit raised to 2.0 registers 95/95 at 1.5 cm (checks/calib_k3.py).
# v1 and v2 use the 4-term model below. See README "Calibration finding".
CAMERAS = {
    "freiburg1": ("OPENCV",  # fx fy cx cy k1 k2 p1 p2   (published k3 = 1.1633 dropped)
                  [517.3, 516.5, 318.6, 255.3, 0.2624, -0.9531, -0.0054, 0.0026]),
    "freiburg2": ("OPENCV",  # published k3 = 0.9172 dropped
                  [520.9, 521.0, 325.1, 249.7, 0.2312, -0.7849, -0.0033, -0.0001]),
    "freiburg3": ("PINHOLE", [535.4, 539.2, 320.1, 247.6]),
}


def camera_for(seq_dir: Path) -> tuple[str, list[float]]:
    for key, cam in CAMERAS.items():
        if key in seq_dir.name:
            return cam
    raise ValueError(f"unknown TUM camera for {seq_dir}")


def _read_list(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            rows.append(line.split())
    return rows


@dataclass
class Keyframe:
    idx: int            # index among keyframes
    name: str           # path relative to the sequence dir, e.g. rgb/1305031102.175304.png
    t: float            # timestamp, seconds
    gt_xyz: list[float] | None   # ground-truth camera centre (world), metres
    gt_quat: list[float] | None  # qx qy qz qw
    blur: float = 0.0   # variance of Laplacian, low = blurred
    texture: int = 0    # FAST corners, low = blank surface


def adaptive_times(seq_dir: Path, rgb: list[tuple[float, str]], max_flow_px: float = 30.0,
                   min_tracked: float = 0.7, max_gap_s: float = 0.5) -> set[float]:
    """v2 keyframing: start a new keyframe when the image has moved too far from the last one.

    Corners from the last keyframe are tracked frame to frame with pyramidal Lucas-Kanade.
    A new keyframe is taken when their median displacement exceeds `max_flow_px`, when fewer
    than `min_tracked` of the corners tracked into the previous frame survive into this one
    (a frame-to-frame rate, not relative to the keyframe), when fewer than 20 corners are
    left, or after `max_gap_s` seconds. Fast motion therefore
    gets dense keyframes and slow motion sparse ones, instead of a fixed clock.
    """
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    keep, prev, p0, cur, t_kf = set(), None, None, None, -1e9
    for t, name in rgb:
        g = cv2.imread(str(seq_dir / name), cv2.IMREAD_GRAYSCALE)
        new_kf = p0 is None or len(p0) < 20 or t - t_kf >= max_gap_s
        if not new_kf:
            cur, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, cur, None, **lk)
            ok = st.ravel() == 1
            if ok.mean() < min_tracked or np.median(np.linalg.norm((cur - p0)[ok], axis=-1)) > max_flow_px:
                new_kf = True
            else:
                p0, cur = p0[ok], cur[ok]
        if new_kf:
            keep.add(t); t_kf = t
            p0 = cv2.goodFeaturesToTrack(g, 300, 0.01, 8)
            cur = p0
        prev = g
    return keep


def load_keyframes(seq_dir: Path, period_s: float = 0.2, max_gt_dt: float = 0.02,
                   mode: str = "fixed") -> list[Keyframe]:
    """Pick keyframes (fixed: every `period_s` s; adaptive: by image motion) and attach the nearest GT pose."""
    rgb = [(float(r[0]), r[1]) for r in _read_list(seq_dir / "rgb.txt")]
    gt = np.array([[float(v) for v in r] for r in _read_list(seq_dir / "groundtruth.txt")])
    chosen = adaptive_times(seq_dir, rgb) if mode == "adaptive" else None
    kfs: list[Keyframe] = []
    last = -1e9
    for t, name in rgb:
        if chosen is not None:
            if t not in chosen:
                continue
        elif t - last < period_s:
            continue
        last = t
        j = int(np.argmin(np.abs(gt[:, 0] - t)))
        ok = abs(gt[j, 0] - t) <= max_gt_dt
        kfs.append(Keyframe(len(kfs), name, t,
                            gt[j, 1:4].tolist() if ok else None,
                            gt[j, 4:8].tolist() if ok else None))
    fast = cv2.FastFeatureDetector_create(threshold=20)
    for kf in kfs:
        g = cv2.imread(str(seq_dir / kf.name), cv2.IMREAD_GRAYSCALE)
        kf.blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
        kf.texture = len(fast.detect(g))
    return kfs


def save_keyframes(kfs: list[Keyframe], path: Path) -> None:
    path.write_text(json.dumps([asdict(k) for k in kfs], indent=1))


def read_keyframes(path: Path) -> list[Keyframe]:
    return [Keyframe(**d) for d in json.loads(path.read_text())]
