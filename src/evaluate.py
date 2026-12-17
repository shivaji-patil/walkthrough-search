"""Score one reconstruction against TUM ground truth using eval/CRITERIA.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tum

PASS_REG, PASS_ATE = 0.90, 0.05
DEG_REG, DEG_ATE = 0.70, 0.15


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) minimising ||dst - (s R src + t)||^2. Umeyama 1991."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def quat_to_R(q) -> np.ndarray:
    # TUM quaternions are rounded to 4 decimals (|q| = 1 +- 1e-4). Normalise first: otherwise
    # trace(dR) can exceed 3, the clip below turns small rotation errors into exactly 0 deg.
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def verdict(reg: float, ate: float | None) -> str:
    if ate is not None and reg >= PASS_REG and ate <= PASS_ATE:
        return "PASS"
    if ate is not None and reg >= DEG_REG and ate <= DEG_ATE:
        return "DEGRADED"
    return "FAIL"


def evaluate(out: Path) -> dict:
    kfs = tum.read_keyframes(out / "keyframes.json")
    poses = json.loads((out / "poses.json").read_text())
    info = json.loads((out / "sfm_info.json").read_text())
    both = [k for k in kfs if k.name in poses and k.gt_xyz is not None]
    per_frame = {k.name: {"idx": k.idx, "t": k.t, "blur": k.blur, "texture": k.texture,
                          "registered": k.name in poses, "err_m": None, "rot_err_deg": None}
                 for k in kfs}
    res = {"sequence": info["sequence"], "keyframes": len(kfs), "registered": len(poses),
           "reg_rate": len(poses) / len(kfs), "ate_rmse_m": None, "ate_median_m": None,
           "rot_rmse_deg": None, "scale": None, "gt_path_len_m": None}
    gt_all = np.array([k.gt_xyz for k in kfs if k.gt_xyz is not None])
    res["gt_path_len_m"] = float(np.linalg.norm(np.diff(gt_all, axis=0), axis=1).sum())
    if len(both) >= 3:
        est = np.array([poses[k.name]["c"] for k in both])
        gt = np.array([k.gt_xyz for k in both])
        s, R, t = umeyama(est, gt)
        aligned = (s * (R @ est.T)).T + t
        err = np.linalg.norm(aligned - gt, axis=1)
        rot_errs = []
        for k, e in zip(both, err):
            R_wc_est = R @ np.array(poses[k.name]["R_cw"]).T     # camera->GT world
            dR = quat_to_R(k.gt_quat).T @ R_wc_est
            ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
            per_frame[k.name]["err_m"] = float(e)
            per_frame[k.name]["rot_err_deg"] = float(ang)
            rot_errs.append(ang)
        res.update(ate_rmse_m=float(np.sqrt((err ** 2).mean())), ate_median_m=float(np.median(err)),
                   rot_rmse_deg=float(np.sqrt((np.array(rot_errs) ** 2).mean())), scale=float(s))
        np.save(out / "sim3.npy", np.concatenate([[s], R.ravel(), t]))
    else:
        # too few matched poses to align: drop any sim3.npy left by an earlier run, so that
        # search/export_web/report do not silently use a stale alignment
        (out / "sim3.npy").unlink(missing_ok=True)
    res["verdict"] = verdict(res["reg_rate"], res["ate_rmse_m"])
    res["sfm"] = info
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    (out / "per_frame.json").write_text(json.dumps(list(per_frame.values())))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    r = evaluate(ap.parse_args().out)
    print(json.dumps({k: v for k, v in r.items() if k != "sfm"}, indent=1))
