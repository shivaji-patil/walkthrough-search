"""Aggregate all sequences into results/REPORT.md plus figures."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tum

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / os.environ.get("WS_RUN", "")


def tertile_table(frames: list[dict], key: str) -> list[dict]:
    vals = np.array([f[key] for f in frames])
    cuts = np.quantile(vals, [1 / 3, 2 / 3])
    rows = []
    for name, lo, hi in [("lowest third", -np.inf, cuts[0]), ("middle third", cuts[0], cuts[1]),
                         ("highest third", cuts[1], np.inf)]:
        sel = [f for f in frames if lo < f[key] <= hi]
        errs = [f["err_m"] for f in sel if f["err_m"] is not None]
        rows.append({"bin": name, "range": (float(max(lo, vals.min())), float(min(hi, vals.max()))),
                     "n": len(sel), "reg_rate": np.mean([f["registered"] for f in sel]),
                     "median_err_cm": 100 * float(np.median(errs)) if errs else None})
    return rows


def plot_trajectories(seqs: list[str]) -> None:
    fig, axes = plt.subplots(1, len(seqs), figsize=(4.2 * len(seqs), 4.2), squeeze=False)
    for ax, s in zip(axes[0], seqs):
        out = RES / s
        kfs = tum.read_keyframes(out / "keyframes.json")
        poses = json.loads((out / "poses.json").read_text())
        gt = np.array([k.gt_xyz for k in kfs if k.gt_xyz is not None])
        ax.plot(gt[:, 0], gt[:, 1], color="#999", lw=2, label="ground truth")
        if (out / "sim3.npy").exists():
            p = np.load(out / "sim3.npy")
            sc, R, t = p[0], p[1:10].reshape(3, 3), p[10:]
            # one line per run of consecutive registered keyframes: never draw across a gap
            runs, cur = [], []
            for k in kfs:
                if k.name in poses:
                    cur.append(poses[k.name]["c"])
                elif cur:
                    runs.append(cur); cur = []
            if cur:
                runs.append(cur)
            for i, run in enumerate(runs):
                a = (sc * (R @ np.array(run).T)).T + t
                ax.plot(a[:, 0], a[:, 1], color="#d9480f", lw=1.2, label="SfM (Sim3-aligned)" if i == 0 else None)
        ev = json.loads((out / "eval.json").read_text())
        ate = f"{100 * ev['ate_rmse_m']:.1f} cm" if ev["ate_rmse_m"] is not None else "n/a"
        ax.set_title(f"{s}\n{ev['verdict']}  ATE {ate}  reg {100 * ev['reg_rate']:.0f}%", fontsize=9)
        ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "trajectories.png", dpi=110)


def plot_quality(frames: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, lab in [(axes[0], "blur", "sharpness (variance of Laplacian, log)"),
                         (axes[1], "texture", "texture (FAST corners, log)")]:
        reg = [f for f in frames if f["err_m"] is not None]
        lost = [f for f in frames if not f["registered"]]
        ax.scatter([f[key] for f in reg], [100 * f["err_m"] for f in reg], s=6, alpha=.5, label="registered")
        ax.scatter([f[key] for f in lost], [0] * len(lost), s=14, marker="x", color="red", label="not registered (y=0)")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1); ax.set_xlabel(lab); ax.set_ylabel("position error (cm)")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "error_vs_quality.png", dpi=110)


def main() -> None:
    seqs = sorted(p.name for p in RES.iterdir() if (p / "eval.json").exists())
    evs = [json.loads((RES / s / "eval.json").read_text()) for s in seqs]
    frames = []
    for s in seqs:
        for f in json.loads((RES / s / "per_frame.json").read_text()):
            f["seq"] = s
            frames.append(f)
    plot_trajectories(seqs)
    plot_quality(frames)

    L = ["# Results", "", "Criteria: [eval/CRITERIA.md](../../eval/CRITERIA.md) (committed before any run).", "",
         "| Sequence | Keyframes | Registered | ATE RMSE | ATE median | Rot RMSE | GT path | Models | Loop pairs | Time | Verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in evs:
        f = lambda v, m=100, u=" cm": "n/a" if v is None else f"{m * v:.1f}{u}"
        L.append(f"| {e['sequence'].replace('rgbd_dataset_', '')} | {e['keyframes']} | {100 * e['reg_rate']:.0f}% "
                 f"| {f(e['ate_rmse_m'])} | {f(e['ate_median_m'])} | {f(e['rot_rmse_deg'], 1, '°')} "
                 f"| {e['gt_path_len_m']:.1f} m | {e['sfm']['models']} | {e['sfm']['loop_pairs']} "
                 f"| {e['sfm']['seconds']:.0f} s | **{e['verdict']}** |")
    L += ["", "![trajectories](trajectories.png)", "", "## Failure breakdown by image quality",
          "", f"All {len(frames)} keyframes pooled across sequences, split into thirds per score.", ""]
    verdicts, breakdown = {}, {}
    for key, lab in [("blur", "Sharpness (variance of Laplacian; low = motion blur)"),
                     ("texture", "Texture (FAST corners; low = blank surface)")]:
        rows = tertile_table(frames, key)
        breakdown[key] = rows
        L += [f"### {lab}", "", "| Bin | Range | Frames | Registered | Median error |", "|---|---|---|---|---|"]
        for r in rows:
            me = "n/a" if r["median_err_cm"] is None else f"{r['median_err_cm']:.1f} cm"
            L.append(f"| {r['bin']} | {r['range'][0]:.0f}–{r['range'][1]:.0f} | {r['n']} | {100 * r['reg_rate']:.0f}% | {me} |")
        lo, hi = rows[0], rows[2]
        worse = (lo["reg_rate"] < hi["reg_rate"] and lo["median_err_cm"] is not None
                 and hi["median_err_cm"] is not None and lo["median_err_cm"] > hi["median_err_cm"])
        verdicts[key] = worse
        L += ["", f"Claim 'low {dict(blur='sharpness').get(key, key)} hurts SfM' (worse on both registration and error): "
              f"**{'SUPPORTED' if worse else 'NOT SUPPORTED'}**", ""]
    L += ["![error vs quality](error_vs_quality.png)", ""]
    (RES / "REPORT.md").write_text("\n".join(L))
    (RES / "breakdown.json").write_text(json.dumps({"rows": breakdown, "supported": verdicts}, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
