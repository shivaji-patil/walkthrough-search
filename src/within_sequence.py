"""Blur/texture breakdown inside each sequence.

The pooled breakdown in report.py mixes sequences: the blurriest third is
mostly fast-motion fr1 frames, the sharpest third mostly fr2/fr3. This splits
each sequence into its own thirds, so sequence difficulty is held fixed.

Usage: WS_RUN=v2 python within_sequence.py  -> results/<run>/within_sequence.md
"""
import json
import os
import statistics
from collections import Counter
from pathlib import Path

RUN = os.environ.get("WS_RUN", "v2")
ROOT = Path(__file__).resolve().parent.parent / "results" / RUN


def thirds(rows, key):
    rows = sorted(rows, key=lambda r: r[key])
    n = len(rows) // 3
    return [rows[:n], rows[n:len(rows) - n], rows[len(rows) - n:]]


def cell(part):
    reg = [r for r in part if r["registered"]]
    errs = [r["err_m"] for r in reg if r["err_m"] is not None]
    rate = f"{100 * len(reg) / len(part):.0f}%"
    return f"{rate}, {100 * statistics.median(errs):.1f} cm" if errs else rate


def main():
    seqs = {p.parent.name: json.load(open(p)) for p in sorted(ROOT.glob("*/per_frame.json"))}
    pooled = [dict(r, seq=s) for s, rows in seqs.items() for r in rows]
    out = [f"# Within-sequence breakdown ({RUN})", "",
           "Each sequence split into its own thirds. Cells: registered, median error.", ""]
    for key in ("blur", "texture"):
        out += [f"## {key} (low → high)", "", "| Sequence | Frames | Lowest third | Middle third | Highest third |",
                "|---|---|---|---|---|"]
        for s, rows in seqs.items():
            out.append(f"| {s} | {len(rows)} | " + " | ".join(cell(p) for p in thirds(rows, key)) + " |")
        low, _, high = thirds(pooled, key)
        out += ["", "Pooled thirds by sequence: lowest " + str(dict(Counter(r["seq"] for r in low)))
                + "; highest " + str(dict(Counter(r["seq"] for r in high))), ""]
    (ROOT / "within_sequence.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
