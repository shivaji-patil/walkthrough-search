"""Bind the hand judgements in results/<run>/search/judged.json to the frames that were judged.

judged.json is written by hand (hit/miss per query, judged by eye from the top-5 contact sheets).
Its "judged_top5" field records, per query, the [seq, name] of the five frames that were looked at.
If search.py is rerun and hits.json changes, the judgements no longer describe the current results,
so they must not be published until the sheets are judged again.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

K = 5


def top5(hits: list[dict]) -> list[list[str]]:
    return [[h["seq"], h["name"]] for h in hits[:K]]


def check(search_dir: Path) -> tuple[dict | None, list[str]]:
    """Return (judged, problems). problems maps to queries whose judgement is not bound to the current top-5."""
    jp, hp = search_dir / "judged.json", search_dir / "hits.json"
    if not jp.exists():
        return None, []
    judged = json.loads(jp.read_text())
    queries = list(judged.get("per_query", {}))
    if "judged_top5" not in judged:
        return judged, [f"{q}: judged.json has no 'judged_top5' field (judgement is unbound)" for q in queries]
    if not hp.exists():
        return judged, [f"{q}: hits.json is missing, cannot compare" for q in queries]
    hits, rec, problems = json.loads(hp.read_text()), judged["judged_top5"], []
    for q in queries:
        if q not in rec:
            problems.append(f"{q}: no judged frames recorded (judgement is unbound)")
        elif q not in hits:
            problems.append(f"{q}: not in hits.json")
        elif [list(f) for f in rec[q]] != top5(hits[q]):
            problems.append(f"{q}: current top-{K} differs from the frames that were judged")
    return judged, problems


def load_for_publish(search_dir: Path) -> dict | None:
    """judged.json if every judgement matches the current top-5 in hits.json, else None (with a warning)."""
    judged, problems = check(search_dir)
    if judged is None:
        return None
    n = len(judged.get("per_query", {}))
    if problems or n != judged.get("total"):
        if n != judged.get("total"):
            problems.append(f"'total' is {judged.get('total')} but {n} queries are judged")
        print(f"WARNING: {search_dir / 'judged.json'} does not match {search_dir / 'hits.json'}; "
              f"NOT publishing the judged {judged.get('hits')}/{judged.get('total')} total or any per-query judgement.\n"
              + "\n".join("  - " + p for p in problems)
              + "\n  Judge the new contact sheets again and update per_query, hits and judged_top5 by hand.",
              file=sys.stderr)
        return None
    return judged


if __name__ == "__main__":
    d = Path(sys.argv[1])
    j, probs = check(d)
    print("no judged.json" if j is None else f"{len(j['per_query']) - len(probs)}/{len(j['per_query'])} judgements bound to current top-{K}")
    for p in probs:
        print("  - " + p)
    sys.exit(1 if probs else 0)
