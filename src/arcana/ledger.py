"""Compute ledger (CLAUDE.md rule 2): one JSON line per Colab session/run in results/compute_ledger.jsonl.

Records the actual GPU type and the compute-unit rate read from the Colab UI, with hours and units. Append only:
existing lines are never rewritten. Say in `note` how each number was obtained (UI reading, session timestamps,
estimate).

    python -m arcana.ledger add --run-id <id> --gpu-type A100-SXM4-80GB --units-per-hour 13.1 \\
        --hours 1.32 --units 17.3 --note "how the numbers were obtained" [--date 2026-12-27]
    python -m arcana.ledger list
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[2] / "results" / "compute_ledger.jsonl"


def append(run_id: str, gpu_type: str, units_per_hour: float | None, hours: float | None, units: float | None,
           note: str, *, path: str | Path | None = None, date: str | None = None, **extra) -> dict:
    """Append one entry. units/hours may be None when unknown (never fill them with guesses)."""
    if not run_id or not gpu_type:
        raise ValueError("run_id and gpu_type are required")
    if not note:
        raise ValueError("note is required: say how the numbers were obtained")
    for k, v in (("units_per_hour", units_per_hour), ("hours", hours), ("units", units)):
        if v is not None and (not isinstance(v, (int, float)) or v < 0):
            raise ValueError(f"{k} must be a non-negative number or None")
    entry = {"date": date or time.strftime("%Y-%m-%d", time.gmtime()),
             "logged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "run_id": run_id, "gpu_type": gpu_type, "units_per_hour": units_per_hour, "hours": hours,
             "units": units, "note": note, **extra}
    p = Path(path) if path else LEDGER
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read(path: str | Path | None = None) -> list[dict]:
    p = Path(path) if path else LEDGER
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Append to / list results/compute_ledger.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ad = sub.add_parser("add")
    ad.add_argument("--run-id", required=True)
    ad.add_argument("--gpu-type", required=True, help="as shown by nvidia-smi / torch, e.g. A100-SXM4-80GB")
    ad.add_argument("--units-per-hour", type=float, help="rate read from the Colab UI")
    ad.add_argument("--hours", type=float)
    ad.add_argument("--units", type=float)
    ad.add_argument("--note", required=True)
    ad.add_argument("--date")
    ad.add_argument("--path")
    ls = sub.add_parser("list")
    ls.add_argument("--path")
    a = ap.parse_args(argv)
    if a.cmd == "add":
        e = append(a.run_id, a.gpu_type, a.units_per_hour, a.hours, a.units, a.note, path=a.path, date=a.date)
        print("LEDGER_APPENDED", json.dumps(e, ensure_ascii=False))
        return 0
    rows = read(a.path)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    total_h = sum(r["hours"] for r in rows if r.get("hours") is not None)
    total_u = sum(r["units"] for r in rows if r.get("units") is not None)
    print(f"LEDGER entries={len(rows)} hours={round(total_h, 2)} units={round(total_u, 1)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
