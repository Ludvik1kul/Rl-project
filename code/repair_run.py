"""Repairs a run directory after an accidental fresh start on top of an earlier run.

Before the fix of Dec 2026, a run whose latest.pt was missing or renamed started again from the warm start in
the same directory: its logs were appended to the old ones (the step counter goes back) and it wrote its own
TensorBoard file. This script
    1. cuts every JSONL log at the first line whose step is not above the previous one,
    2. deletes the TensorBoard event files of the fresh start (created at or after its first log line),
    3. renames latest.pt.bak back to latest.pt if latest.pt is missing.
best.pt is rewritten from latest.pt when training resumes. Lines logged after the checkpoint are dropped by
the resume itself.

    python repair_run.py <run_dir>            # show what would change
    python repair_run.py <run_dir> --apply    # change it
"""
import argparse
import json
import os
from pathlib import Path

STREAMS = ("steps", "log", "eval", "gate")


def first_reset(lines):
    """Index of the first line whose step is not above the previous line's step (len(lines) if none)."""
    steps = [json.loads(l)["step"] for l in lines]
    return next((i for i in range(1, len(steps)) if steps[i] <= steps[i - 1]), len(lines))


def plan(run: Path) -> dict:
    cuts, reset_times = {}, []
    for name in STREAMS:
        path = run / f"{name}.jsonl"
        if not path.exists():
            continue
        lines = [l for l in path.read_text().splitlines() if l.strip()]
        cut = first_reset(lines)
        cuts[name] = (cut, len(lines))
        if cut < len(lines):
            reset_times.append(json.loads(lines[cut])["time"])
    # The fresh start's event file was created when it started, so before its first log line: the newest
    # event file created no later than the earliest removed line, and every file after it.
    events = sorted((run / "tensorboard").glob("events.out.tfevents.*"), key=lambda p: int(p.name.split(".")[3]))
    tb_remove = []
    if reset_times:
        t_reset = min(reset_times)
        before = [p for p in events if int(p.name.split(".")[3]) <= t_reset]
        start = events.index(before[-1]) if before else 0
        tb_remove = events[start:]
    restore = not (run / "latest.pt").exists() and (run / "latest.pt.bak").exists()
    return {"cuts": cuts, "tb_remove": tb_remove, "restore": restore}


def apply(run: Path, p: dict):
    for name, (cut, n) in p["cuts"].items():
        if cut < n:
            path = run / f"{name}.jsonl"
            lines = [l for l in path.read_text().splitlines() if l.strip()]
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text("".join(line + "\n" for line in lines[:cut]))
            os.replace(tmp, path)
    for f in p["tb_remove"]:
        f.unlink()
    if p["restore"]:
        os.replace(run / "latest.pt.bak", run / "latest.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--apply", action="store_true", help="make the changes (default: only show them)")
    args = ap.parse_args()
    run = Path(args.run_dir)
    p = plan(run)
    for name, (cut, n) in p["cuts"].items():
        print(f"{name}.jsonl: keep {cut} of {n} lines" + (f", remove {n - cut}" if cut < n else ""))
    for f in p["tb_remove"]:
        print(f"tensorboard: remove {f.name}")
    if p["restore"]:
        print("latest.pt.bak -> latest.pt")
    elif not (run / "latest.pt").exists():
        print("WARNING: no latest.pt and no latest.pt.bak; the run cannot resume")
    changes = any(c < n for c, n in p["cuts"].values()) or p["tb_remove"] or p["restore"]
    if not changes:
        print("Nothing to repair.")
    elif args.apply:
        apply(run, p)
        print("Repaired.")
    else:
        print("Dry run: nothing changed. Add --apply to make these changes.")


if __name__ == "__main__":
    main()
