"""Run logger: JSON lines (one file per stream) plus TensorBoard.

Streams in runs/<run_name>/:
    steps.jsonl   one line per gradient step (losses, accuracies, gradient norm, lr)
    log.jsonl     one line per iteration (self-play, buffer, search and timing statistics)
    eval.jsonl    one line per evaluation (Elo vs Stockfish, match vs previous snapshot, move timing)
    gate.jsonl    one line per gate match (training net vs best net, promoted or not)
    tensorboard/  the same scalars; view with `tensorboard --logdir runs`

On resume, JSONL lines written after the checkpoint are dropped (those iterations are replayed). TensorBoard
event files are append-only, so curves can show the replayed iterations twice; the JSONL files are the record.
"""
import json
import os
import time

from torch.utils.tensorboard import SummaryWriter


def truncate_jsonl(path, max_step: int) -> int:
    """Drops lines whose "step" is above max_step (or that do not parse). Returns the number dropped."""
    if not path.exists():
        return 0
    kept, dropped = [], 0
    for line in path.read_text().splitlines():
        try:
            ok = json.loads(line)["step"] <= max_step
        except (ValueError, KeyError, TypeError):
            ok = False
        if ok:
            kept.append(line)
        else:
            dropped += 1
    if dropped:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(line + "\n" for line in kept))
        os.replace(tmp, path)
    return dropped


class RunLogger:
    def __init__(self, run_dir, keep_until: dict = None):
        """keep_until {stream: step}: on resume, first drop lines after the checkpoint's step in those streams."""
        for name, step in (keep_until or {}).items():
            n = truncate_jsonl(run_dir / f"{name}.jsonl", step)
            if n:
                print(f"{name}.jsonl: dropped {n} lines written after the checkpoint (step > {step})")
        self.files = {name: open(run_dir / f"{name}.jsonl", "a") for name in ("steps", "log", "eval", "gate")}
        self.tb = SummaryWriter(str(run_dir / "tensorboard"), flush_secs=30)   # near-live curves

    def write(self, stream: str, step: int, entry: dict, tb_prefix: str = None):
        """Appends `entry` to <stream>.jsonl. Numeric fields also go to TensorBoard: keys already
        containing a '/' (e.g. "selfplay/mean_plies") are used as tags, others become <tb_prefix>/<key>."""
        entry = {"step": step, "time": time.time(), **entry}
        self.files[stream].write(json.dumps(entry) + "\n")
        self.files[stream].flush()
        prefix = tb_prefix or stream
        for k, v in entry.items():
            if k not in ("step", "time") and isinstance(v, (int, float)) and not isinstance(v, bool):
                self.tb.add_scalar(k if "/" in k else f"{prefix}/{k}", v, step)
        return entry

    def close(self):
        for f in self.files.values():
            f.close()
        self.tb.close()
