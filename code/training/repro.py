"""Reproducibility records written into the run directory at every (re)start of train_selfplay.py.

    config.json      the full Config of the first start. Reproduce with Config.load(...), or
                     `python long_run.py --config <run>/config.json`.
    config_<time>.json  written on a restart whose config differs from config.json (e.g. moved lr milestones)
    run_info.jsonl   one line per start: time, iteration, git commit + dirty flag, Python / torch / CUDA versions,
                     GPU, CPU count, seed, and the size + SHA-256 of the input files (warm-start weights and
                     supervised dataset), so a result can be traced to the exact code and data.
    git_diff_<time>.patch  the uncommitted changes, if the working tree was dirty
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from config import Config

CODE_DIR = Path(__file__).resolve().parent.parent


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=CODE_DIR, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def file_info(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def environment() -> dict:
    cuda = torch.cuda.is_available()
    env = {
        "python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
        "numpy": np.__version__, "cuda": torch.version.cuda if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None, "cpu_count": os.cpu_count(),
    }
    if "torch_xla" in sys.modules:   # imported only when a TPU was looked for
        try:
            import torch_xla
            import torch_xla.runtime as xr
            env |= {"torch_xla": torch_xla.__version__, "xla_device_type": xr.device_type(),
                    "tpu_type": os.environ.get("TPU_ACCELERATOR_TYPE")}
        except Exception as e:
            env["torch_xla_error"] = str(e)
    return env


def record_start(cfg: Config, run: Path, iteration: int, inputs: dict):
    """Writes config.json (first start) or config_<time>.json (changed config), and a run_info.jsonl line."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    current = cfg.to_dict()
    first = run / "config.json"
    config_file = first.name
    if not first.exists():
        cfg.save(first)
    elif json.loads(first.read_text()) != current:
        config_file = f"config_{stamp}.json"
        cfg.save(run / config_file)
        print(f"Config differs from config.json; saved as {config_file}")
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    info = {"time": stamp, "iteration": iteration, "seed": cfg.train.seed, "config_file": config_file,
            "git_commit": commit, "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": bool(status) if status is not None else None,
            "argv": sys.argv, "environment": environment(),
            "inputs": {k: file_info(p) for k, p in inputs.items()}}
    if info["git_dirty"]:
        diff = _git("diff", "HEAD")
        info["git_diff_file"] = f"git_diff_{stamp}.patch"
        (run / info["git_diff_file"]).write_text(diff or "")
        print(f"Warning: uncommitted code changes; saved as {info['git_diff_file']}")
    with open(run / "run_info.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")
    return info
