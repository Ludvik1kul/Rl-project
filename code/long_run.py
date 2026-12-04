"""Long self-play runs, supervised so they can run for days.

Runs (--run, stored in C:/Users/<you>/rl_runs/<run> by default, outside OneDrive; --runs-dir to change):
    sp64       from the Stockfish warm start; first 30 plies sampled by visit count, lr 1e-4
    scratch64  from random weights, Gumbel paper move selection on every ply, self-play by the gated
               best net only (AlphaGo Zero), value target = game result
    anchor64   sp64 plus: KL policy loss, KL anchor to the gated best net, 25% warm-start positions in every
               batch, self-play and matches in worker processes, bf16. For one A100 on Colab
               (colab_anchor64.ipynb)

The supervisor keeps Windows awake, serves TensorBoard and restarts training after a crash; training
resumes exactly from the last checkpoint (latest.pt + buffer.npz, see train_selfplay.py).

    python long_run.py --run anchor64                  # the real run
    python long_run.py --run anchor64 --dry-run        # 2 short iterations in test_run/<run>_dry
    python long_run.py --run anchor64 --set anchor.kl_weight=1.0 train.seed=1   # overrides
    python long_run.py --config <run_dir>/config.json  # rerun from a saved config (reproduction)

Every start writes config.json / run_info.jsonl into the run directory (training/repro.py).
Stop with Ctrl+C. Rerunning the same command resumes.
"""
import argparse
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from config import ROOT, Config, apply_overrides

WARMSTART = ROOT / "runs" / "v2" / "warmstart.pt"     # Stockfish-labelled warm start (epoch 3)
RUNS_DIR = Path.home() / "rl_runs"                    # local, not synced by OneDrive
MAX_CRASHES, CRASH_WINDOW = 5, 30 * 60                # give up after 5 crashes within 30 minutes


RUNS = ("sp64", "scratch64", "anchor64")


def make_config(run: str, dry_run: bool, runs_dir: Path = RUNS_DIR) -> Config:
    cfg = Config()
    cfg.mcts.n_simulations = 64
    cfg.train_eval.initial_elo = 1320  # Stockfish's minimum
    if run in ("sp64", "anchor64"):
        cfg.selfplay.explore_plies = 30    # first 30 plies: play a move sampled by root visit counts
        cfg.train.lr = 1e-4
    if run == "anchor64":
        # sp64 never passed a gate in 430 iterations (score ~0.35 vs the warm start): the training net drifted
        # away from the supervised knowledge. Three counter-measures, each switchable:
        cfg.train.policy_loss = "kl"           # same gradient as "ce"; loss reads as distance to the target
        cfg.anchor.target = "best"             # stay close to the net that must be beaten (= warm start
        cfg.anchor.kl_weight = 0.5             #   until the first promotion), reverse KL(net || best)
        cfg.anchor.kl_direction = "reverse"
        cfg.supervised.fraction = 0.25         # 25% of each batch from the warm-start training split
        cfg.supervised.policy_target = "human"
        cfg.parallel.n_workers = -1            # cpu_count - 1 self-play / match processes on the one GPU
        cfg.device.amp = "bf16"
    elif run == "scratch64":
        # Every move is the search's own choice (Gumbel paper): the action left after sequential halving,
        # argmax of g + logits + sigma(q). explore_plies = 0, Gumbel noise on every ply, no resignation,
        # so every value target is the real game result. lr stays at the default 1e-3 (random start).
        cfg.selfplay.explore_plies = 0
        cfg.selfplay.resign = False
        cfg.gate.selfplay_best = True      # games only come from a net that won its gate match
        # Larger, closer to AlphaZero (20x256, value head 1 filter -> 256): 12x128 costs ~30% self-play speed
        # over 8x96 on this laptop, since most self-play time is the Python search, not the network.
        cfg.model.n_blocks, cfg.model.channels = 12, 128
        cfg.model.value_channels, cfg.model.value_hidden = 1, 256
        # 24 hours in total, ~25k training steps expected; step decay 1e-3 -> 1e-4 -> 1e-5 (AlphaZero
        # pattern, compressed). The lr follows global_step, so the milestones can be moved on a restart.
        cfg.train.time_limit_hours = 24
        cfg.train.lr_milestones = (15_000, 21_000)
    cfg.paths.runs_dir, cfg.run_name = runs_dir, run
    if dry_run:
        cfg.paths.runs_dir, cfg.run_name = ROOT / "test_run", run + "_dry"
        cfg.train.n_iterations = 2
        cfg.selfplay.games_per_iteration = cfg.selfplay.n_parallel_games = 16
        cfg.train.min_buffer_size = 500
        cfg.train.checkpoint_every = 1
        cfg.train.lr_milestones = (20, 60)
        cfg.train_eval.every, cfg.train_eval.n_games, cfg.train_eval.match_games = 2, 4, 2
        cfg.train_eval.timing_positions = 5
        cfg.gate.every, cfg.gate.n_games = 2, 4
        cfg.supervised.val_positions = 1000
        if cfg.parallel.n_workers:
            cfg.parallel.n_workers = 2
    return cfg


def build_config(args) -> Config:
    """--config file (exact reproduction) or the named run, then --set overrides."""
    if args.config:
        cfg = Config.load(args.config)
        if args.runs_dir:
            cfg.paths.runs_dir = Path(args.runs_dir)
    else:
        cfg = make_config(args.run, args.dry_run, Path(args.runs_dir) if args.runs_dir else RUNS_DIR)
    if args.dataset:
        cfg.paths.warmstart_dataset = Path(args.dataset)
    apply_overrides(cfg, args.set or [])
    return cfg


def keep_awake():
    """Ask Windows not to sleep while this process runs (no admin rights, reverts when it exits)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS | SYSTEM_REQUIRED


def start_tensorboard(logdir: Path, port: int):
    with socket.socket() as s:
        if s.connect_ex(("localhost", port)) == 0:
            print(f"Port {port} is in use; not starting TensorBoard (open http://localhost:{port})")
            return None
    exe = Path(sys.executable).with_name("tensorboard.exe" if sys.platform == "win32" else "tensorboard")
    proc = subprocess.Popen([str(exe), "--logdir", str(logdir), "--port", str(port), "--reload_interval", "30"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"TensorBoard: http://localhost:{port}  (logdir {logdir})")
    return proc


def supervise(args, argv):
    cfg = build_config(args)
    run = cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)
    warmstart = Path(args.warmstart) if args.warmstart else WARMSTART
    from_ws = bool(args.warmstart) if args.config else args.run in ("sp64", "anchor64")
    needs_ws = from_ws or cfg.anchor.target == "warmstart"
    if needs_ws and not (run / "warmstart.pt").exists() and not (run / "latest.pt").exists():
        shutil.copy(warmstart, run / "warmstart.pt")
    keep_awake()
    tb = None if args.no_tensorboard else start_tensorboard(cfg.paths.runs_dir, args.port)
    crashes = []
    cmd = [sys.executable, "-u", __file__, "--worker"] + argv
    try:
        while True:
            with open(run / "console.log", "a") as log:
                log.write(f"\n===== start {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
                log.flush()
                code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=Path(__file__).parent)
            if code == 0:
                print("Training finished.")
                break
            now = time.time()
            crashes = [t for t in crashes if now - t < CRASH_WINDOW] + [now]
            print(f"{time.strftime('%H:%M:%S')} training exited with code {code} (see {run / 'console.log'})")
            if len(crashes) >= MAX_CRASHES:
                print(f"{MAX_CRASHES} crashes within {CRASH_WINDOW // 60} minutes; giving up.")
                break
            time.sleep(60)
            print("Restarting; training resumes from the last checkpoint.")
    except KeyboardInterrupt:
        print("Stopped. Rerun the same command to resume from the last checkpoint.")
    finally:
        if tb is not None and not args.dry_run:
            tb.terminate()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=RUNS, default="sp64")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--no-tensorboard", action="store_true", help="e.g. on Colab, where %%tensorboard is used")
    ap.add_argument("--runs-dir", help=f"parent folder of the run directory (default {RUNS_DIR})")
    ap.add_argument("--warmstart", help=f"warm-start weights copied into a new run (default {WARMSTART})")
    ap.add_argument("--dataset", help="supervised dataset (default paths.warmstart_dataset)")
    ap.add_argument("--config", help="config.json of an earlier run: reproduce it exactly")
    ap.add_argument("--set", nargs="*", metavar="SECTION.FIELD=VALUE", help="config overrides")
    argv = sys.argv[1:]
    args = ap.parse_args()
    if args.worker:
        import train_selfplay
        train_selfplay.main(build_config(args))
    else:
        supervise(args, argv)
