"""Self-play and matches in worker processes (ParallelConfig).

The Gumbel search runs in Python on the CPU, so a single process keeps a GPU mostly idle. A WorkerPool
starts n_workers processes; each holds its own copy of the net on the same device and runs its share of the
games, batching its own leaf evaluations. Weights are sent with every task (a few tens of MB).

Determinism: the k-th share of every task always goes to worker k with the seed it is given, and results are
returned in worker order, so a run depends only on train.seed (up to GPU floating-point nondeterminism).
"""
import io
import os
import queue
import time
import traceback

import numpy as np
import torch
import torch.multiprocessing as mp

from config import Config


def n_workers(cfg: Config) -> int:
    n = cfg.parallel.n_workers
    return max((os.cpu_count() or 2) - 1, 1) if n < 0 else n


def resolve_worker_device(cfg: Config, main_device) -> str:
    """ParallelConfig.worker_device; "auto" = the training device type, or "cpu" when training on a TPU."""
    wd = cfg.parallel.worker_device
    if wd != "auto":
        return wd
    return "cpu" if main_device.type == "xla" else main_device.type


def weights_bytes(net) -> bytes:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, buf)
    return buf.getvalue()


def _load_net(cfg: Config, source, device):
    """A ChessNet from a ChessNet (used as is), serialized weights (bytes) or a checkpoint path."""
    from model import ChessNet, load_checkpoint
    if isinstance(source, ChessNet):
        return source
    net = ChessNet(cfg.model)
    if isinstance(source, bytes):
        net.load_state_dict(torch.load(io.BytesIO(source), map_location="cpu"))
    else:
        load_checkpoint(source, net, map_location="cpu")
    return net.to(device)


def make_player(cfg: Config, spec, device):
    """spec: ("net", ChessNet | bytes | path, sims) or ("stockfish", elo, move_time)."""
    from evaluate import AgentPlayer, StockfishPlayer
    if spec[0] == "net":
        return AgentPlayer(cfg, _load_net(cfg, spec[1], device), spec[2], device)
    if spec[0] == "stockfish":
        return StockfishPlayer(cfg, elo=spec[1], move_time=spec[2])
    raise ValueError(f"unknown player spec {spec[0]!r}")


def _player_timing(p):
    return p.search_time, p.n_moves


def local_match(cfg: Config, spec1, spec2, n_games: int, seed, device):
    """play_match in this process. Returns (w, d, l, timing1, timing2) for spec1."""
    from evaluate import play_match
    p1, p2 = make_player(cfg, spec1, device), make_player(cfg, spec2, device)
    try:
        w, d, l = play_match(p1, p2, cfg, np.random.default_rng(seed), n_games, verbose=False)
    finally:
        for p in (p1, p2):
            if hasattr(p, "close"):
                p.close()
    return w, d, l, _player_timing(p1), _player_timing(p2)


def split_games(n_games: int, k: int):
    """n_games as k shares of whole colour-swapped pairs (an odd game goes to the first share)."""
    pairs = np.array_split(np.arange(n_games // 2), k)
    shares = [2 * len(p) for p in pairs]
    shares[0] += n_games % 2
    return shares


def _worker_main(wid: int, cfg: Config, device_name: str, tasks, results):
    from model import ChessNet, Evaluator, get_device
    from training.selfplay import play_games
    cfg.device.device = device_name   # never "auto": a worker must not try to open the TPU
    device = get_device(cfg.device, threads=cfg.parallel.worker_threads)
    net = ChessNet(cfg.model).to(device)
    while True:
        task = tasks.get()
        if task is None:
            return
        tid, kind, args = task
        try:
            if kind == "selfplay":
                weights, n_games, seed, threshold = args
                net.load_state_dict(torch.load(io.BytesIO(weights), map_location=device))
                ev = Evaluator(net, device, cfg.device.amp)
                samples, stats = play_games(ev, cfg, n_games, np.random.default_rng(seed), threshold)
                out = (samples, stats, ev.n_calls, ev.n_positions)
            elif kind == "match":
                spec1, spec2, n_games, seed = args
                out = local_match(cfg, spec1, spec2, n_games, seed, device)
            else:
                raise ValueError(kind)
            results.put((tid, wid, "ok", out))
        except Exception:
            results.put((tid, wid, "error", traceback.format_exc()))


class WorkerPool:
    def __init__(self, cfg: Config, n: int, device_name: str = "cpu"):
        ctx = mp.get_context("spawn")   # CUDA cannot be used in forked children
        self.n = n
        self.results = ctx.Queue()
        self.tasks = [ctx.Queue() for _ in range(n)]
        self.procs = [ctx.Process(target=_worker_main, args=(k, cfg, device_name, self.tasks[k], self.results), daemon=True)
                      for k in range(n)]
        for p in self.procs:
            p.start()
        self._tid = 0
        print(f"Started {n} worker processes on {device_name}")

    def _run(self, kind: str, per_worker_args: list):
        """Sends per_worker_args[k] (None = no task) to worker k; returns results in worker order."""
        self._tid += 1
        tid = self._tid
        sent = [k for k, a in enumerate(per_worker_args) if a is not None]
        for k in sent:
            self.tasks[k].put((tid, kind, per_worker_args[k]))
        out = {}
        while len(out) < len(sent):
            try:
                r_tid, wid, status, value = self.results.get(timeout=60)
            except queue.Empty:
                dead = [k for k in sent if not self.procs[k].is_alive()]
                if dead:
                    raise RuntimeError(f"worker(s) {dead} died")
                continue
            if r_tid != tid:
                continue
            if status == "error":
                raise RuntimeError(f"worker {wid} failed:\n{value}")
            out[wid] = value
        return [out[k] for k in sent]

    def selfplay(self, weights: bytes, n_games: int, seed: list, threshold: float):
        """n_games split over the workers; worker k uses np.random.default_rng(seed + [k])."""
        shares = [len(s) for s in np.array_split(np.arange(n_games), self.n)]
        return self._run("selfplay", [(weights, g, seed + [k], threshold) if g else None
                                      for k, g in enumerate(shares)])

    def match(self, spec1, spec2, n_games: int, seed: list):
        """Colour-paired games split over the workers; returns summed (w, d, l, timing1, timing2)."""
        shares = split_games(n_games, self.n)
        res = self._run("match", [(spec1, spec2, g, seed + [k]) if g else None for k, g in enumerate(shares)])
        w, d, l = (sum(r[i] for r in res) for i in range(3))
        t1, t2 = (tuple(map(sum, zip(*[r[i] for r in res]))) for i in (3, 4))
        return w, d, l, t1, t2

    def close(self):
        for q in self.tasks:
            q.put(None)
        deadline = time.time() + 10
        for p in self.procs:
            p.join(timeout=max(deadline - time.time(), 0.1))
            if p.is_alive():
                p.terminate()
