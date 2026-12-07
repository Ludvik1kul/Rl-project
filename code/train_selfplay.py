"""Main self-play training loop: generate games -> replay buffer -> train -> gate -> checkpoint -> evaluate.

Gating (GateConfig): every `gate.every` iterations the training net plays the best net so far, and replaces it
in runs/<run_name>/best.pt only if it scores at least `gate.accept_score`. Training always updates the
training net. Self-play uses the training net, or the best net with `gate.selfplay_best` (AlphaGo Zero).

Optional, see config.py:
    ParallelConfig       self-play and matches in worker processes (training/parallel.py)
    TrainConfig.policy_loss  "ce" or "kl" policy loss
    AnchorConfig         KL / value penalty towards the best net or the warm-start net
    SupervisedMixConfig  warm-start positions mixed into every batch (training/supervised.py)

Resumes automatically from runs/<run_name>/latest.pt and buffer.npz, which are always written together
(with RNG states and the resignation calibration), so a resumed run continues where it was saved.
If no checkpoint exists, starts from runs/<run_name>/warmstart.pt (if present).
Logs: see training/logger.py (steps.jsonl, log.jsonl, eval.jsonl, tensorboard/); reproducibility records:
see training/repro.py (config.json, run_info.jsonl).

Usage:
    python train_selfplay.py
"""
import os
import time
from collections import Counter

import chess
import numpy as np
import torch

from config import Config
from evaluate import AgentPlayer, elo_estimate, time_moves
from model import ChessNet, Evaluator, get_device, load_checkpoint, save_checkpoint
from training.logger import RunLogger
from training.losses import train_step
from training.parallel import WorkerPool, local_match, n_workers, resolve_worker_device, weights_bytes
from training.replay_buffer import ReplayBuffer
from training.repro import record_start
from training.resign import RESIGN_OFF, ResignCalibrator, trigger_level
from training.selfplay import play_games
from training.supervised import SupervisedData, mixed_batch


def _atomic_save(path, write):
    """write(file) to a temporary file, then rename, so a crash never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else float("nan")


def lr_at(tc, step: int) -> float:
    """Step-decay schedule: tc.lr times lr_gamma for every milestone already reached."""
    return tc.lr * tc.lr_gamma ** sum(step >= m for m in tc.lr_milestones)


class Matches:
    """Runs colour-paired matches in this process or on the worker pool. Players are specs
    (training/parallel.make_player): nets are sent to workers as serialized weights."""

    def __init__(self, cfg: Config, pool, device):
        self.cfg, self.pool, self.device = cfg, pool, device

    def net(self, net_or_path, sims):
        if self.pool is not None and isinstance(net_or_path, ChessNet):
            return ("net", weights_bytes(net_or_path), sims)
        return ("net", net_or_path, sims)

    @staticmethod
    def stockfish(elo, move_time):
        return ("stockfish", elo, move_time)

    def __call__(self, spec1, spec2, n_games, seed):
        """(w, d, l, (search sec, moves) of spec1, same of spec2) for spec1."""
        if self.pool is None:
            return local_match(self.cfg, spec1, spec2, n_games, seed, self.device)
        return self.pool.match(spec1, spec2, n_games, seed)


def play_iteration(evaluator, cfg: Config, rng, calibrator, pool=None, weights=None, iteration=0):
    """Plays batches of games until min_positions_per_iteration is reached (at least one batch).
    Returns (samples or None, stats, network calls, network positions)."""
    samples, stats, calls, positions = [], [], 0, 0
    batch = 0
    while True:
        if pool is None:
            c0, p0 = evaluator.n_calls, evaluator.n_positions
            s, st = play_games(evaluator, cfg, cfg.selfplay.games_per_iteration, rng, calibrator.threshold)
            parts = [(s, st, evaluator.n_calls - c0, evaluator.n_positions - p0)]
        else:
            parts = pool.selfplay(weights, cfg.selfplay.games_per_iteration, [cfg.train.seed, iteration, batch],
                                  calibrator.threshold)
        for s, st, c, p in parts:
            stats += st
            calls += c
            positions += p
            if s is not None:
                samples.append(s)
        batch += 1
        if sum(len(x[3]) for x in samples) >= cfg.train.min_positions_per_iteration:
            break
    if not samples:
        return None, stats, calls, positions
    return tuple(np.concatenate([x[i] for x in samples]) for i in range(4)), stats, calls, positions


def selfplay_metrics(stats, calibrator):
    """Iteration statistics from the finished games (keys with '/' become TensorBoard groups)."""
    results = Counter(s["result"] for s in stats)
    terms = Counter(s["termination"] for s in stats)
    search = [x for s in stats for x in s["search"]]
    fp, fp_n = calibrator.false_positive_rate(calibrator.threshold)
    m = {
        "games/n": len(stats), "games/mean_plies": _mean([s["plies"] for s in stats]),
        "games/white_wins": results["1-0"], "games/black_wins": results["0-1"], "games/draws": results["1/2-1/2"],
        "search/target_entropy": _mean([e for e, _, _ in search]),
        "search/kl_target_prior": _mean([kl for _, kl, _ in search]),
        "search/value_mse_vs_result": _mean([se for _, _, se in search]),
        "resign/enabled": int(calibrator.cfg.resign and calibrator.threshold > RESIGN_OFF),
        "resign/threshold": calibrator.threshold,
        "resign/false_positive_rate": fp, "resign/fp_samples": fp_n,
        "resign/fp_rate_at_min_threshold": calibrator.false_positive_rate(calibrator.cfg.resign_bounds[0])[0],
        "resign/no_resign_games": sum(not s["resign_allowed"] for s in stats),
    }
    for t in ("checkmate", "stalemate", "insufficient_material", "seventyfive_moves", "fivefold_repetition",
              "fifty_moves", "threefold_repetition", "max_plies", "resign"):
        m[f"termination/{t}"] = terms[t]
    return m


def evaluate_strength(cfg: Config, net, device, iteration, elo_state, run, matches: Matches, best_net=None):
    """Match vs Stockfish at the previous Elo estimate, match vs the previous snapshot, move timing.

    The Stockfish match rates `best_net` when given (gating on), otherwise the training net `net`.
    The snapshot match is always the training net against its own snapshot from `every` iterations earlier.
    Seeds: [train.seed, iteration, 0] Stockfish match, [.., 2] snapshot match, [.., 3] timing positions.
    """
    te, seed = cfg.train_eval, cfg.train.seed
    lo_b, hi_b = te.elo_bounds
    opp = int(np.clip(elo_state["next_opponent"], lo_b, hi_b))
    rated = net if best_net is None else best_net
    t0 = time.time()
    w, d, l, (a_sec, a_moves), (s_sec, s_moves) = matches(
        matches.net(rated, te.sims), matches.stockfish(opp, te.opponent_time), te.n_games, [seed, iteration, 0])
    diff, lo, hi = elo_estimate(w, d, l)
    entry = {
        "iteration": iteration, "rated_net": "training" if best_net is None else "best",
        "opponent_elo": opp, "wins": w, "draws": d, "losses": l,
        "score": (w + 0.5 * d) / (w + d + l), "elo": opp + diff, "elo_lo": opp + lo, "elo_hi": opp + hi,
        "timing/agent_sec_per_move_batched": a_sec / max(a_moves, 1),
        "timing/stockfish_sec_per_move": s_sec / max(s_moves, 1),
        "timing/sf_match_sec": time.time() - t0,
    }
    # The opponent follows the estimate, at most max_elo_step per evaluation.
    elo_state["estimate"] = opp + diff
    elo_state["next_opponent"] = int(np.clip(opp + diff, opp - te.max_elo_step, opp + te.max_elo_step))

    prev = run / "checkpoints" / f"iter_{iteration - te.every:05d}.pt"
    if te.match_games and prev.exists():
        t0 = time.time()
        mw, md, ml, *_ = matches(matches.net(net, te.sims), matches.net(prev, te.sims), te.match_games,
                                 [seed, iteration, 2])
        entry |= {"match/vs_iteration": iteration - te.every, "match/wins": mw, "match/draws": md,
                  "match/losses": ml, "match/elo_diff": elo_estimate(mw, md, ml)[0],
                  "timing/match_sec": time.time() - t0}

    agent = AgentPlayer(cfg, net, te.sims, device)
    boards = [b for _, b in zip(range(te.timing_positions), _timing_boards(np.random.default_rng([seed, iteration, 3])))]
    t_policy, t_search = time_moves(agent, boards, te.sims)
    entry |= {"timing/policy_sec_per_move": t_policy, "timing/search_sec_per_move": t_search}
    return entry


def gate_match(cfg: Config, net, best_net, iteration, gate_state, matches: Matches):
    """Training net vs best net. If the training net scores at least accept_score, its weights are copied
    into best_net and gate_state records the promotion. Returns the log entry. Seed [train.seed, iteration, 1]."""
    gc = cfg.gate
    t0 = time.time()
    w, d, l, *_ = matches(matches.net(net, gc.sims), matches.net(best_net, gc.sims), gc.n_games,
                          [cfg.train.seed, iteration, 1])
    score = (w + 0.5 * d) / (w + d + l)
    promoted = score >= gc.accept_score
    entry = {"iteration": iteration, "vs_best_iteration": gate_state["best_iteration"],
             "wins": w, "draws": d, "losses": l, "score": score, "elo_diff": elo_estimate(w, d, l)[0],
             "promoted": int(promoted)}
    if promoted:
        best_net.load_state_dict(net.state_dict())
        gate_state["best_iteration"] = iteration
        gate_state["promotions"] += 1
    gate_state["gates"] += 1
    return entry | {"best_iteration": gate_state["best_iteration"], "promotions": gate_state["promotions"],
                    "acceptance_rate": gate_state["promotions"] / gate_state["gates"],
                    "timing/gate_sec": time.time() - t0}


def _timing_boards(rng):
    """Positions for move timing: openings of 8-40 random plies (only the move count matters here)."""
    while True:
        b = chess.Board()
        for _ in range(int(rng.integers(8, 40))):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over():
            yield b


def _has_logs(run) -> bool:
    return any((run / f"{name}.jsonl").exists() and (run / f"{name}.jsonl").stat().st_size > 0
               for name in ("steps", "log", "eval", "gate"))


def make_anchor(cfg: Config, run, net, best_net, device):
    """The anchor net of AnchorConfig (frozen, eval mode), or None."""
    target = cfg.anchor.target
    if target == "none":
        return None
    if target == "best":
        if best_net is None:
            raise ValueError("anchor.target = 'best' needs gating on (gate.every > 0)")
        return best_net   # updated in place on promotion, so the anchor follows the best net
    if target == "warmstart":
        anchor = ChessNet(cfg.model).to(device)
        load_checkpoint(run / "warmstart.pt", anchor, map_location=device)
        anchor.requires_grad_(False)
        return anchor.eval()
    raise ValueError(f"unknown anchor.target {target!r}")


def main(cfg: Config):
    tc, te = cfg.train, cfg.train_eval
    run = cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)
    (run / "checkpoints").mkdir(exist_ok=True)
    rng = np.random.default_rng(tc.seed)
    torch.manual_seed(tc.seed)

    device = get_device(cfg.device)
    print(f"Training device: {device}")
    net = ChessNet(cfg.model).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    buffer = ReplayBuffer(tc.buffer_size)
    calibrator = ResignCalibrator(cfg.selfplay)
    elo_state = {"estimate": None, "next_opponent": te.initial_elo}
    # Gating: best_net holds the best weights so far; latest.pt stores them, best.pt is a copy for use.
    best_net = ChessNet(cfg.model).to(device) if cfg.gate.every else None
    gate_state = {"best_iteration": 0, "promotions": 0, "gates": 0}
    iteration = global_step = 0
    elapsed = 0.0   # training-loop seconds over all restarts, for time_limit_hours

    if (run / "latest.pt").exists():
        # Loaded to CPU: load_state_dict copies weights and optimizer state onto the device, while the
        # torch RNG state must stay a CPU ByteTensor (map_location=<gpu> would move it and break resuming).
        state = load_checkpoint(run / "latest.pt", net, opt, map_location="cpu")
        iteration = state["iteration"]
        global_step = state.get("global_step", 0)
        elapsed = state.get("elapsed_sec", 0.0)
        if "rng" in state:
            rng.bit_generator.state = state["rng"]
            torch.set_rng_state(torch.as_tensor(state["torch_rng"]).detach().to("cpu", torch.uint8))
        if "resign" in state:
            calibrator.load_state_dict(state["resign"])
        elo_state = state.get("elo", elo_state)
        if best_net is not None:
            if "best" in state:
                best_net.load_state_dict(state["best"])
                gate_state = state["gate"]
            else:   # run started without gating: the current weights are the first best
                best_net.load_state_dict(net.state_dict())
                gate_state["best_iteration"] = iteration
        if (run / "buffer.npz").exists():
            buffer.load(run / "buffer.npz")
        print(f"Resumed at iteration {iteration}, buffer {buffer.size}"
              + (f", best net from iteration {gate_state['best_iteration']}" if best_net is not None else ""))
    elif _has_logs(run):
        raise RuntimeError(
            f"{run} has logs from an earlier run but no latest.pt. Restore latest.pt to resume it, or use a new "
            "run name / runs directory to start over (a fresh start here would mix two runs in one set of logs).")
    elif (run / "warmstart.pt").exists():
        load_checkpoint(run / "warmstart.pt", net, map_location=device)
        print("Starting from warm-start weights")
    else:
        print("Starting from random weights")

    sc = cfg.supervised
    sup = SupervisedData(cfg) if max(sc.fraction, sc.final_fraction) > 0 else None
    inputs = {"warmstart": run / "warmstart.pt"}
    if sup is not None:
        inputs["supervised_dataset"] = cfg.paths.warmstart_dataset
    record_start(cfg, run, iteration, inputs)

    def save_best():
        # Rewritten on resume too, so best.pt always matches the state the run continues from.
        _atomic_save(run / "best.pt", lambda f: save_checkpoint(
            f, best_net, iteration=gate_state["best_iteration"]))

    if best_net is not None:
        if iteration == 0:
            best_net.load_state_dict(net.state_dict())
        save_best()
    anchor_net = make_anchor(cfg, run, net, best_net, device)

    def checkpoint():
        extra = {"best": best_net.state_dict(), "gate": gate_state} if best_net is not None else {}
        _atomic_save(run / "latest.pt", lambda f: save_checkpoint(
            f, net, opt, iteration=iteration, global_step=global_step, elapsed_sec=time.time() - t_start,
            rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), resign=calibrator.state_dict(),
            elo=elo_state, config=cfg.to_dict(), **extra))
        _atomic_save(run / "buffer.npz", buffer.save)

    def gate():
        entry = gate_match(cfg, net, best_net, iteration, gate_state, matches)
        logger.write("gate", iteration, entry)
        if entry["promoted"]:
            save_best()
        print(f"[gate {iteration}] vs best (iter {entry['vs_best_iteration']}) W/D/L "
              f"{entry['wins']}/{entry['draws']}/{entry['losses']} score {entry['score']:.3f} -> "
              + ("promoted" if entry["promoted"] else f"rejected (needs {cfg.gate.accept_score:.2f})"))

    def evaluate():
        entry = evaluate_strength(cfg, net, device, iteration, elo_state, run, matches, best_net)
        if best_net is not None:
            entry["best_iteration"] = gate_state["best_iteration"]
        if sup is not None:
            entry |= sup.evaluate(net, device)   # training net vs held-out warm-start positions (drift)
        logger.write("eval", iteration, entry)
        print(f"[eval {iteration}] {entry['rated_net']} net elo {entry['elo']:.0f} [{entry['elo_lo']:.0f}, {entry['elo_hi']:.0f}] "
              f"vs SF {entry['opponent_elo']} W/D/L {entry['wins']}/{entry['draws']}/{entry['losses']}")

    # On resume, log lines written after the checkpoint (by the crashed process) are dropped, since those
    # iterations are played again.
    logger = RunLogger(run, keep_until={"steps": global_step, "log": iteration, "eval": iteration, "gate": iteration})
    if cfg.gate.selfplay_best and best_net is None:
        raise ValueError("gate.selfplay_best needs gating on (gate.every > 0)")
    # best_net is updated in place on promotion, so this evaluator always plays the current best weights.
    selfplay_net = best_net if cfg.gate.selfplay_best else net
    evaluator = Evaluator(selfplay_net, device, cfg.device.amp)
    nw = n_workers(cfg)
    pool = WorkerPool(cfg, nw, resolve_worker_device(cfg, device)) if nw > 0 else None
    matches = Matches(cfg, pool, device)
    try:
        if iteration == 0:
            save_checkpoint(run / "checkpoints" / "iter_00000.pt", net, iteration=0)
            if te.every and te.at_start:
                evaluate()
        t_start = time.time() - elapsed
        while iteration < tc.n_iterations:
            t0 = time.time()
            samples, stats, nn_calls, nn_positions = play_iteration(
                evaluator, cfg, rng, calibrator, pool, weights_bytes(selfplay_net) if pool else None, iteration)
            new_positions = 0 if samples is None else len(samples[3])
            if samples is not None:
                buffer.add(*samples)
            t_play = time.time() - t0
            k = cfg.selfplay.resign_consecutive
            for s in stats:
                if not s["resign_allowed"]:
                    for side, values in s["values"].items():
                        calibrator.add(trigger_level(values, k), s["lost"][side])
            calibrator.update()

            losses = []
            if buffer.size >= tc.min_buffer_size:
                # Each self-play position is sampled about target_reuse times; supervised positions are extra.
                sp_share = 1.0 if sup is None else max(1.0 - sup.fraction(global_step), 0.05)
                n_steps = tc.train_steps_per_iteration if tc.target_reuse <= 0 else int(np.clip(
                    round(tc.target_reuse * new_positions / (tc.batch_size * sp_share)), 1,
                    tc.max_train_steps_per_iteration))
                for _ in range(n_steps):
                    for group in opt.param_groups:
                        group["lr"] = lr_at(tc, global_step)
                    planes, target, value, groups = mixed_batch(buffer, sup, tc.batch_size, global_step, rng,
                                                                cfg.model.n_moves)
                    m = train_step(net, opt, planes, target, value, device, tc.value_loss_weight,
                                   policy_loss=tc.policy_loss, anchor_net=anchor_net,
                                   anchor_kl_weight=cfg.anchor.kl_weight,
                                   anchor_kl_direction=cfg.anchor.kl_direction,
                                   anchor_value_weight=cfg.anchor.value_weight, groups=groups, amp=cfg.device.amp)
                    if sup is not None:
                        m["supervised_fraction"] = float(groups["supervised"].mean())
                    global_step += 1
                    losses.append(m)
                    logger.write("steps", global_step, m | {"lr": opt.param_groups[0]["lr"], "iteration": iteration + 1},
                                 tb_prefix="train")
            iteration += 1
            t_train = time.time() - t0 - t_play

            plies = sum(s["plies"] for s in stats)
            entry = {
                "iteration": iteration, "global_step": global_step,
                "timing/play_sec": t_play, "timing/train_sec": t_train,
                "timing/elapsed_hours": (time.time() - t_start) / 3600, "train_mean/lr": lr_at(tc, global_step),
                "timing/selfplay_sec_per_move": t_play / max(plies, 1),
                "timing/selfplay_moves_per_sec": plies / max(t_play, 1e-9),
                "timing/nn_positions_per_sec": nn_positions / max(t_play, 1e-9),
                "timing/mean_nn_batch": nn_positions / max(nn_calls, 1),
                "buffer/new_positions": new_positions, "buffer/size": buffer.size,
                "buffer/total_positions": buffer.total_added, "buffer/train_steps": len(losses),
                "buffer/reuse": len(losses) * tc.batch_size / max(new_positions, 1),
            } | selfplay_metrics(stats, calibrator)
            if losses:
                keys = sorted({k for l in losses for k in l})
                entry |= {f"train_mean/{k}": _mean([l[k] for l in losses if k in l]) for k in keys}
            logger.write("log", iteration, entry)
            print(f"iter {iteration}: {len(stats)} games, {new_positions} positions, {len(losses)} steps, "
                  f"loss {entry.get('train_mean/loss', float('nan')):.3f}, play {t_play:.0f}s, train {t_train:.0f}s")

            out_of_time = tc.time_limit_hours and time.time() - t_start > tc.time_limit_hours * 3600
            if iteration % tc.snapshot_every == 0:
                save_checkpoint(run / "checkpoints" / f"iter_{iteration:05d}.pt", net, iteration=iteration)
            if best_net is not None and iteration % cfg.gate.every == 0:
                gate()   # before the evaluation, so it rates the best net including this promotion
            if te.every and iteration % te.every == 0:
                evaluate()
            if iteration % tc.checkpoint_every == 0 or out_of_time:
                checkpoint()
            if out_of_time:
                print(f"Time limit reached after iteration {iteration}")
                break
    finally:
        if pool is not None:
            pool.close()
        logger.close()


if __name__ == "__main__":
    main(Config())
