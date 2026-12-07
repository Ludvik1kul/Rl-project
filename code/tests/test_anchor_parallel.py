"""Tests for KL loss, anchoring, supervised mixing, worker processes and reproducibility records.
Run with: python -m pytest tests (from the code/ folder)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import numpy as np
import pytest
import torch

from chess_env.encoding import encode_board, encode_move
from config import Config, apply_overrides
from model import ChessNet
from training.losses import train_step
from training.parallel import split_games
from training.replay_buffer import compress_planes


def _tiny_cfg():
    cfg = Config()
    cfg.model.n_blocks, cfg.model.channels = 1, 16
    cfg.device.device = "cpu"
    cfg.mcts.n_simulations = 8
    cfg.selfplay.n_parallel_games = 4
    cfg.selfplay.max_plies = 20
    return cfg


def _batch(cfg, n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 20, 8, 8, generator=g).numpy()
    target = torch.softmax(torch.randn(n, cfg.model.n_moves, generator=g), -1)
    return x, target, np.zeros(n, dtype=np.float32)


def _grads(cfg, policy_loss, **kw):
    torch.manual_seed(0)
    net = ChessNet(cfg.model)
    opt = torch.optim.SGD(net.parameters(), lr=0.0)   # lr 0: the step leaves the weights unchanged
    x, t, v = _batch(cfg)
    m = train_step(net, opt, x, t, v, torch.device("cpu"), policy_loss=policy_loss, **kw)
    return m, [p.grad.clone() for p in net.parameters()]


def test_kl_policy_loss_same_gradient_lower_value():
    cfg = _tiny_cfg()
    m_ce, g_ce = _grads(cfg, "ce")
    m_kl, g_kl = _grads(cfg, "kl")
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g_ce, g_kl))
    _, t, _ = _batch(cfg)
    entropy = float(-(t * t.log()).sum(-1).mean())
    assert m_kl["policy_loss"] == pytest.approx(m_ce["policy_loss"] - entropy, rel=1e-4)
    assert m_kl["policy_loss"] >= 0


@pytest.mark.parametrize("direction", ["reverse", "forward"])
def test_anchor_limits_drift(direction):
    """Training towards random targets moves the net away from its starting copy; a large anchor weight
    keeps it much closer (measured by the anchor KL itself)."""
    cfg = _tiny_cfg()
    x, t, v = _batch(cfg)

    def drift(weight):
        torch.manual_seed(1)
        n = ChessNet(cfg.model)
        a = ChessNet(cfg.model)
        a.load_state_dict(n.state_dict())
        o = torch.optim.SGD(n.parameters(), lr=0.05)
        for _ in range(20):
            out = train_step(n, o, x, t, v, torch.device("cpu"), anchor_net=a, anchor_kl_weight=weight,
                             anchor_kl_direction=direction)
        return out["anchor_kl"]
    assert drift(50.0) < drift(0.0)


def test_config_roundtrip_and_overrides(tmp_path):
    cfg = Config()
    apply_overrides(cfg, ["train.lr=3e-4", "train.lr_milestones=(100,200)", "gate.selfplay_best=True",
                          "anchor.target=best", "paths.runs_dir=" + str(tmp_path), "supervised.fraction=0.25"])
    assert cfg.train.lr == 3e-4 and cfg.train.lr_milestones == (100, 200) and cfg.gate.selfplay_best is True
    assert cfg.paths.runs_dir == tmp_path and cfg.anchor.target == "best"
    cfg.save(tmp_path / "c.json")
    back = Config.load(tmp_path / "c.json")
    assert back.to_dict() == cfg.to_dict() and back.train.lr_milestones == (100, 200)
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["train.no_such_field=1"])


def test_split_games_keeps_pairs():
    assert split_games(40, 3) == [14, 14, 12]
    assert split_games(5, 2) == [3, 2]
    assert sum(split_games(2, 4)) == 2 and split_games(2, 4)[0] == 2


def _fake_dataset(path: Path, n_games=30, per_game=4, seed=0):
    """A tiny warm-start dataset in the format of warmstart.build_dataset."""
    rng = np.random.default_rng(seed)
    planes, moves, sf_move, sf_value, result, game = [], [], [], [], [], []
    for g in range(n_games):
        b = chess.Board()
        for _ in range(per_game):
            m = rng.choice(list(b.legal_moves))
            planes.append(compress_planes(encode_board(b)))
            moves.append(encode_move(m, b.turn))
            sf_move.append(encode_move(rng.choice(list(b.legal_moves)), b.turn))
            sf_value.append(rng.uniform(-1, 1)); result.append(0.0); game.append(g)
            b.push(m)
    np.savez(path, planes=np.stack(planes), moves=np.array(moves, np.int16), sf_move=np.array(sf_move, np.int16),
             sf_value=np.array(sf_value, np.float32), result=np.array(result, np.float32),
             game=np.array(game, np.int32), sf_nodes=1)


def test_supervised_mix_fraction_and_split(tmp_path):
    from training.replay_buffer import ReplayBuffer
    from training.supervised import SupervisedData, mixed_batch
    cfg = _tiny_cfg()
    cfg.paths.warmstart_dataset = tmp_path / "ws.npz"
    _fake_dataset(cfg.paths.warmstart_dataset)
    cfg.warmstart.val_fraction = 0.2
    cfg.supervised.fraction, cfg.supervised.final_fraction, cfg.supervised.decay_steps = 0.5, 0.1, 100
    sup = SupervisedData(cfg)
    d = np.load(cfg.paths.warmstart_dataset)
    assert not set(d["game"][sup.val]) & set(d["game"][sup.train])   # no game in both splits
    assert sup.fraction(0) == 0.5 and sup.fraction(50) == pytest.approx(0.3) and sup.fraction(1000) == pytest.approx(0.1)
    buf = ReplayBuffer(100)
    buf.add(d["planes"][:20], np.full((20, 128), -1, np.int16), np.zeros((20, 128), np.float16), np.zeros(20))
    buf.pol_idx[:20, 0], buf.pol_p[:20, 0] = 5, 1.0
    planes, target, value, groups = mixed_batch(buf, sup, 16, 0, np.random.default_rng(0), cfg.model.n_moves)
    assert groups["supervised"].sum() == 8 and planes.shape == (16, 20, 8, 8)
    assert torch.allclose(target.sum(-1), torch.ones(16))
    cfg.supervised.policy_target = "stockfish"
    assert (SupervisedData(cfg).moves == d["sf_move"]).all()


def test_parallel_anchored_supervised_run_resumes(tmp_path):
    """Worker processes + gating + anchor to best + supervised mix + KL loss; config.json / run_info written."""
    import train_selfplay
    cfg = _tiny_cfg()
    cfg.paths.runs_dir = tmp_path
    cfg.paths.warmstart_dataset = tmp_path / "ws.npz"
    _fake_dataset(cfg.paths.warmstart_dataset)
    cfg.selfplay.games_per_iteration = 4
    cfg.train.min_buffer_size, cfg.train.batch_size = 1, 16
    cfg.train.buffer_size, cfg.train.checkpoint_every, cfg.train.n_iterations = 500, 1, 2
    cfg.train.policy_loss = "kl"
    cfg.train_eval.every = 0
    cfg.eval.max_plies = 12
    cfg.gate.every, cfg.gate.n_games, cfg.gate.sims = 1, 4, 4
    cfg.anchor.target, cfg.anchor.kl_weight = "best", 0.5
    cfg.supervised.fraction, cfg.supervised.val_positions = 0.25, 10
    cfg.parallel.n_workers = 2
    train_selfplay.main(cfg)
    run = cfg.run_dir
    steps = [json.loads(x) for x in (run / "steps.jsonl").read_text().splitlines()]
    assert steps and all("anchor_kl" in s and s["supervised_fraction"] == 0.25 for s in steps)
    gates = [json.loads(x) for x in (run / "gate.jsonl").read_text().splitlines()]
    assert len(gates) == 2 and all(g["wins"] + g["draws"] + g["losses"] == 4 for g in gates)
    assert Config.load(run / "config.json").to_dict() == cfg.to_dict()
    info = [json.loads(x) for x in (run / "run_info.jsonl").read_text().splitlines()]
    assert info[0]["seed"] == 0 and info[0]["inputs"]["supervised_dataset"]["sha256"]
    cfg.train.n_iterations = 3
    train_selfplay.main(cfg)   # resumes
    assert len((run / "log.jsonl").read_text().splitlines()) == 3
    assert len((run / "run_info.jsonl").read_text().splitlines()) == 2


def test_resume_robust_rng_truncates_logs_and_guards_fresh_start(tmp_path):
    """Regression (Colab, Dec 2026): resuming on a GPU failed in torch.set_rng_state because the checkpoint was
    loaded with map_location=<gpu>. Also: lines logged after the checkpoint are dropped on resume, and a run
    directory with logs but no latest.pt refuses a fresh start."""
    import train_selfplay
    cfg = _tiny_cfg()
    cfg.paths.runs_dir = tmp_path
    cfg.selfplay.games_per_iteration = 4
    cfg.train.min_buffer_size, cfg.train.batch_size = 1, 16
    cfg.train.buffer_size, cfg.train.checkpoint_every, cfg.train.n_iterations = 500, 2, 3
    cfg.train_eval.every = 0
    train_selfplay.main(cfg)               # checkpoint at iteration 2; iteration 3 is logged but not saved
    run = cfg.run_dir
    assert len((run / "log.jsonl").read_text().splitlines()) == 3
    state = torch.load(run / "latest.pt", weights_only=False)
    assert state["iteration"] == 2
    state["torch_rng"] = state["torch_rng"].to(torch.int64)   # not a ByteTensor: must still resume
    torch.save(state, run / "latest.pt")
    cfg.train.n_iterations = 4
    train_selfplay.main(cfg)               # resumes at 2, replays 3, plays 4
    its = [json.loads(x)["iteration"] for x in (run / "log.jsonl").read_text().splitlines()]
    assert its == [1, 2, 3, 4]
    steps = [json.loads(x)["step"] for x in (run / "steps.jsonl").read_text().splitlines()]
    assert steps == sorted(steps) and len(steps) == len(set(steps))
    (run / "latest.pt").rename(run / "latest.pt.bak")
    with pytest.raises(RuntimeError, match="no latest.pt"):
        train_selfplay.main(cfg)


def test_repair_run_undoes_accidental_fresh_start(tmp_path):
    """The Colab situation of Dec 2026: old run (iterations 1-3), latest.pt renamed, fresh start appended."""
    import repair_run
    run = tmp_path / "r"
    (run / "tensorboard").mkdir(parents=True)
    lines = lambda pairs: "".join(json.dumps({"step": s, "time": t}) + "\n" for s, t in pairs)
    (run / "log.jsonl").write_text(lines([(1, 100), (2, 200), (3, 300), (1, 1000), (2, 1100)]))
    (run / "steps.jsonl").write_text(lines([(5, 100), (10, 300), (3, 1000)]))
    (run / "gate.jsonl").write_text(lines([(2, 200)]))
    for t in (50, 950):   # old run's and fresh start's event files
        (run / "tensorboard" / f"events.out.tfevents.{t}.host.1.0").write_text("x")
    (run / "latest.pt.bak").write_text("ckpt")
    p = repair_run.plan(run)
    assert p["cuts"] == {"steps": (2, 3), "log": (3, 5), "gate": (1, 1)} and p["restore"]
    assert [f.name.split(".")[3] for f in p["tb_remove"]] == ["950"]
    repair_run.apply(run, p)
    assert [json.loads(l)["step"] for l in (run / "log.jsonl").read_text().splitlines()] == [1, 2, 3]
    assert (run / "latest.pt").exists() and not (run / "latest.pt.bak").exists()
    assert [f.name for f in (run / "tensorboard").iterdir()] == ["events.out.tfevents.50.host.1.0"]
    assert not any(c < n for c, n in repair_run.plan(run)["cuts"].values())   # idempotent
