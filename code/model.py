"""Residual policy / value network and device helpers."""
import contextlib
import importlib.util

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig, DeviceConfig


def tpu_device():
    """The TPU as a PyTorch/XLA device ("xla:0"), or None if torch_xla is not installed or finds no TPU."""
    if importlib.util.find_spec("torch_xla") is None:
        return None
    try:
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr
        if xr.device_type() != "TPU":
            return None
        return xm.xla_device()
    except Exception as e:   # broken install or TPU busy (held by another process): fall back
        print(f"torch_xla found but no usable TPU ({e})")
        return None


def is_xla(device: torch.device) -> bool:
    return device.type == "xla"


def sync(device: torch.device):
    """On XLA (TPU): cut and run the lazily traced graph (one compiled step); no-op elsewhere."""
    if is_xla(device):
        import torch_xla
        if hasattr(torch_xla, "sync"):
            torch_xla.sync()
        else:
            import torch_xla.core.xla_model as xm
            xm.mark_step()


def _smoke_test(dev: torch.device):
    conv = nn.Conv2d(2, 2, 3, padding=1).to(dev)
    conv(torch.ones(1, 2, 8, 8, device=dev)).sum().backward()
    sync(dev)
    conv.weight.grad.cpu()


def get_device(cfg: DeviceConfig, threads: int = None) -> torch.device:
    """cfg.device: "auto" (tpu -> xpu -> cuda -> mps -> cpu, each smoke-tested), or one of them explicitly."""
    torch.set_num_threads(threads or cfg.torch_threads)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg.tf32
        torch.backends.cudnn.deterministic = cfg.deterministic
        torch.backends.cudnn.benchmark = not cfg.deterministic
    if cfg.device == "tpu":
        dev = tpu_device()
        if dev is None:
            raise RuntimeError("device 'tpu' requested, but torch_xla finds no TPU")
        return dev
    if cfg.device != "auto":
        return torch.device(cfg.device)
    candidates = []
    tpu = tpu_device()
    if tpu is not None:
        candidates.append(tpu)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        candidates.append(torch.device("xpu"))
    if torch.cuda.is_available():
        candidates.append(torch.device("cuda"))
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        candidates.append(torch.device("mps"))
    for dev in candidates:
        try:  # smoke test: a driver problem should fall back, not crash a multi-day run
            _smoke_test(dev)
            return dev
        except Exception as e:
            print(f"Device {dev} failed smoke test ({e}); trying next")
    return torch.device("cpu")


def autocast(device: torch.device, amp: str = "off"):
    """bf16 autocast for forward passes when amp == "bf16" on a GPU (outputs are cast back to float by the
    callers). Ignored on CPU, where bf16 is slower and its backward pass is unsupported on some CPUs, and on
    TPU, whose matrix units already multiply in bf16 by default."""
    if amp not in ("off", "bf16"):
        raise ValueError(f"unknown amp mode {amp!r}")
    if amp == "off" or device.type in ("cpu", "xla"):
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def padded_size(n: int, minimum: int = 8) -> int:
    """Next power of two >= n (at least `minimum`). XLA compiles one graph per input shape; padding batch
    sizes to powers of two bounds the number of compilations to a handful."""
    return max(minimum, 1 << (n - 1).bit_length())


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class ChessNet(nn.Module):
    """
    Outputs policy logits (n_moves) and a value in [-1, 1] (tanh) for the side to move.

    Based on Alphazero architecture (Silver et al. 2018), scaled down.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        c = cfg.channels
        self.stem = nn.Sequential(
            nn.Conv2d(cfg.in_planes, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.tower = nn.Sequential(*[ResBlock(c) for _ in range(cfg.n_blocks)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(c, cfg.policy_channels, 1, bias=False), nn.BatchNorm2d(cfg.policy_channels),
            nn.ReLU(), nn.Flatten(), nn.Linear(cfg.policy_channels * 64, cfg.n_moves))
        self.value_head = nn.Sequential(
            nn.Conv2d(c, cfg.value_channels, 1, bias=False), nn.BatchNorm2d(cfg.value_channels), nn.ReLU(),
            nn.Flatten(), nn.Linear(cfg.value_channels * 64, cfg.value_hidden), nn.ReLU(), nn.Linear(cfg.value_hidden, 1), nn.Tanh())

    def forward(self, x):
        h = self.tower(self.stem(x))
        return self.policy_head(h), self.value_head(h).squeeze(-1)


class Evaluator:
    """Batched inference wrapper: planes -> (policy logits, values) as numpy."""

    def __init__(self, net: ChessNet, device: torch.device, amp: str = "off"):
        self.net = net.to(device).eval()
        self.device = device
        self.amp = amp
        self.n_calls = self.n_positions = 0   # throughput counters

    @torch.no_grad()   # (inference_mode is not supported by PyTorch/XLA)
    def __call__(self, planes: np.ndarray):
        # The same net is trained between self-play rounds (train_step sets train mode);
        # BatchNorm must use running stats here, not per-batch stats.
        self.net.eval()
        self.n_calls += 1
        n = len(planes)
        self.n_positions += n
        if is_xla(self.device) and padded_size(n) != n:   # fixed shapes on TPU (eval mode: rows independent)
            planes = np.concatenate([planes, np.zeros((padded_size(n) - n, *planes.shape[1:]), planes.dtype)])
        x = torch.from_numpy(planes).to(self.device)
        with autocast(self.device, self.amp):
            logits, value = self.net(x)
        sync(self.device)
        return logits[:n].float().cpu().numpy(), value[:n].float().cpu().numpy()


def to_cpu(obj):
    """Copy of a (nested) state dict with every tensor on the CPU, so checkpoints load on any device
    (XLA tensors cannot be pickled as they are)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def save_checkpoint(path, net, optimizer=None, **extra):
    state = {"model": net.state_dict(), **extra}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    torch.save(to_cpu(state), path)


def load_checkpoint(path, net, optimizer=None, map_location="cpu"):
    """Loads into net (and optimizer); load_state_dict copies the tensors onto their device. XLA targets are
    loaded via the CPU (torch.load cannot map storages to XLA)."""
    if isinstance(map_location, torch.device) and is_xla(map_location):
        map_location = "cpu"
    state = torch.load(path, map_location=map_location, weights_only=False)
    net.load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    return state
