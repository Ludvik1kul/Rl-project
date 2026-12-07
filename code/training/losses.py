"""Loss functions and a single optimisation step shared by warm start and self-play training."""
import numpy as np
import torch
import torch.nn.functional as F

from model import autocast, sync


def dense_policy_target(pol_idx: np.ndarray, pol_p: np.ndarray, n_moves: int) -> torch.Tensor:
    target = torch.zeros(len(pol_idx), n_moves)
    idx = torch.from_numpy(pol_idx.astype(np.int64))
    p = torch.from_numpy(pol_p)
    valid = idx >= 0
    target.scatter_(1, idx.clamp(min=0), p * valid)
    return target


def one_hot_target(moves: np.ndarray, n_moves: int) -> torch.Tensor:
    target = torch.zeros(len(moves), n_moves)
    target[torch.arange(len(moves)), torch.from_numpy(moves.astype(np.int64))] = 1.0
    return target


def kl_divergence(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """Per-sample KL(p || q) from log-probabilities (B, n_moves)."""
    return (logp.exp() * (logp - logq)).sum(-1)


def train_step(net, optimizer, planes, policy_target, value_target, device, value_weight=1.0,
               policy_loss="ce", anchor_net=None, anchor_kl_weight=0.0, anchor_kl_direction="reverse",
               anchor_value_weight=0.0, groups=None, amp="off"):
    """policy_target: dense distribution (B, n_moves) or move indices (B,); value_target: (B,) in [-1, 1].

    Loss = policy loss + value_weight * mean squared value error (AlphaZero), where the policy loss is the
    cross-entropy ("ce") or KL(target || net) ("kl"; same gradient, the target entropy is subtracted).
    With an anchor_net (in eval mode, no gradient):
        + anchor_kl_weight * KL(net || anchor) ("reverse") or KL(anchor || net) ("forward")
        + anchor_value_weight * (v_net - v_anchor)^2
    groups: optional {name: bool mask (B,)}; per-group policy / value losses are reported as <loss>_<name>.
    """
    net.train()
    x = torch.as_tensor(planes, device=device)
    with autocast(x.device, amp):
        logits, value = net(x)
    logits, value = logits.float(), value.float()
    logp = F.log_softmax(logits, dim=-1)
    pt = torch.as_tensor(policy_target, device=device)
    if pt.dim() == 1:
        pt = F.one_hot(pt.long(), logits.shape[-1]).float()
    # per-sample policy loss; xlogy gives 0 * log 0 = 0 for the target entropy
    pol = -(pt * logp).sum(-1)
    if policy_loss == "kl":
        pol = pol + torch.special.xlogy(pt, pt).sum(-1)
    elif policy_loss != "ce":
        raise ValueError(f"unknown policy_loss {policy_loss!r}")
    vt = torch.as_tensor(value_target, device=device, dtype=torch.float32)
    val = (value - vt) ** 2
    policy_loss_v, value_loss_v = pol.mean(), val.mean()
    loss = policy_loss_v + value_weight * value_loss_v

    metrics = {}   # 0-dim tensors; copied to the host together at the end (one transfer, one XLA step)
    if anchor_net is not None:
        anchor_net.eval()
        with torch.no_grad(), autocast(x.device, amp):
            a_logits, a_value = anchor_net(x)
        a_logp = F.log_softmax(a_logits.float(), dim=-1)
        if anchor_kl_direction == "reverse":
            kl = kl_divergence(logp, a_logp).mean()
        elif anchor_kl_direction == "forward":
            kl = kl_divergence(a_logp, logp).mean()
        else:
            raise ValueError(f"unknown anchor_kl_direction {anchor_kl_direction!r}")
        anchor_value = F.mse_loss(value, a_value.float())
        loss = loss + anchor_kl_weight * kl + anchor_value_weight * anchor_value
        metrics |= {"anchor_kl": kl, "anchor_value_mse": anchor_value}

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"))  # measure only
    with torch.no_grad():
        policy_acc = (logits.argmax(-1) == pt.argmax(-1)).float()
        metrics |= {"loss": loss, "policy_loss": policy_loss_v, "value_loss": value_loss_v, "grad_norm": grad_norm,
                    "policy_acc": policy_acc.mean(), "value_mae": (value - vt).abs().mean()}
        # per-group means as masked sums: fixed shapes (boolean indexing would recompile on XLA every step)
        for name, mask in (groups or {}).items():
            mask = np.asarray(mask)
            if mask.any():
                w = torch.as_tensor(mask, dtype=torch.float32, device=device) / float(mask.sum())
                metrics |= {f"policy_loss_{name}": (pol * w).sum(), f"value_loss_{name}": (val * w).sum(),
                            f"policy_acc_{name}": (policy_acc * w).sum()}
    optimizer.step()
    sync(x.device)
    names = list(metrics)
    values = torch.stack([metrics[k].detach().float().reshape(()) for k in names]).cpu().tolist()
    return dict(zip(names, values))
