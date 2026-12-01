# ProtoSSL: Sinkhorn-Knopp teacher targets in log space, optionally balanced within groups of samples (e.g. source
# datasets)

import math

import torch
import torch.distributed as dist


def _all_reduce(x: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(x, op=op)
    return x


def _logsumexp_over_samples(log_q: torch.Tensor) -> torch.Tensor:
    # (B, K) -> (K,), over the samples of every rank. -inf when no rank has a sample
    local_max = log_q.max(dim=0).values if log_q.shape[0] else log_q.new_full(log_q.shape[1:], -math.inf)
    m = _all_reduce(local_max, op=dist.ReduceOp.MAX)
    shift = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    return _all_reduce((log_q - shift).exp().sum(dim=0)).log() + shift


@torch.no_grad()
def sinkhorn_knopp(
    teacher_output: torch.Tensor,
    teacher_temp: float,
    *,  # enforce kwargs
    groups: torch.Tensor | None = None,
    n_iterations: int = 3,
) -> torch.Tensor:
    """
    teacher_output (B, K) logits of this rank's samples -> (B, K) targets, each row summing to 1, as DINOv2's
    sinkhorn_knopp_teacher but in log space: it exponentiates logit / teacher_temp, which overflows float32 when
    that passes ~88 (e.g. 3.7 x cosine 0.9 / 0.04 = 83 is already close once summed over thousands of samples).
    without a global max it gives the same targets as DINOv2's up to rounding.

    groups (B,) integer group of each sample (every rank's ids must index the same groups): the prototypes are
    balanced within each group separately, i.e. Sinkhorn-Knopp is run on each group's samples on their own
    """
    log_q = teacher_output.float() / teacher_temp
    n_prototypes = log_q.shape[1]
    if groups is None:
        groups = torch.zeros(log_q.shape[0], dtype=torch.long, device=log_q.device)
    # same number of groups on every rank, so every rank does the same collectives
    local_max = groups.max().reshape(1) if groups.numel() else groups.new_zeros(1)
    n_groups = int(_all_reduce(local_max, op=dist.ReduceOp.MAX)) + 1
    counts = _all_reduce(torch.bincount(groups, minlength=n_groups).to(log_q.dtype))
    out = torch.zeros_like(log_q)
    for g in range(n_groups):
        if counts[g] == 0:  # the same on every rank
            continue
        member = groups == g
        q = log_q[member]
        for _ in range(n_iterations):
            # each prototype gets total weight 1 / K, then each sample 1 / B
            q = q - _logsumexp_over_samples(q) - math.log(n_prototypes)
            q = q - q.logsumexp(dim=1, keepdim=True)  # - log B, cancelled by the final * B
        out[member] = q.exp()
    return out
