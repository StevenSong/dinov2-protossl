# CPU tests of the log-space (and per-group) Sinkhorn-Knopp teacher targets, dinov2/loss/sinkhorn_knopp.py
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dinov2.loss import DINOLoss, iBOTPatchLoss
from dinov2.loss.sinkhorn_knopp import sinkhorn_knopp

TEMP = 0.04


def upstream_sinkhorn_knopp(teacher_output, teacher_temp, n_iterations=3):
    # DINOv2's DINOLoss.sinkhorn_knopp_teacher before the change, single process
    Q = torch.exp(teacher_output.float() / teacher_temp).t()
    B, K = Q.shape[1], Q.shape[0]
    Q /= torch.sum(Q)
    for _ in range(n_iterations):
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= K
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= B
    Q *= B
    return Q.t()


def logits(b=40, k=16, seed=0, scale=0.1):
    torch.manual_seed(seed)
    return scale * torch.randn(b, k)


def test_matches_upstream():
    x = logits()
    torch.testing.assert_close(sinkhorn_knopp(x, TEMP), upstream_sinkhorn_knopp(x, TEMP))
    torch.testing.assert_close(sinkhorn_knopp(x, TEMP, n_iterations=10), upstream_sinkhorn_knopp(x, TEMP, 10))
    # the loss modules go through it, and the iBOT one doesn't depend on the masked patch count
    torch.testing.assert_close(DINOLoss(16).sinkhorn_knopp_teacher(x, TEMP), upstream_sinkhorn_knopp(x, TEMP))
    ibot = iBOTPatchLoss(16).sinkhorn_knopp_teacher(x, TEMP, n_masked_patches_tensor=torch.tensor([40]))
    torch.testing.assert_close(ibot, upstream_sinkhorn_knopp(x, TEMP))


def test_rows_are_assignments_and_prototypes_balanced():
    q = sinkhorn_knopp(logits(), TEMP, n_iterations=50)
    torch.testing.assert_close(q.sum(1), torch.ones(40))
    torch.testing.assert_close(q.sum(0), torch.full((16,), 40 / 16), rtol=1e-3, atol=1e-3)


def test_no_overflow_at_large_logits():
    # bank activations x logit_scale 3.7 near the top of [-3.7, 3.7] at the DINOv2 warmup teacher temperature
    x = 3.7 * torch.rand(2000, 64).mul(0.3).add(0.65)
    assert not torch.isfinite(upstream_sinkhorn_knopp(x, TEMP)).all()
    q = sinkhorn_knopp(x, TEMP)
    assert torch.isfinite(q).all()
    torch.testing.assert_close(q.sum(1), torch.ones(2000))
    # the same targets as upstream on the logits shifted into range (SK ignores a constant shift)
    torch.testing.assert_close(q, upstream_sinkhorn_knopp(x - 3.0, TEMP))
    # upstream also underflows: a logit spread of ~118 nats (3.7 x cosine spread 1.3 / 0.04) leaves a prototype 0
    # everywhere after dividing by the total, and its row normalization 0 / 0
    x = logits(b=10)
    x[:, 0] -= 3.5
    x[:, 1] += 1.0
    assert not torch.isfinite(upstream_sinkhorn_knopp(x, TEMP)).all()
    assert torch.isfinite(sinkhorn_knopp(x, TEMP)).all()


def test_groups_are_balanced_separately():
    x = logits(b=30)
    groups = torch.tensor([0, 2, 2, 1, 0] * 6)
    q = sinkhorn_knopp(x, TEMP, groups=groups)
    for g in range(3):
        torch.testing.assert_close(q[groups == g], upstream_sinkhorn_knopp(x[groups == g], TEMP))
    # a group id with no samples is skipped
    q = sinkhorn_knopp(x, TEMP, groups=torch.where(groups == 1, 3, groups))
    torch.testing.assert_close(q[groups == 1], upstream_sinkhorn_knopp(x[groups == 1], TEMP))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world_size, port, x, groups, splits, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        lo, hi = splits[rank], splits[rank + 1]
        out[lo:hi] = sinkhorn_knopp(x[lo:hi], TEMP, groups=groups[lo:hi])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("grouped", [False, True])
def test_distributed_matches_single_process(grouped):
    # 2 ranks with uneven shares; with groups, rank 1 has no sample of group 2 and rank 0 none of group 1
    x = logits(b=24, scale=1.0)
    groups = torch.tensor([0, 2] * 5 + [0, 1] * 7) if grouped else torch.zeros(24, dtype=torch.long)
    splits = [0, 10, 24]
    out = torch.zeros(24, 16).share_memory_()
    mp.spawn(_worker, args=(2, _free_port(), x, groups, splits, out), nprocs=2, join=True)
    torch.testing.assert_close(out, sinkhorn_knopp(x, TEMP, groups=groups))
