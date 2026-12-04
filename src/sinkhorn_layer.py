# -*- coding: utf-8 -*-
"""
Differentiable Optimal-Transport assignment layer.

Replaces the hard Hungarian solver with Sinkhorn iterations, so the
group-level assignment loss can back-propagate into the model.

Given a cost matrix C (n_rows x n_slots) and row/col marginals, Sinkhorn
produces a soft transport plan P that is differentiable w.r.t. C.

Run (smoke test):  ./.venv/Scripts/python.exe src/sinkhorn_layer.py
"""
import torch


def sinkhorn(cost, row_marg, col_marg, eps=0.1, iters=20):
    """Differentiable Sinkhorn.

    cost:    (n, m) cost matrix (lower = better)
    row_marg:(n,)   row marginal (e.g. ones)
    col_marg:(m,)   column marginal (slot counts)
    Returns: (n, m) soft transport plan (rows sum to row_marg).
    """
    # start from negative cost kernel
    log_K = -cost / eps
    log_K = log_K - log_K.max()
    log_u = torch.zeros_like(row_marg)
    log_v = torch.zeros_like(col_marg)
    for _ in range(iters):
        log_u = torch.log(row_marg + 1e-12) - torch.logsumexp(
            log_K + log_v[None, :], dim=1)
        log_v = torch.log(col_marg + 1e-12) - torch.logsumexp(
            log_K + log_u[:, None], dim=0)
    P = torch.exp(log_K + log_u[:, None] + log_v[None, :])
    return P


def assignment_loss(logits, slot_classes, lam=0.5, eps=0.1, iters=20):
    """Group-level OT assignment loss for ONE subject.

    logits:      (n_seq, K) model logits for this subject
    slot_classes:(m,)      class index for each slot (the protocol multiset)
    lam:         weight on the OT softness (vs cross-entropy below)

    Returns scalar loss:
      * cross-entropy on each row vs its assigned slot's class
      * encourages the soft plan to concentrate on the correct slot
    """
    n, K = logits.shape
    m = len(slot_classes)
    # negative log-prob cost: row i to slot j with class slot_classes[j]
    logp = torch.log_softmax(logits, dim=1)          # (n, K)
    slot_logp = logp[:, slot_classes]                # (n, m)
    cost = -slot_logp                                 # lower cost = better fit
    row_marg = torch.ones(n, device=logits.device)
    col_marg = torch.ones(m, device=logits.device)
    P = sinkhorn(cost, row_marg, col_marg, eps=eps, iters=iters)  # (n, m)
    # expected negative log-likelihood under the soft plan
    loss_ot = (P * cost).sum() / n
    return loss_ot


if __name__ == "__main__":
    torch.manual_seed(0)
    logits = torch.randn(6, 18, requires_grad=True)
    slots = torch.tensor([0, 0, 1, 1, 2, 2])   # 6 slots, class counts
    loss = assignment_loss(logits, slots)
    loss.backward()
    print("loss", float(loss), "grad ok", logits.grad is not None,
          "grad norm", float(logits.grad.norm()))
