#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Helpers for PyTorch training.

    set_seed         fix the numpy and torch random seeds
    masked_huber     Huber loss that ignores NaN targets
    make_optimizer   Adam that uses a different learning rate for the output
                     layer and for the body during fine-tuning

This module depends only on numpy and torch.
"""
import numpy as np
import torch


def set_seed(seed):
    """Fix the numpy and torch random seeds."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_huber(y_true, y_pred, delta):
    """Huber loss that ignores NaN targets; falls back to squared error if delta <= 0."""
    m = ~torch.isnan(y_true)
    if m.sum() == 0:
        return torch.zeros((), device=y_pred.device, requires_grad=True)
    e = y_true[m] - y_pred[m]
    if delta is None or delta <= 0:
        return (e ** 2).mean()
    a = e.abs()
    return torch.where(a <= delta, 0.5 * e * e, delta * (a - 0.5 * delta)).mean()


def make_optimizer(model, lr, is_ft, head_prefix, body_lr_mult):
    """Build the optimiser.

    Parameters whose name starts with head_prefix are the output layer: during
    fine-tuning they keep the full learning rate while the body uses
    lr * body_lr_mult. Pretraining uses one rate for all parameters.
    """
    if not is_ft or abs(body_lr_mult - 1.0) < 1e-12:
        return torch.optim.Adam(model.parameters(), lr=lr)
    head = [p for n, p in model.named_parameters() if n.startswith(head_prefix)]
    body = [p for n, p in model.named_parameters() if not n.startswith(head_prefix)]
    return torch.optim.Adam([{'params': body, 'lr': lr * body_lr_mult},
                             {'params': head, 'lr': lr}])
