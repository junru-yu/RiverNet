#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Graph-free LSTM ablation for leave-one-basin-out and shared-model evaluation.

Each river segment is modeled independently. Both GloFAS pretraining and
fine-tuning use the graph-free LSTM. Supply graph-free weights if using
--pretrain-dir.

Usage:
    python rgcn_loo_ft_nograph.py [--run-name NAME]
"""
import json
import os
import sys

# Load numerical libraries through rgcn_loo_ft so NumPy selects the MKL runtime before PyTorch loads.
import rgcn_loo_ft as base

torch = base.torch
nn = base.nn

# Store results in a dedicated subdirectory of OUTPUT_BASE.
DEFAULT_RUN = f'ablation_nograph_L{base.SEQ_LEN}'

# Run parts 1 and 2 by default. Set this to (1,) to run only leave-one-basin-out evaluation.
RUN_PARTS = (1, 2)


class SegLSTM(nn.Module):
    """base.RGCN with the graph term removed.

    Same gates, same dropout, same learned initial state and same output layer
    as base.RGCN. The only difference is that the cell state receives nothing
    from other segments, so every segment is an independent LSTM sequence.
    """

    def __init__(self, input_dim, hidden_dim, dropout=0.2, recur_dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_dim
        self.weight_ih = nn.Parameter(torch.Tensor(input_dim, hidden_dim * 4))
        self.weight_hh = nn.Parameter(torch.Tensor(hidden_dim, hidden_dim * 4))
        self.bias = nn.Parameter(torch.Tensor(hidden_dim * 4))
        self.h0 = nn.Parameter(torch.zeros(1, hidden_dim))
        self.c0 = nn.Parameter(torch.zeros(1, hidden_dim))
        self.drop = nn.Dropout(dropout)
        self.recur_drop = nn.Dropout(recur_dropout)
        self.out_dense = nn.Linear(hidden_dim, 1)
        # Use Xavier initialization for weight matrices and zeros for the learned state and vectors.
        for name, p in self.named_parameters():
            if name in ('h0', 'c0'):
                nn.init.zeros_(p.data)
            elif p.data.ndim >= 2:
                nn.init.xavier_uniform_(p.data)
            else:
                nn.init.zeros_(p.data)

    def forward(self, x, A=None):
        """A is accepted and ignored, so the signature matches base.RGCN."""
        B, N, T, F = x.shape
        HS = self.hidden_size
        x = self.drop(x).reshape(B * N, T, F)
        h = self.h0.expand(B * N, -1).contiguous()
        c = self.c0.expand(B * N, -1).contiguous()
        seq = []
        for t in range(T):
            gates = x[:, t, :] @ self.weight_ih + h @ self.weight_hh + self.bias
            i_t = torch.sigmoid(gates[:, :HS])
            f_t = torch.sigmoid(gates[:, HS:HS * 2])
            g_t = torch.tanh(gates[:, HS * 2:HS * 3])
            o_t = torch.sigmoid(gates[:, HS * 3:])
            c = f_t * c + i_t * self.recur_drop(g_t)
            h = o_t * torch.tanh(c)
            seq.append(h)
        return self.out_dense(torch.stack(seq, 1)).view(B, N, T, 1)


def make_model(in_dim, device):
    """Same call signature and same hyper-parameters as base.make_model."""
    return SegLSTM(in_dim, base.HIDDEN, base.DROPOUT, base.RECUR_DROPOUT).to(device)


def _skip_final(pool, cfg, shared_pt, out_dir, device, in_dim):
    """Part 2 switched off, same signature as base.run_final."""
    base.log('')
    base.log('[Part 2] skipped, RUN_PARTS has no 2')


def _skip_local(pool, cfg, shared_pt, out_dir, device, in_dim):
    """Part 3 switched off, same signature as base.run_local."""
    base.log('')
    base.log('[Part 3] skipped, RUN_PARTS has no 3')


def _arg_given(flag):
    return any(a == flag or a.startswith(flag + '=') for a in sys.argv)


def _run_name():
    """The run name main() will use, so the marker lands in the right directory."""
    for i, a in enumerate(sys.argv):
        if a == '--run-name' and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith('--run-name='):
            return a.split('=', 1)[1]
    return f'run_L{base.SEQ_LEN}'


def _mark():
    """Make the output directory say what it is, next to protocol.json."""
    d = os.path.join(base.OUTPUT_BASE, _run_name())
    os.makedirs(d, exist_ok=True)
    json.dump(dict(variant='no_graph', base_script='rgcn_loo_ft.py',
                   changed=['make_model: the cell state gets no upstream aggregate',
                            'Part 3: not run'],
                   unchanged=['GloFAS pretraining', 'GloFAS replay', 'L2-SP',
                              'body learning rate multiplier', 'loss', 'splits',
                              'seeds', 'Part 1 and Part 2'],
                   parts=list(RUN_PARTS)),
              open(os.path.join(d, 'ablation.json'), 'w'), indent=1)


def main():
    if _arg_given('--pretrain-dir'):
        raise SystemExit(
            '--pretrain-dir cannot be reused here: those weights have weight_q and '
            'bias_q, which this graph-free cell does not have. Let the run build its '
            'own pretrained weights.')
    if not _arg_given('--run-name'):
        sys.argv += ['--run-name', DEFAULT_RUN]
    print(f'[ablation] graph term removed, parts {list(RUN_PARTS)}, '
          f'output run {_run_name()}', flush=True)
    print('[ablation] pretraining, replay, L2-SP and the body learning rate are '
          'unchanged from rgcn_loo_ft.py', flush=True)
    _mark()
    base.make_model = make_model
    if 2 not in RUN_PARTS:
        base.run_final = _skip_final
    if 3 not in RUN_PARTS:
        base.run_local = _skip_local
    base.main()


if __name__ == '__main__':
    main()
