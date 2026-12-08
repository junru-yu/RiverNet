#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train from random initialization for leave-one-basin-out and shared-model evaluation.

Training uses observations with GloFAS-based target scaling. GloFAS pretraining,
replay, and L2-SP are disabled. The model uses a single learning rate, and
pretraining metrics are reported as missing.

Usage:
    python rgcn_loo_ft_nopretrain.py [--run-name NAME]
"""
import json
import os
import sys

# Load numerical libraries through rgcn_loo_ft so NumPy selects the MKL runtime before PyTorch loads.
import rgcn_loo_ft as base

torch = base.torch

# Store results in a dedicated subdirectory of OUTPUT_BASE.
DEFAULT_RUN = f'ablation_nopretrain_L{base.SEQ_LEN}'

# Run parts 1 and 2 by default. Set this to (1,) to run only leave-one-basin-out evaluation.
RUN_PARTS = (1, 2)

# Leave pretraining metrics blank for runs without pretraining.
PT_KEYS = ('NSE_pt', 'KGE_pt', 'r_pt', 'alpha_pt', 'beta_pt', 'dNSE_ft_pt')


def pretrain_models(pool, S, wdir, device, in_dim, resume, readonly=False):
    """No pretraining: return None so every caller builds a fresh model.

    Keeps the signature of base.pretrain_models, which every call site tests for
    truthiness: run_loo, run_final and run_local all fall back to
    pretrain_models themselves, so returning None disables the stage everywhere.
    """
    base.log('  [pretrain] skipped, this variant has no pretraining stage')
    if wdir:
        base.log(f'  [pretrain] nothing written to {wdir}')
    return None


def finetune_model(pool, S, pt_path, wdir, device, in_dim, seed, replay_s):
    """base.finetune_model starting from a random initialisation, no replay.

    pt_path is always None here. replay_s is accepted and ignored: those are the
    GloFAS windows, and this variant does not train on GloFAS.

    The second return value is the same object as the first. predict_basin takes
    two models so that the caller can compare against the model from before the
    fine-tuning, and there is no such model here; its predictions are therefore
    never scored, because basin_metrics blanks the _pt columns below.
    """
    base.set_seed(seed)
    m = base.make_model(in_dim, device)
    ft_w = os.path.join(wdir, 'finetuned.pth')
    base.log(f'  [finetune] epochs={base.FT_EPOCHS} lr={base.FT_LR} '
             f'windows={len(S["ft_trn"])} from a random initialisation, no replay')
    base.run_train(m, pool, S['ft_trn'], S['val'], 'Yobs', base.FT_EPOCHS, base.FT_LR,
                   base.PATIENCE, ft_w, os.path.join(wdir, 'finetune_log.csv'),
                   'ft', seed, replay_s=None)
    m.load_state_dict(torch.load(ft_w, map_location=device))
    m.eval()
    return m, m


# Keep a reference to basin_metrics so the wrapper can call it without recursing.
_BASE_BASIN_METRICS = base.basin_metrics


def basin_metrics(df, min_n):
    """base.basin_metrics with the pretrain-only columns blanked.

    Without pretraining there is no earlier model to score, so NSE_pt and the rest
    have no meaning. NaN says the comparison does not exist, which is what the
    table should say. Everything else, in particular NSE/KGE and dNSE against
    GloFAS, is the base function's own number.
    """
    row = _BASE_BASIN_METRICS(df, min_n)
    for k in PT_KEYS:
        row[k] = float('nan')
    return row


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
    json.dump(dict(variant='no_pretrain', base_script='rgcn_loo_ft.py',
                   changed=['pretrain_models: no pretraining stage, in any part',
                            'GloFAS replay: off',
                            'L2-SP: 0',
                            'body learning rate multiplier: 1.0',
                            'Part 3: not run'],
                   unchanged=['target scaling', 'loss', 'splits', 'seeds',
                              'epochs', 'learning rate', 'Part 1 and Part 2'],
                   parts=list(RUN_PARTS),
                   note='NSE_pt / KGE_pt / dNSE_ft_pt are NaN: there is no model '
                        'before the fine-tuning to score'),
              open(os.path.join(d, 'ablation.json'), 'w'), indent=1)


def main():
    if _arg_given('--pretrain-dir'):
        raise SystemExit('--pretrain-dir is meaningless here: this variant has no '
                         'pretraining stage to reuse or to protect')
    if not _arg_given('--run-name'):
        sys.argv += ['--run-name', DEFAULT_RUN]

    base.LAMBDA_L2SP = 0.0
    base.BODY_LR_MULT = 1.0
    base.pretrain_models = pretrain_models
    base.finetune_model = finetune_model
    base.basin_metrics = basin_metrics
    if 2 not in RUN_PARTS:
        base.run_final = _skip_final
    if 3 not in RUN_PARTS:
        base.run_local = _skip_local

    print(f'[ablation] pretraining stage removed, parts {list(RUN_PARTS)}, '
          f'output run {_run_name()}', flush=True)
    print('[ablation] lambda_l2sp=0 replay=off body_lr_mult=1; everything else is '
          'rgcn_loo_ft.py', flush=True)
    _mark()
    base.main()


if __name__ == '__main__':
    main()
