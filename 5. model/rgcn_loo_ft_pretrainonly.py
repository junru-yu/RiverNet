#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate spatial transfer with GloFAS pretraining alone.

For each fold, exclude the held-out basin from pretraining and target scaling.
Use its observations only for evaluation. Report skill in the NSE column of
pretrain_only_by_basin.csv. Each fold trains and saves its own weights.

Usage:
    python rgcn_loo_ft_pretrainonly.py [--run-name NAME]
"""
import gc
import json
import os
import sys

# Load numerical libraries through rgcn_loo_ft so NumPy selects the MKL runtime before PyTorch loads.
import rgcn_loo_ft as base

torch = base.torch
log = base.log

# Store results in a dedicated subdirectory of OUTPUT_BASE.
DEFAULT_RUN = f'ablation_pretrainonly_L{base.SEQ_LEN}'

# Save the pretraining function before main() installs the wrapper.
_REAL_PRETRAIN = base.pretrain_models


def pretrain_models(pool, S, wdir, device, in_dim, resume, readonly=False):
    """Skip main()'s run-wide pretraining, keep the per-fold ones.

    base.main() pretrains once, on every basin, before it calls run_loo, whatever
    the arm is. That is exactly the model this arm must not use: it has seen the
    GloFAS of the basins that are later withheld. The call is recognisable by its
    directory, because main() writes to <out>/pretrain_shared while every fold of
    this module writes to <out>/fold<k>/pretrain.
    """
    if os.path.basename(os.path.normpath(wdir)) == 'pretrain_shared':
        log('  [pretrain] skipped, every fold builds its own weights instead')
        return None
    return _REAL_PRETRAIN(pool, S, wdir, device, in_dim, resume, readonly=readonly)


def fit_y_transform_loo(pool, S, bi_hold):
    """base.fit_y_transform restricted to the basins this fold is allowed to use.

    The base version takes the log offset from the mean positive specific
    discharge of every basin in the pool, and the standardisation from
    S['pre_trn']. Both have to skip the withheld basin, otherwise its GloFAS still
    sets the scaling of the target it is scored in. The caller has already filtered
    S['pre_trn']; the skip below keeps this function correct on its own as well.

    Returns (eps, y_mean, y_std) so the fold log can record them.
    """
    np = base.np
    eps_pos = []
    for i, b in enumerate(pool.basins):
        if i == bi_hold:
            continue
        v = b['qg_s']
        m = np.isfinite(v) & (v > 0)
        if m.any():
            eps_pos.append(float(np.mean(v[m])))
    eps = float(max(base.LOG_EPS_FRAC * np.mean(eps_pos), 1e-8)) if eps_pos else 1e-3

    s = ss = 0.0
    n = 0
    for (bi, w) in S['pre_trn']:
        if bi == bi_hold:
            continue
        idx = pool.starts[w] + np.arange(base.SEQ_LEN)
        v = np.log(pool.basins[bi]['qg_s'][idx] + eps).ravel()
        m = np.isfinite(v)
        s += float(v[m].sum())
        ss += float((v[m] ** 2).sum())
        n += int(m.sum())
    y_mean = s / max(n, 1)
    y_std = base.math.sqrt(max(ss / max(n, 1) - y_mean ** 2, 0)) or 1.0
    for b in pool.basins:
        b['eps'] = eps
        b['y_mean'] = y_mean
        b['y_std'] = y_std
    return eps, y_mean, y_std


def _skip_final(pool, cfg, shared_pt, out_dir, device, in_dim):
    """Part 2 switched off, same signature as base.run_final."""
    log('')
    log('[Part 2] skipped, this arm pretrains per fold and scores, nothing else')


def _skip_local(pool, cfg, shared_pt, out_dir, device, in_dim):
    """Part 3 switched off, same signature as base.run_local."""
    log('')
    log('[Part 3] skipped, this arm pretrains per fold and scores, nothing else')


def run_pretrain_only(pool, cfg, folds, shared_pt, out_dir, device, in_dim):
    """Replaces base.run_loo: pretrain per fold, then score the withheld basin.

    shared_pt is ignored on purpose. The weights of a fold have to come from the
    other basins, so they cannot be the run-wide ones. fold fi and test_ids keep
    the numbering of rgcn_loo_ft.make_folds, so a row here lines up with a row of
    that run's loo_by_basin.csv.
    """
    bi_of = {b['bid']: i for i, b in enumerate(pool.basins)}
    log('')
    log(f'[pretrain only] folds={len(folds)}, one pretraining each, '
        f'none of them sees the withheld basin')

    rows = []
    for fi, test_ids in folds:
        bid = sorted(test_ids)[0]
        if bid not in bi_of:
            continue
        bi_hold = bi_of[bid]
        fdir = os.path.join(out_dir, f'fold{fi}')
        os.makedirs(fdir, exist_ok=True)
        done_f = os.path.join(fdir, 'pretrain_only_metrics.json')
        if cfg.resume and os.path.exists(done_f):
            rows += json.load(open(done_f))
            continue

        log('')
        log(f'[fold {fi}] withhold {bid}, pretrain on the other basins')
        base.assign_groups(pool, test_ids)
        S = base.build_samples(pool)
        n_all = len(S['pre_trn'])
        S['pre_trn'] = [(bi, w) for (bi, w) in S['pre_trn'] if bi != bi_hold]
        if not S['pre_trn']:
            log('  no pretraining window left, fold skipped')
            continue
        eps, ym, ys = fit_y_transform_loo(pool, S, bi_hold)
        base.setup_targets(pool)
        log(f'  pretrain windows {len(S["pre_trn"])}/{n_all}, '
            f'y_mean={ym:+.4f} y_std={ys:.4f} eps={eps:.3e}')

        pt = base.pretrain_models(pool, S, os.path.join(fdir, 'pretrain'),
                                  device, in_dim, cfg.resume)
        model = base.make_model(in_dim, device)
        model.load_state_dict(torch.load(pt, map_location=device))
        model.eval()

        df = base.predict_basin(model, model, pool, bi_hold, device)
        if not len(df):
            log('  no prediction, fold skipped')
            del model, S
            gc.collect()
            continue
        row = dict(fold=int(fi), basin=bid, split='pretrain_only',
                   n_seg=int(pool.basins[bi_hold]['N']),
                   n_pre=len(S['pre_trn']),
                   **base.basin_metrics(df, base.EVAL_MIN_N))
        rows.append(row)
        log(f'  {bid} sites={row["n_sites"]} n={row["n_obs"]} '
            f'NSE={row["NSE"]:6.3f} KGE={row["KGE"]:6.3f} '
            f'GloFAS={row["NSE_glo"]:6.3f} dNSE={row["dNSE"]:+.3f}')
        json.dump([row], open(done_f, 'w'), indent=1)
        del df, model, S
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summarize_pretrain_only(rows, out_dir)
    return rows


def summarize_pretrain_only(rows, out_dir):
    """Per-basin table and cross-basin medians for this arm."""
    if not rows:
        log('')
        log('[pretrain only] no completed fold')
        return
    h = base.pd.DataFrame(rows).sort_values('fold').reset_index(drop=True)
    h.to_csv(os.path.join(out_dir, 'pretrain_only_by_basin.csv'), index=False)

    log('')
    log('[pretrain only, leave-one-basin-out, cross-basin medians]')
    for tag, name in (('', 'pretrained'), ('_glo', 'GloFAS')):
        nse = h['NSE' + tag]
        if not nse.notna().any():
            continue
        log(f'  {name:<12s} n={int(nse.notna().sum()):2d} '
            f'NSE={nse.median():6.3f} '
            f'KGE={h["KGE" + tag].median():6.3f} '
            f'r={h["r" + tag].median():5.3f} '
            f'alpha={h["alpha" + tag].median():5.3f} '
            f'beta={h["beta" + tag].median():5.3f}')
    v = h.dropna(subset=['dNSE'])
    if len(v):
        log(f'  vs GloFAS: NSE better {int((v.dNSE > 0).sum())}/{len(v)}, '
            f'dNSE median={v.dNSE.median():+.3f}')
    log(f'  per-basin table written to '
        f'{os.path.join(out_dir, "pretrain_only_by_basin.csv")}')
    log('  note: the withheld basin is absent from pretraining and from the target')
    log('        scaling, so these numbers sit below the NSE_pt column of a')
    log('        rgcn_loo_ft.py run, which keeps its GloFAS in pretraining')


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
    json.dump(dict(variant='pretrain_only', base_script='rgcn_loo_ft.py',
                   changed=['run_loo: one pretraining per fold, then score the '
                            'withheld basin, no fine-tuning',
                            'pretraining set: the withheld basin GloFAS is removed',
                            'target scaling: fitted on the 33 remaining basins',
                            'main() run-wide pretraining: skipped',
                            'Part 2: not run',
                            'Part 3: not run'],
                   unchanged=['pretraining recipe', 'loss', 'splits', 'seeds',
                              'scoring code', 'fold numbering'],
                   note='harder than the NSE_pt column of a rgcn_loo_ft.py run, '
                        'which keeps the withheld basin GloFAS in pretraining'),
              open(os.path.join(d, 'ablation.json'), 'w'), indent=1)


def main():
    if _arg_given('--pretrain-dir'):
        raise SystemExit('--pretrain-dir makes no sense here: every fold trains its '
                         'own weights on the basins it is allowed to see')
    if not _arg_given('--run-name'):
        sys.argv += ['--run-name', DEFAULT_RUN]

    base.run_loo = run_pretrain_only
    base.run_final = _skip_final
    base.run_local = _skip_local
    base.pretrain_models = pretrain_models

    print(f'[ablation] pretraining leave-one-basin-out, output run {_run_name()}',
          flush=True)
    print('[ablation] one pretraining per fold on the other basins, then score the '
          'withheld basin; no fine-tuning anywhere', flush=True)
    _mark()
    base.main()


if __name__ == '__main__':
    main()
