#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Hydrological metric computation and result summaries.

    metric_set           NSE / KGE / r / alpha / beta and the number of valid points
    collect_fold_rows    read the per-fold fold_metrics.json
    summarize            Part 1 (leave-one-out) per-basin table and cross-basin medians
    summarize_final      Part 2 (shared model) per-split summary
    summarize_local      Part 3 (per-basin model) summary and comparison with Part 2
"""
import glob
import json
import math
import os

import numpy as np
import pandas as pd

from river_dl.postproc_utils import log


def metric_set(obs, pred, min_n):
    """Return NSE, KGE, r, alpha, beta and the number of valid points.

    All metrics are computed in physical flow space. NaN is returned when
    the sample is too short or either series has zero variance.
    """
    o = np.asarray(obs, np.float64).ravel()
    p = np.asarray(pred, np.float64).ravel()
    m = np.isfinite(o) & np.isfinite(p)
    o, p = o[m], p[m]
    n = o.size
    if n < max(2, min_n) or o.std() == 0 or p.std() == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, n
    if o.std() < 1e-6 * max(1.0, abs(o.mean())):
        return np.nan, np.nan, np.nan, np.nan, np.nan, n
    nse = 1.0 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)
    r = float(np.corrcoef(o, p)[0, 1])
    alpha = float(p.std() / o.std())
    beta = float(p.mean() / o.mean()) if o.mean() != 0 else np.nan
    kge = 1.0 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2
                          + (((beta - 1) ** 2) if np.isfinite(beta) else 0.0))
    return float(nse), float(kge), r, alpha, (beta if np.isfinite(beta) else np.nan), int(n)


def collect_fold_rows(out_dir):
    """Read and concatenate the per-fold metric files."""
    rows = []
    for f in sorted(glob.glob(os.path.join(out_dir, 'fold*', 'fold_metrics.json'))):
        rows += json.load(open(f))
    return rows


def summarize(rows, out_dir):
    """Part 1 summary: per-basin table and cross-basin medians."""
    if not rows:
        log('  no completed folds')
        return
    hdf = pd.DataFrame(rows).sort_values('fold').reset_index(drop=True)
    hdf.to_csv(os.path.join(out_dir, 'loo_by_basin.csv'), index=False)

    srows = []
    for tag, name in (('', 'finetuned'), ('_pt', 'pretrain_only'), ('_glo', 'GloFAS')):
        r = {'model': name, 'n_basins': int(hdf[f'NSE{tag}'].notna().sum())}
        for m in ('NSE', 'KGE', 'r', 'alpha', 'beta'):
            r[f'{m}_median'] = hdf[f'{m}{tag}'].median()
        srows.append(r)
    sdf = pd.DataFrame(srows)
    sdf.to_csv(os.path.join(out_dir, 'loo_summary.csv'), index=False)

    log('')
    log('[Part 1 cross-basin medians]')
    for _, r in sdf.iterrows():
        log(f'  {r["model"]:<14s} NSE={r.NSE_median:7.3f} KGE={r.KGE_median:7.3f} '
            f'r={r.r_median:6.3f} alpha={r.alpha_median:6.3f} beta={r.beta_median:6.3f}')
    v = hdf.dropna(subset=['dNSE'])
    if len(v):
        log(f'  vs GloFAS : NSE better {int((v.dNSE > 0).sum())}/{len(v)}, '
            f'KGE better {int((v.dKGE > 0).sum())}/{len(v)}, dNSE median={v.dNSE.median():+.3f}')
        log(f'  vs pretrain: NSE better {int((v.dNSE_ft_pt > 0).sum())}/{len(v)}, '
            f'dNSE median={v.dNSE_ft_pt.median():+.3f}')


def summarize_final(fdir):
    """Part 2 summary: cross-basin medians for each split."""
    f = os.path.join(fdir, 'final_metrics_by_basin.csv')
    if not os.path.exists(f):
        return
    m = pd.read_csv(f)
    log('')
    log('[Part 2 shared model]')
    for sp in ('train', 'val', 'test', 'all'):
        d = m[m['split'] == sp]
        if len(d) == 0:
            continue
        v = d.dropna(subset=['dNSE'])
        log(f'  {sp:5s} n={int(d.NSE.notna().sum()):2d} NSE={d.NSE.median():6.3f} '
            f'KGE={d.KGE.median():6.3f} pretrain={d.NSE_pt.median():6.3f} '
            f'GloFAS={d.NSE_glo.median():6.3f} better {int((v.dNSE > 0).sum())}/{len(v)}')


def summarize_local(fdir):
    """Part 3 summary: per-basin models, and a comparison against Part 2."""
    f = os.path.join(fdir, 'local_metrics_by_basin.csv')
    if not os.path.exists(f):
        return
    m = pd.read_csv(f)
    if len(m) == 0:
        return
    log('')
    log('[Part 3 per-basin models]')
    srows = []
    for sp in ('train', 'val', 'test', 'all'):
        d = m[m['split'] == sp]
        if len(d) == 0:
            continue
        v = d.dropna(subset=['dNSE'])
        log(f'  {sp:5s} n={int(d.NSE.notna().sum()):2d} NSE={d.NSE.median():6.3f} '
            f'KGE={d.KGE.median():6.3f} r={d.r.median():.3f} alpha={d.alpha.median():.3f} '
            f'beta={d.beta.median():.3f} pretrain={d.NSE_pt.median():6.3f} '
            f'GloFAS={d.NSE_glo.median():6.3f} better {int((v.dNSE > 0).sum())}/{len(v)}')
        r = dict(split=sp, n_basins=int(d.NSE.notna().sum()))
        for c in ('NSE', 'KGE', 'r', 'alpha', 'beta', 'NSE_pt', 'KGE_pt', 'NSE_glo', 'KGE_glo'):
            r[f'{c}_median'] = d[c].median()
        srows.append(r)
    if srows:
        pd.DataFrame(srows).to_csv(os.path.join(fdir, 'local_summary.csv'), index=False)

    f2 = os.path.join(os.path.dirname(fdir.rstrip('\\/')), 'final', 'final_metrics_by_basin.csv')
    if not os.path.exists(f2):
        return
    g = pd.read_csv(f2)
    g = g[g['split'] == 'test'][['basin', 'NSE', 'KGE']].rename(
        columns={'NSE': 'NSE_shared', 'KGE': 'KGE_shared'})
    t = m[m['split'] == 'test'][['basin', 'n_obs', 'NSE', 'KGE', 'NSE_pt', 'NSE_glo']].rename(
        columns={'NSE': 'NSE_local', 'KGE': 'KGE_local'})
    j = t.merge(g, on='basin', how='left')
    j['local_minus_shared'] = j['NSE_local'] - j['NSE_shared']
    j.to_csv(os.path.join(fdir, 'local_vs_shared_test.csv'), index=False)
    v = j['local_minus_shared'].dropna()
    if len(v):
        log('')
        log('[Part 3 vs Part 2 on test]')
        log(f'  local NSE={j.NSE_local.median():6.3f} shared={j.NSE_shared.median():6.3f} '
            f'pretrain={j.NSE_pt.median():6.3f} GloFAS={j.NSE_glo.median():6.3f}')
        log(f'  local better than shared: {int((v > 0).sum())}/{len(v)}, '
            f'dNSE median={v.median():+.3f}')
