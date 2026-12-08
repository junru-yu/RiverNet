#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Junction water-balance consistency: analysis part (two small tables only, no figures).

Metrics:
  S     = sum of all direct-upstream discharge at a junction
  R     = (Q_down - S) / max(|Q_down|, PI_EPS), PI-GCN normalisation, 0 means fully closed
  beta  = sum_t Q_down / sum_t S, volume ratio over the study period, 1 means fully closed

Output (written to <run>/physics_check_v2/), two tables only:
  basin_summary.csv   basin, n_junction, beta_agg, rp_med
                      rp_med = median of |R| over all junction samples in the basin
  group_summary.csv   basin, group_kind, group, n, rp_med
                      group_kind is season / flow / flow_tail

Figures are produced by fig_consistency.R.

Usage:
  python physics_check_analysis.py
  python physics_check_analysis.py --run nograph
  python physics_check_analysis.py --max-basins 5
"""
import os
import glob
import argparse

import numpy as np
import pandas as pd

# Configuration
RUNS = {
    'base': '/data2/share/elpt_2026_001263/YJR/eu_monthly/lev03_loo_output/run_L12',
    'nograph': '/data2/share/elpt_2026_001263/YJR/eu_monthly/lev03_loo_output/ablation_nograph_L12',
}
CACHE_DIR = '/data2/share/elpt_2026_001263/YJR/eu_monthly/lev03_loo_output/cache'
INPUT_BASE = '/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_prep'

# Prediction column to analyze.
MODEL = 'Q_pred'

# Exclude samples with Q_down + S below this threshold.
MIN_FLOW = 1e-6
# Lower bound for the denominator of R.
PI_EPS = MIN_FLOW
# Clip R to ±PI_CLIP before computing statistics to limit the effect of near-zero downstream flow.
PI_CLIP = 10.0
# Minimum sample count required to report a group.
MIN_GROUP_N = 30

SEASON_ORDER = ['MAM', 'JJA', 'SON', 'DJF']
FLOW_ORDER = ['low', 'mid', 'high']
TAIL_ORDER = ['P<=1', 'P<=5', 'P>=95', 'P>=99']


# Loading
def load_cache_entry(cache_dir, bid):
    """Read the per-basin npz cache written by the training script."""
    cf = os.path.join(cache_dir, f'{bid}.npz')
    if not os.path.exists(cf):
        return None
    with np.load(cf, allow_pickle=True) as z:
        r = {k: z[k] for k in z.files}
    r['segs'] = r['segs'].astype(str)
    return r


def find_basin_dirs(input_base):
    """basin id -> directory holding the raw files."""
    out = {}
    for d in sorted(os.listdir(input_base)):
        full = os.path.join(input_base, d)
        if not os.path.isdir(full):
            continue
        hits = sorted(glob.glob(os.path.join(full, '*_input.parquet')))
        if not hits:
            continue
        out[os.path.basename(hits[0])[:-len('_input.parquet')]] = full
    return out


def _norm_ids(a):
    """Normalise ids the same way the cache was written."""
    out = []
    for v in np.asarray(a).ravel():
        if isinstance(v, bytes):
            v = v.decode()
        try:
            out.append(str(int(float(v))))
        except (ValueError, TypeError):
            out.append(str(v).strip())
    return np.array(out, dtype=object)


def load_dist(dirpath, segs, dist_file='distance_matrix_major.npz',
              dist_names='rowcolnames', dist_key='upstream'):
    """Slice the upstream distance matrix down to a single basin (rows and columns are that basin's segments)."""
    f = os.path.join(dirpath, dist_file)
    if not os.path.exists(f):
        return None
    with np.load(f, allow_pickle=True) as z:
        if dist_key not in z.files:
            return None
        dist = np.asarray(z[dist_key], np.float64)
        names = _norm_ids(z[dist_names])
    pos = {n: i for i, n in enumerate(names)}
    want = _norm_ids(np.asarray(segs))
    if any(s not in pos for s in want):
        return None
    idx = [pos[s] for s in want]
    return dist[np.ix_(idx, idx)]


# Topology and metrics
def direct_parents(A):
    """Immediate downstream segment of every segment; par[j] == -1 means no downstream.

    Non-finite values are replaced with inf first: np.argmin returns the index of
    a NaN, which would silently drop a valid edge.
    """
    D = np.asarray(A, np.float64)
    N = D.shape[0]
    if N == 0:
        return np.full(0, -1, np.int64)
    D = np.where(np.isfinite(D), D, np.inf)
    par = np.argmin(D, axis=0).astype(np.int64)
    di = np.arange(N)
    self_hit = (par == di) & np.isfinite(D[di, di])
    for j in np.nonzero(self_hit)[0]:
        col = D[:, j].copy()
        col[j] = np.inf
        k = int(np.argmin(col))
        par[j] = k if np.isfinite(col[k]) else -1
    bad = (par < 0) | ~np.isfinite(D[np.clip(par, 0, N - 1), di])
    par[bad] = -1
    return par


def junction_arms(par):
    """Arms of every true junction (two or more immediate upstream segments)."""
    e = np.empty(0, np.int64)
    has = par >= 0
    if not has.any():
        return e, e, e, e
    up_all = np.nonzero(has)[0]
    dn_all = par[has]
    n_up = np.bincount(dn_all, minlength=len(par))
    keep = n_up[dn_all] >= 2
    if not keep.any():
        return e, e, e, e
    up, dn = up_all[keep], dn_all[keep]
    order = np.argsort(dn, kind='stable')
    up, dn = up[order], dn[order]
    nodes, starts = np.unique(dn, return_index=True)
    return nodes, up, dn, starts


def junction_series(Q, par, min_flow=MIN_FLOW):
    """Downstream flow and upstream sum at every time step, plus the evaluable mask."""
    nodes, up, dn, starts = junction_arms(par)
    if len(nodes) == 0:
        return None, None, None, nodes
    Qu = Q[:, up]
    fin = np.isfinite(Qu)
    su = np.add.reduceat(np.where(fin, Qu, 0.0), starts, axis=1)
    cnt = np.add.reduceat(fin.astype(np.int32), starts, axis=1)
    n_arm = np.diff(np.append(starts, len(up)))
    qd = Q[:, nodes]
    ok = (cnt == n_arm[None, :]) & np.isfinite(qd) & ((qd + su) > min_flow)
    return qd, su, ok, nodes


def closure_residual(Q, par):
    """Closure residual at every junction and time step; returns a flattened sample array."""
    qd, su, ok, nodes = junction_series(Q, par)
    if qd is None or not ok.any():
        return None
    ti, jj = np.nonzero(ok)
    q_d, q_u = qd[ti, jj], su[ti, jj]
    r_pi = (q_d - q_u) / np.maximum(np.abs(q_d), PI_EPS)
    return dict(resid_pi=r_pi, q_down=q_d, q_up=q_u,
                ti=ti.astype(np.int32), jj=jj.astype(np.int32))


def beta_aggregate(qd, su):
    """Basin-level volume closure rate: total ratio over all junctions and all time steps."""
    den = float(su.sum())
    return float(qd.sum() / den) if den > 0 else np.nan


def season_tags(dates):
    """Northern Hemisphere meteorological seasons."""
    m = pd.DatetimeIndex(dates).month.to_numpy()
    return np.select([np.isin(m, [3, 4, 5]), np.isin(m, [6, 7, 8]),
                      np.isin(m, [9, 10, 11])], ['MAM', 'JJA', 'SON'],
                     default='DJF')


def _med_abs(v):
    """Median of |R|, clipped to ±PI_CLIP before the statistics."""
    return float(np.median(np.abs(np.clip(v, -PI_CLIP, PI_CLIP))))


def basin_stats(bid, df, cache, dist):
    """All the numbers for one basin; returns None when there is no usable sample."""
    segs = cache['segs']
    N = len(segs)
    par = direct_parents(dist)
    if (par >= 0).sum() == 0:
        return None, []

    pos = {s: i for i, s in enumerate(_norm_ids(segs))}
    d = df[['seg_id_nat', 'date', MODEL]].copy()
    d['seg_key'] = _norm_ids(d['seg_id_nat'].to_numpy())
    d = d[d['seg_key'].isin(list(pos))]
    if len(d) == 0:
        return None, []
    d['date'] = pd.to_datetime(d['date'])
    dates = pd.DatetimeIndex(np.sort(d['date'].unique()))

    # Preserve the complete time axis, including dates with only missing values.
    p = d.pivot_table(index='date', columns='seg_key', values=MODEL,
                      aggfunc='mean').reindex(index=dates)
    Q = np.full((len(dates), N), np.nan)
    if p.shape[1]:
        Q[:, [pos[s] for s in p.columns]] = p.to_numpy()
    if not np.isfinite(Q).any():
        return None, []

    cl = closure_residual(Q, par)
    if cl is None:
        return None, []

    qd, su, jj, ti = cl['q_down'], cl['q_up'], cl['jj'], cl['ti']
    rpi = cl['resid_pi']

    basin_row = dict(basin=bid,
                     n_junction=int(len(junction_arms(par)[0])),
                     beta_agg=beta_aggregate(qd, su),
                     rp_med=_med_abs(rpi))

    # Group by season, flow tercile, and flow percentile tails. Rank flows within each junction.
    s4 = season_tags(dates)
    rk = pd.Series(qd + su).groupby(jj).rank(pct=True).to_numpy()
    masks = [('season', g, s4[ti] == g) for g in SEASON_ORDER]
    masks += [('flow', 'low', rk <= 1 / 3),
              ('flow', 'mid', (rk > 1 / 3) & (rk <= 2 / 3)),
              ('flow', 'high', rk > 2 / 3)]
    masks += [('flow_tail', 'P<=1', rk <= 0.01),
              ('flow_tail', 'P<=5', rk <= 0.05),
              ('flow_tail', 'P>=95', rk >= 0.95),
              ('flow_tail', 'P>=99', rk >= 0.99)]

    grows = []
    for kind, g, m in masks:
        if m.sum() >= MIN_GROUP_N:
            grows.append(dict(basin=bid, group_kind=kind, group=g,
                              n=int(m.sum()), rp_med=_med_abs(rpi[m])))
    return basin_row, grows


def main():
    ap = argparse.ArgumentParser(description='Junction consistency analysis')
    ap.add_argument('--run', default='base', choices=list(RUNS),
                    help='base = main model, nograph = no-graph ablation')
    ap.add_argument('--out-dir', default='', help='default <run>/physics_check_v2')
    ap.add_argument('--max-basins', type=int, default=0)
    a = ap.parse_args()

    run_dir = RUNS[a.run]
    out_dir = a.out_dir or os.path.join(run_dir, 'physics_check_v2')
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(run_dir, 'predictions', '*.parquet')))
    if not files:
        raise SystemExit(f'no prediction files: {os.path.join(run_dir, "predictions")}')
    if a.max_basins > 0:
        files = files[:a.max_basins]
    basin_dirs = find_basin_dirs(INPUT_BASE)

    basin_rows, group_rows = [], []
    for i, f in enumerate(files):
        df = pd.read_parquet(f)
        bid = str(df['basin'].iloc[0])
        cache = load_cache_entry(CACHE_DIR, bid)
        if cache is None or bid not in basin_dirs:
            continue
        dist = load_dist(basin_dirs[bid], cache['segs'])
        if dist is None:
            continue
        b, g = basin_stats(bid, df, cache, dist)
        if b is not None:
            basin_rows.append(b)
            group_rows += g
        if (i + 1) % 5 == 0 or i + 1 == len(files):
            print(f'  {i + 1}/{len(files)} basins done')

    if not basin_rows:
        raise SystemExit('no basin produced a result; check CACHE_DIR and INPUT_BASE')

    bt = pd.DataFrame(basin_rows)
    gt = pd.DataFrame(group_rows)
    bt.to_csv(os.path.join(out_dir, 'basin_summary.csv'), index=False)
    gt.to_csv(os.path.join(out_dir, 'group_summary.csv'), index=False)

    # Print the summary statistics shown in the figure.
    g = gt
    def m_of(kind, key):
        v = g.loc[(g['group_kind'] == kind) & (g['group'] == key), 'rp_med']
        return float(v.median()) if len(v) else np.nan

    print('')
    print(f'[out] {out_dir}/basin_summary.csv  ({len(bt)} rows)')
    print(f'[out] {out_dir}/group_summary.csv  ({len(gt)} rows)')
    print('')
    print(f'beta_agg  median  {bt["beta_agg"].median():.3f}'
          f'   (n = {int(bt["beta_agg"].notna().sum())})')
    print('season      ' + '  '.join(
        f'{k} {m_of("season", k):.3f}' for k in SEASON_ORDER))
    print('flow        ' + '  '.join(
        f'{k} {m_of("flow", k):.3f}' for k in FLOW_ORDER))
    print('flow_tail   ' + '  '.join(
        f'{k} {m_of("flow_tail", k):.3f}' for k in TAIL_ORDER))
    print(f'overall median |R|  {bt["rp_med"].median():.3f}')


if __name__ == '__main__':
    main()
