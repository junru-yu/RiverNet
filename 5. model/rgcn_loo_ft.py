#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Graph convolutional recurrent network for monthly streamflow prediction.

The model is pretrained to reproduce GloFAS and then fine-tuned on observations.
Three experiments are reported:

  Part 1  Leave-one-basin-out cross validation on gauged basins, measuring how
          well the model transfers to a basin with no observations.
  Part 2  A single shared model fine-tuned on all gauged basins, used to predict
          the ungauged basins.
  Part 3  One dedicated model per gauged basin, fine-tuned on that basin only.
          This is the main result. It uses the basin's own observations, so it
          is an upper reference rather than an ungauged-basin estimate. Metrics
          are reported separately for the train, validation and test periods.

Every basin is written exactly once to the predictions directory: gauged basins
from their Part 3 model, ungauged basins from the Part 2 shared model.

Targets are converted to specific discharge (mm/day), log transformed and
globally standardised. The adjacency matrix is the upstream distance matrix
normalised so that every row sums to one.

Fine-tuning regularisation: GloFAS replay over all basins, L2-SP on the body
parameters only, and a lower learning rate for the body than for the head.

Usage:
  python rgcn_loo_ft.py
  python rgcn_loo_ft.py --run-name my_run
  python rgcn_loo_ft.py --pretrain-dir /path/to/pretrain_shared
  python rgcn_loo_ft.py --fresh          # ignore every cached fold / model

Resuming: a finished fold or model is reused only when the configuration stamp
written next to it still matches the current settings. Changing any model,
training or split constant therefore retrains instead of silently reporting the
numbers of the previous run.
"""
import os, sys, glob, json, time, math, argparse, gc, copy, hashlib
from datetime import datetime
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Load the bundled river_dl package when available. Fall back to the installed package.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in ('.', 'utils/river_dl', '../utils/river_dl', '../river_dl',
              '../environment/utils/river_dl', 'river_dl'):
    _root = os.path.abspath(os.path.join(_HERE, _cand))
    if os.path.isfile(os.path.join(_root, 'river_dl', '__init__.py')):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from river_dl.preproc_utils import norm_seg_ids, prep_adj_matrix, to_month
from river_dl.postproc_utils import Tee, log
from river_dl.evaluate import (collect_fold_rows, metric_set, summarize,
                               summarize_final, summarize_local)
from river_dl.torch_utils import masked_huber, make_optimizer, set_seed
import river_dl.preproc_utils as _preproc_mod

INPUT_BASE = '/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_prep'
OUTPUT_BASE = '/data2/share/elpt_2026_001263/YJR/eu_monthly/lev03_loo_output'

SEG_COL = 'seg_id_nat'
DATE_COL = 'date'
GLOFAS_COL = 'discharge'
AREA_COL = 'upland_area'
DIST_FILE = 'distance_matrix_major.npz'
DIST_NAMES = 'rowcolnames'
DIST_KEY = 'upstream'

DYN_VARS = ['pev', 'sro', 'ssro', 't2m', 'tp', 'u10', 'v10', 'lai', 'gw', 'sd', 'ssrd', 'sm']
STATIC_VARS = ['DRAINAGE', 'IL', 'NONSOIL', 'PHASE1', 'PHASE2', 'REF_DEPTH', 'ROOTS', 'SWR','AWC_CLASS',
               'T_TEXTURE', 'dem', 'seg_length', 'basin_area', 'upland_area']
LOG_STATIC = ['basin_area', 'seg_length', 'upland_area']

# Use one timestamp per month, at the start of the month.
DATES = pd.date_range('1982-01-01', '2022-12-31', freq='MS')
T_ALL = len(DATES)

SEQ_LEN = 12
STRIDE_RATIO = 0.5
HIDDEN = 64
DROPOUT = 0.2
RECUR_DROPOUT = 0.2
PT_EPOCHS = 30
FT_EPOCHS = 30
PATIENCE = 10
PT_LR = 1e-3
FT_LR = 5e-4
BATCH_WINDOWS = 32
MAX_NODES = 8192

VAL_FRAC = 0.2
TEST_FRAC = 0.1
EVAL_MIN_N = 2
SEED = 100

REPLAY_FRAC = 0.3
LAMBDA_L2SP = 1e-4
BODY_LR_MULT = 0.3
HUBER_DELTA = 0.5
GRAD_CLIP = 3.0
LOG_EPS_FRAC = 0.01
Q2MM = 86.4


def adj_fingerprint():
    """Identify the adjacency configuration.

    Written into the cache and into the run metadata so that results built with
    a different adjacency can never be mixed up. Change this string whenever the
    way the adjacency matrix is built changes, which invalidates old caches.
    """
    return f'{DIST_KEY}|row'


def _source_signature(*paths):
    """Size, modification time and inode change time of each source file.

    Size and mtime alone miss one case that matters here: a file uploaded with
    rsync -a or scp -p keeps its mtime, and an edit that does not change the
    length keeps its size, so the pair looks untouched although the content moved.
    ctime cannot be preserved by those tools, it updates on every write, so the
    three together catch it.
    """
    out = {}
    for p in paths:
        if not p:
            continue
        try:
            st = os.stat(p)
            out[os.path.basename(p)] = [int(st.st_size), int(st.st_mtime_ns),
                                        int(st.st_ctime_ns)]
        except OSError:
            out[os.path.basename(p)] = None
    return out


def data_fingerprint(d='', inp_file=''):
    """Identify the settings and the source files that shape the cached arrays.

    The npz cache holds parsed inputs, not model outputs, so it has to be rebuilt
    when the variable lists, the study period, the adjacency, or the contents of
    the files being parsed change. The last one is why the sources' size and mtime
    are in the key: rebuilding Q_observations.csv for one basin changes no setting,
    and without this the old parse would be reused and the old numbers reported as
    if nothing had happened.

    The signature is per basin, so editing one basin's files invalidates only that
    basin's cache and leaves the other 33 alone.
    """
    files = _source_signature(
        inp_file,
        os.path.join(d, 'Q_observations.csv') if d else '',
        os.path.join(d, DIST_FILE) if d else '')
    return json.dumps(dict(adj=adj_fingerprint(),
                           dates=[str(DATES[0].date()), str(DATES[-1].date())],
                           dyn=list(DYN_VARS), static=list(STATIC_VARS),
                           log_static=list(LOG_STATIC),
                           glo=GLOFAS_COL, area=AREA_COL,
                           dist=[DIST_FILE, DIST_KEY, DIST_NAMES],
                           input_base=INPUT_BASE,
                           files=files), sort_keys=True)


def data_signature():
    """One hash over the source files of every basin this run works on.

    config_dict() covers settings only, so it cannot notice a rebuilt parquet or a
    corrected observation file: none of those changes a setting, and every stamped
    step would be considered reusable and the previous numbers reported again. This
    walks the same basins discover_basins() returns, folds their size and mtime into
    a single hash, and puts it in the stamp, so an edited source file makes every
    derived artefact stale instead of being silently replayed.
    """
    try:
        basins = discover_basins()
    except Exception:
        return 'unavailable'
    sig = {bid: _source_signature(inp,
                                  os.path.join(d, 'Q_observations.csv'),
                                  os.path.join(d, DIST_FILE))
           for bid, d, inp in basins}
    return hashlib.sha1(json.dumps(sig, sort_keys=True).encode()).hexdigest()


def config_dict():
    """Every setting that changes the trained weights or the data split.

    The dict is written next to each cached result. When it no longer matches,
    the cached result is stale and the step is recomputed, so editing a
    hyperparameter can never silently reproduce the previous run's numbers.
    data is the hash of the source files, for the same reason: correcting an input
    file is not a setting, but it has to invalidate everything derived from it.
    """
    return dict(version=2,
                data=data_signature(),
                adj=adj_fingerprint(),
                seq_len=SEQ_LEN, stride_ratio=STRIDE_RATIO,
                hidden=HIDDEN, dropout=DROPOUT, recur_dropout=RECUR_DROPOUT,
                pt_epochs=PT_EPOCHS, ft_epochs=FT_EPOCHS, patience=PATIENCE,
                pt_lr=PT_LR, ft_lr=FT_LR, batch_windows=BATCH_WINDOWS,
                max_nodes=MAX_NODES,
                val_frac=VAL_FRAC, test_frac=TEST_FRAC, eval_min_n=EVAL_MIN_N,
                seed=SEED,
                replay_frac=REPLAY_FRAC, lambda_l2sp=LAMBDA_L2SP,
                body_lr_mult=BODY_LR_MULT, huber_delta=HUBER_DELTA,
                grad_clip=GRAD_CLIP, log_eps_frac=LOG_EPS_FRAC, q2mm=Q2MM,
                dyn_vars=list(DYN_VARS), static_vars=list(STATIC_VARS),
                log_static=list(LOG_STATIC),
                glo_col=GLOFAS_COL, area_col=AREA_COL,
                dist=[DIST_FILE, DIST_KEY, DIST_NAMES],
                input_base=INPUT_BASE)


STAMP_FILE = 'config_stamp.json'


def write_stamp(dir_path):
    """Record the current configuration in a directory holding cached results."""
    os.makedirs(dir_path, exist_ok=True)
    with open(os.path.join(dir_path, STAMP_FILE), 'w') as f:
        json.dump(dict(config=config_dict()), f, indent=1, sort_keys=True)


def read_stamp(dir_path):
    """Return the configuration stored in a directory, or None if absent."""
    p = os.path.join(dir_path, STAMP_FILE)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            return json.load(f).get('config')
    except Exception:
        return None


def stamp_matches(dir_path):
    """True when the directory was produced by the current configuration."""
    old = read_stamp(dir_path)
    return old is not None and old == config_dict()


def cached(cfg, dir_path, marker):
    """True when a finished step can be reused for the current configuration.

    Both the completion marker and a matching configuration stamp are required,
    so a run started with other settings is redone rather than reported.
    """
    return bool(cfg.resume) and os.path.exists(marker) and stamp_matches(dir_path)


def report_config_change(out_dir):
    """Log how the current settings differ from the run already stored there."""
    old = read_stamp(out_dir)
    new = config_dict()
    if old is None:
        log('[config] no previous run found in this directory')
    else:
        diff = {k: (old.get(k), v) for k, v in new.items() if old.get(k) != v}
        if not diff:
            log('[config] unchanged since the previous run, finished steps are reused')
        else:
            log('[config] changed since the previous run, affected steps will retrain:')
            for k in sorted(diff):
                o, n = diff[k]
                log(f'  {k}: {o} -> {n}')
    write_stamp(out_dir)


def discover_basins():
    """List the basins found under INPUT_BASE.

    Each basin is one sub-directory containing a *_input.parquet file.
    Returns (basin id, directory, input file) tuples in sorted order.
    """
    out = []
    for d in sorted(os.listdir(INPUT_BASE)):
        full = os.path.join(INPUT_BASE, d)
        if not os.path.isdir(full):
            continue
        inp = sorted(glob.glob(os.path.join(full, '*_input.parquet')))
        if not inp:
            continue
        bid = os.path.basename(inp[0])[:-len('_input.parquet')]
        out.append((bid, full, inp[0]))
    return out


def load_obs_csv(path, segs):
    """Read the observation csv into a (month, segment) matrix.

    Only points inside the study period and matching a known segment are kept.
    Positions with no observation stay NaN.
    """
    df = pd.read_csv(path)
    qobs = np.full((T_ALL, len(segs)), np.nan, np.float32)
    if len(df) == 0:
        return qobs, 0
    df['date'] = to_month(pd.to_datetime(df['date'], errors='coerce'))
    df['Q_obs'] = pd.to_numeric(df['Q_obs'], errors='coerce')
    df = df.dropna(subset=['date', 'Q_obs'])
    df = df[(df['date'] >= DATES[0]) & (df['date'] <= DATES[-1])]
    if len(df) == 0:
        raise ValueError('no observation falls inside the study period')
    df['seg_id_nat'] = norm_seg_ids(df['seg_id_nat'].values)
    seg_norm = norm_seg_ids(np.asarray(segs))
    hit = set(df['seg_id_nat']) & set(seg_norm)
    if not hit:
        raise ValueError('no observation matches a known segment')
    df = df[df['seg_id_nat'].isin(hit)]
    p = (df.pivot_table(index='date', columns='seg_id_nat', values='Q_obs', aggfunc='mean')
           .reindex(index=DATES, columns=seg_norm))
    qobs = p.to_numpy(np.float32)
    return qobs, int(np.isfinite(qobs).sum())


def load_basin_raw(bid, d, inp_file):
    """Load everything one basin needs.

    Dynamic variables have shape (time, segment, feature) and static attributes
    have shape (segment, feature). They are kept apart because they are
    standardised over different axes. Also returns GloFAS, observations,
    drainage area and the row normalised adjacency matrix.
    """
    df = pd.read_parquet(inp_file)
    df[DATE_COL] = to_month(df[DATE_COL])
    df = df[(df[DATE_COL] >= DATES[0]) & (df[DATE_COL] <= DATES[-1])].copy()
    df[SEG_COL] = norm_seg_ids(df[SEG_COL].values)
    segs = np.array(sorted(df[SEG_COL].unique()), dtype=object)
    if len(segs) == 0:
        raise ValueError(f'{bid}: no data inside the study period')

    dyn = [v for v in DYN_VARS if v in df.columns]
    sta = [v for v in STATIC_VARS if v in df.columns]
    if GLOFAS_COL not in df.columns:
        raise ValueError(f'{bid}: missing GloFAS column {GLOFAS_COL}')
    if AREA_COL not in df.columns:
        raise ValueError(f'{bid}: missing area column {AREA_COL}')

    def piv(frame, var):
        p = frame.pivot_table(index=DATE_COL, columns=SEG_COL, values=var, aggfunc='mean')
        return p.reindex(index=DATES, columns=segs).to_numpy(np.float32)

    x = np.stack([piv(df, v) for v in dyn], axis=-1)
    qg = piv(df, GLOFAS_COL)
    static = df.groupby(SEG_COL)[sta].median().reindex(segs).to_numpy(np.float64)

    df[AREA_COL] = pd.to_numeric(df[AREA_COL], errors='coerce')
    area = df.groupby(SEG_COL)[AREA_COL].median().reindex(segs).to_numpy(np.float64)
    bad = ~np.isfinite(area) | (area <= 0)
    if bad.any():
        if 'basin_area' in df.columns:
            ba = df.groupby(SEG_COL)['basin_area'].median().reindex(segs).to_numpy(np.float64)
            area[bad] = ba[bad]
        bad2 = ~np.isfinite(area) | (area <= 0)
        if bad2.any():
            area[bad2] = np.nanmedian(area[~bad2]) if (~bad2).any() else 1.0

    obs_path = os.path.join(d, 'Q_observations.csv')
    qobs = np.full((T_ALL, len(segs)), np.nan, np.float32)
    if not os.path.exists(obs_path):
        obs_src = 'missing'
    else:
        try:
            qobs, n_pts = load_obs_csv(obs_path, segs)
            obs_src = 'obs' if n_pts > 0 else 'empty'
        except Exception as e:
            obs_src = f'failed: {e}'

    try:
        A = prep_adj_matrix(os.path.join(d, DIST_FILE), dist_type=DIST_KEY,
                            dist_idx_name=DIST_NAMES, segs=segs)
    except (KeyError, ValueError) as e:
        raise ValueError(f'{bid}: {e}')
    A = A.astype(np.float32)

    return dict(bid=bid, segs=segs.astype(str), dyn_vars=np.array(dyn), static_vars=np.array(sta),
                x=x, static=static, qg=qg, qobs=qobs, area=area,
                A=A, obs_src=np.array(obs_src), adj_cfg=np.array(adj_fingerprint()),
                data_cfg=np.array(data_fingerprint(d, inp_file)))


def load_basin(bid, d, inp_file, cache_dir):
    """Load a basin through its npz cache.

    Parsing the parquet files and building the adjacency matrix is slow, so the
    result is cached. The cache is rebuilt when data_fingerprint does not match,
    which covers the variable lists, the study period, the adjacency, and the size
    and modification time of the three source files of this basin. Files are
    written to a temporary name and then renamed so that a concurrent process
    never reads a half written file.
    """
    cf = os.path.join(cache_dir, f'{bid}.npz')
    r = None
    if os.path.exists(cf):
        try:
            z = np.load(cf, allow_pickle=True)
            r = {k: z[k] for k in z.files}
            z.close()
            got = str(r['data_cfg']) if 'data_cfg' in r else 'unknown'
            if got != data_fingerprint(d, inp_file):
                r = None
        except Exception:
            r = None
    if r is None:
        r = load_basin_raw(bid, d, inp_file)
        tmp = cf[:-4] + f'.tmp{os.getpid()}.npz'
        np.savez_compressed(tmp, **r)
        os.replace(tmp, cf)
    r['bid'] = str(r['bid'])
    r['segs'] = r['segs'].astype(str)
    r['obs_src'] = str(r['obs_src']) if 'obs_src' in r else 'unknown'
    r['dyn_vars'] = list(r['dyn_vars'])
    r['static_vars'] = list(r['static_vars'])
    r['area'] = np.asarray(r['area'], np.float64)
    return r


class Pool:
    """Container for all basins. Attributes are filled in by main."""
    pass


def align_vars(raws):
    """Keep the variables present in every basin and reorder each basin to match."""
    dyn = [v for v in DYN_VARS if all(v in r['dyn_vars'] for r in raws)]
    sta = [v for v in STATIC_VARS if all(v in r['static_vars'] for r in raws)]
    for r in raws:
        r['x'] = r['x'][..., [r['dyn_vars'].index(v) for v in dyn]]
        r['static'] = r['static'][:, [r['static_vars'].index(v) for v in sta]]
    return dyn, sta


def fit_xs_stats(pool, basin_idx):
    """Compute standardisation statistics for the model inputs.

    Dynamic variables are flattened over time and segment before pooling.
    Static attributes are pooled over segments only, and the ones listed in
    LOG_STATIC are logged first.
    """
    Fd = len(pool.dyn_vars)
    s = np.zeros(Fd)
    ss = np.zeros(Fd)
    n = np.zeros(Fd)
    for bi in basin_idx:
        xr = pool.basins[bi]['x_raw'].reshape(-1, Fd).astype(np.float64)
        m = np.isfinite(xr)
        s += np.where(m, xr, 0.0).sum(0)
        ss += np.where(m, xr ** 2, 0.0).sum(0)
        n += m.sum(0)
    x_mean = s / np.maximum(n, 1)
    x_std = np.sqrt(np.maximum(ss / np.maximum(n, 1) - x_mean ** 2, 0))
    x_std[~np.isfinite(x_std) | (x_std == 0)] = 1.0
    x_mean[~np.isfinite(x_mean)] = 0.0

    S_all = np.concatenate([pool.basins[bi]['static_raw'] for bi in basin_idx], 0).astype(np.float64)
    for j, v in enumerate(pool.static_vars):
        if v in LOG_STATIC:
            S_all[:, j] = np.log(np.clip(S_all[:, j], 1e-6, None))
    s_mean = np.nanmean(S_all, 0)
    s_std = np.nanstd(S_all, 0)
    s_mean[~np.isfinite(s_mean)] = 0.0
    s_std[~np.isfinite(s_std) | (s_std == 0)] = 1.0
    return x_mean, x_std, s_mean, s_std


def apply_xs(pool, x_mean, x_std, s_mean, s_std):
    """Apply the standardisation and store the result as b['X'] and b['S'].

    Missing values are replaced by zero after standardisation.
    """
    for b in pool.basins:
        X = (b['x_raw'].astype(np.float64) - x_mean) / x_std
        X[~np.isfinite(X)] = 0.0
        b['X'] = X.astype(np.float32)
        S = b['static_raw'].astype(np.float64).copy()
        for j, v in enumerate(pool.static_vars):
            if v in LOG_STATIC:
                S[:, j] = np.log(np.clip(S[:, j], 1e-6, None))
        S = (S - s_mean) / s_std
        S[~np.isfinite(S)] = 0.0
        b['S'] = S.astype(np.float32)


def prep_spec(pool):
    """Convert discharge in m3/s to specific discharge in mm/day."""
    for b in pool.basins:
        b['qg_s'] = b['qg'] * Q2MM / b['area'][None, :]
        b['qo_s'] = b['qobs'] * Q2MM / b['area'][None, :]


def fit_y_transform(pool, S):
    """Compute the log offset and standardisation for the target.

    Uses pretraining samples only, so no observation influences the scaling.
    The offset is a small fraction of the mean positive specific discharge,
    which keeps log(0) finite.
    """
    eps_pos = [float(np.mean(b['qg_s'][np.isfinite(b['qg_s']) & (b['qg_s'] > 0)]))
               for b in pool.basins if (np.isfinite(b['qg_s']) & (b['qg_s'] > 0)).any()]
    eps = float(max(LOG_EPS_FRAC * np.mean(eps_pos), 1e-8)) if eps_pos else 1e-3

    s = ss = 0.0
    n = 0
    for (bi, w) in S['pre_trn']:
        idx = pool.starts[w] + np.arange(SEQ_LEN)
        v = np.log(pool.basins[bi]['qg_s'][idx] + eps).ravel()
        m = np.isfinite(v)
        s += float(v[m].sum())
        ss += float((v[m] ** 2).sum())
        n += int(m.sum())
    y_mean = s / max(n, 1)
    y_std = math.sqrt(max(ss / max(n, 1) - y_mean ** 2, 0)) or 1.0
    for b in pool.basins:
        b['eps'] = eps
        b['y_mean'] = y_mean
        b['y_std'] = y_std


def setup_targets(pool):
    """Build the standardised target matrices.

    Ypre holds the GloFAS target and is available for every month. Yobs holds
    the observation target and is masked to NaN everywhere except on gauged
    basins, which is what keeps holdout observations out of the loss.
    """
    for b in pool.basins:
        eps = b['eps']
        tg = np.where(np.isfinite(b['qg_s']), np.log(b['qg_s'] + eps), np.nan)
        to = np.where(np.isfinite(b['qo_s']), np.log(b['qo_s'] + eps), np.nan)
        Ypre = ((tg - b['y_mean']) / b['y_std']).astype(np.float32)
        Yobs = ((to - b['y_mean']) / b['y_std']).astype(np.float32)
        if b.get('group', 'ungauged') != 'gauged':
            Yobs = np.full_like(Yobs, np.nan)
        b.update(Ypre=Ypre, Ypre_f=np.nan_to_num(Ypre, nan=0.0), Yobs=Yobs)


def make_windows(pool):
    """Build the sliding window index.

    keep is how many months of each window are scored, which avoids counting
    the same month twice when consecutive windows overlap.
    """
    stride = max(1, int(round(SEQ_LEN * STRIDE_RATIO)))
    pool.starts = np.arange(0, T_ALL - SEQ_LEN + 1, stride)
    pool.stride = stride
    pool.keep = max(1, min(SEQ_LEN, int(round(SEQ_LEN * STRIDE_RATIO))))


def annotate_windows(pool):
    """Mark which windows can be used for pretraining, fine-tuning and scoring.

    has_glo_win and has_obs_win decide which windows enter each sample set;
    x_ok_win decides which windows are predicted; obs_cnt_win is used to weight
    basins by observation count in the fine-tuning loss.
    """
    win_idx = pool.starts[:, None] + np.arange(SEQ_LEN)[None, :]
    for b in pool.basins:
        n_x = np.isfinite(b['x_raw']).sum(axis=2)[win_idx].sum(axis=(1, 2))
        n_g = np.isfinite(b['qg'])[win_idx].sum(axis=(1, 2))
        n_o = np.isfinite(b['qobs'])[win_idx].sum(axis=(1, 2))
        b['x_ok_win'] = n_x >= 1
        b['has_glo_win'] = n_g >= 1
        b['has_obs_win'] = n_o >= 1
        b['obs_cnt_win'] = n_o.astype(np.int32)


def write_partition_info(pool, out_dir):
    """Record the global train / validation / test time split for reference."""
    nw = len(pool.starts)
    gap = max(1, int(math.ceil(SEQ_LEN / pool.stride)))
    g1 = int(round(nw * (1.0 - VAL_FRAC - TEST_FRAC)))
    g2 = int(round(nw * (1.0 - TEST_FRAC)))
    parts = dict(train=np.arange(0, max(1, g1 - gap)),
                 val=np.arange(g1, max(g1 + 1, g2 - gap)),
                 test=np.arange(g2, nw))
    info = {}
    for k, a in parts.items():
        i0 = pool.starts[a[0]]
        i1 = pool.starts[a[-1]] + SEQ_LEN
        info[k] = dict(n_win=int(len(a)), date_start=str(DATES[i0].date()),
                       date_end=str(DATES[min(i1, T_ALL) - 1].date()))
    json.dump(dict(gap_win=int(gap), partitions=info, adj_cfg=adj_fingerprint()),
              open(os.path.join(out_dir, 'partitions.json'), 'w'), indent=1)


def split_obs_windows(ws, gapw):
    """Split one basin's observed windows into train / validation / test by time.

    A gap of gapw windows is dropped between the sets so that neighbouring
    windows do not share months.
    """
    ws = [int(w) for w in ws]
    n = len(ws)
    if n == 0:
        return [], [], []
    if n <= 2:
        return ws, [], []
    i1 = max(1, min(n - 2, int(round(n * (1.0 - VAL_FRAC - TEST_FRAC)))))
    i2 = max(i1 + 1, min(n - 1, int(round(n * (1.0 - TEST_FRAC)))))
    tr, va, te = ws[:i1], ws[i1:i2], ws[i2:]
    if gapw > 0 and n >= 6:
        if len(tr) > gapw:
            tr = tr[:-gapw]
        if len(te) > gapw:
            te = te[gapw:]
    if not tr:
        tr = ws[:1]
    return tr, va, te


def make_folds(pool):
    """One fold per gauged basin, numbered by sorted basin id."""
    gauged = sorted(b['bid'] for b in pool.basins if b['n_obs'] > 0)
    if not gauged:
        raise SystemExit('no gauged basin, cannot run leave-one-out')
    return [(i + 1, {bid}) for i, bid in enumerate(gauged)]


def assign_groups(pool, test_ids):
    """Tag each basin as ungauged, holdout or gauged for the current fold."""
    for b in pool.basins:
        if b['n_obs'] == 0:
            b['group'] = 'ungauged'
        elif b['bid'] in test_ids:
            b['group'] = 'holdout'
        else:
            b['group'] = 'gauged'


def build_samples(pool):
    """Build the four sample sets for the current grouping.

    pre_trn uses GloFAS windows from every basin and applies no observation
    filter. Fine-tuning and scoring sets come from gauged basins only, while
    holdout basins are collected separately.
    """
    nw = len(pool.starts)
    gapw = max(1, int(math.ceil(SEQ_LEN / pool.stride)))
    S = dict(pre_trn=[], ft_trn=[], val=[], test=[], ho_all=[])
    for bi, b in enumerate(pool.basins):
        S['pre_trn'] += [(bi, int(w)) for w in range(nw) if b['has_glo_win'][w]]
        if b['group'] == 'ungauged':
            continue
        if b['group'] == 'holdout':
            S['ho_all'] += [(bi, int(w)) for w in range(nw) if b['has_obs_win'][w]]
            continue
        ws = [int(w) for w in range(nw) if b['has_obs_win'][w]]
        tr, va, te = split_obs_windows(ws, gapw)
        S['ft_trn'] += [(bi, w) for w in tr]
        S['val'] += [(bi, w) for w in va]
        S['test'] += [(bi, w) for w in te]
    return S


class RGCN(nn.Module):
    """Graph convolutional recurrent network.

    At every time step the upstream hidden states are aggregated through A and
    added to the cell state before the usual LSTM gating. A is row normalised,
    so the aggregate is a weighted mean of the upstream states and its
    magnitude does not grow with the number of upstream segments.
    """

    def __init__(self, input_dim, hidden_dim, dropout=0.2, recur_dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_dim
        self.weight_ih = nn.Parameter(torch.Tensor(input_dim, hidden_dim * 4))
        self.weight_hh = nn.Parameter(torch.Tensor(hidden_dim, hidden_dim * 4))
        self.bias = nn.Parameter(torch.Tensor(hidden_dim * 4))
        self.weight_q = nn.Parameter(torch.Tensor(hidden_dim, hidden_dim))
        self.bias_q = nn.Parameter(torch.Tensor(hidden_dim))
        self.h0 = nn.Parameter(torch.zeros(1, hidden_dim))
        self.c0 = nn.Parameter(torch.zeros(1, hidden_dim))
        self.drop = nn.Dropout(dropout)
        self.recur_drop = nn.Dropout(recur_dropout)
        self.out_dense = nn.Linear(hidden_dim, 1)
        for name, p in self.named_parameters():
            if name in ('h0', 'c0'):
                nn.init.zeros_(p.data)
            elif p.data.ndim >= 2:
                nn.init.xavier_uniform_(p.data)
            else:
                nn.init.zeros_(p.data)

    def forward(self, x, A):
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
            q_t = torch.tanh(h @ self.weight_q + self.bias_q)
            Aq = torch.matmul(A, q_t.view(B, N, HS)).reshape(B * N, HS)
            c = f_t * (c + Aq) + i_t * self.recur_drop(g_t)
            h = o_t * torch.tanh(c)
            seq.append(h)
        return self.out_dense(torch.stack(seq, 1)).view(B, N, T, 1)


def make_model(in_dim, device):
    return RGCN(in_dim, HIDDEN, DROPOUT, RECUR_DROPOUT).to(device)


def make_batches(pool, samples, rng, shuffle):
    """Group samples by basin and cut them into batches.

    A batch never mixes basins, because each basin has its own adjacency
    matrix. The batch size is capped so the node count stays under MAX_NODES.
    """
    by_b = defaultdict(list)
    for bi, w in samples:
        by_b[bi].append(w)
    batches = []
    for bi in sorted(by_b):
        ws = np.asarray(by_b[bi])
        if shuffle:
            rng.shuffle(ws)
        bw = max(1, min(BATCH_WINDOWS, MAX_NODES // max(1, pool.basins[bi]['N'])))
        for i in range(0, len(ws), bw):
            batches.append((bi, ws[i:i + bw]))
    if shuffle:
        rng.shuffle(batches)
    return batches


def get_xy(b, ws, pool, ykey=None):
    """Fetch the inputs and targets for a batch of windows.

    Dynamic variables and static attributes are concatenated along the feature
    axis, with the static block repeated over time. Output shape is
    (batch, segment, time, 1).
    """
    idx = pool.starts[ws][:, None] + np.arange(SEQ_LEN)[None, :]
    x = b['X'][idx]
    Bn, _, N, _ = x.shape
    x = np.concatenate([x, np.broadcast_to(b['S'][None, None],
                                           (Bn, SEQ_LEN, N, b['S'].shape[1]))], -1)
    x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1, 3)))
    y = None
    if ykey is not None:
        y = torch.from_numpy(np.ascontiguousarray(b[ykey][idx].transpose(0, 2, 1)[..., None]))
    return x, y


def input_dim(pool):
    return len(pool.dyn_vars) + len(pool.static_vars)


def run_train(model, pool, trn_s, val_s, ykey, epochs, lr, patience, wfile, logfile, tag, seed,
              replay_s=None):
    """Train one model and return the best validation loss.

    Pretraining regresses GloFAS. Fine-tuning regresses the observations with a
    fixed proportion of GloFAS replay batches mixed in, and adds an L2-SP
    penalty on the body parameters. Validation drives early stopping and
    selects the saved weights.
    """
    is_ft = (ykey != 'Ypre')
    opt = make_optimizer(model, lr, is_ft, 'out_dense', BODY_LR_MULT)
    rng = np.random.RandomState(seed)
    has_val = len(val_s) > 0
    if os.path.exists(wfile):
        os.remove(wfile)

    wb = None
    if is_ft:
        cnt = defaultdict(int)
        for bi, w in trn_s:
            cnt[bi] += int(pool.basins[bi]['obs_cnt_win'][w])
        wb = {bi: 1.0 / math.sqrt(max(n, 1)) for bi, n in cnt.items()}
        mu = float(np.mean(list(wb.values()))) if wb else 1.0
        wb = {k: v / mu for k, v in wb.items()}

    anchor = []
    if is_ft:
        anchor = [(p, p.detach().clone()) for n, p in model.named_parameters()
                  if p.requires_grad and not n.startswith('out_dense')]

    use_replay = bool(is_ft and replay_s)
    dev = next(model.parameters()).device

    best, wait, hist = float('inf'), 0, []
    for ep in range(epochs):
        model.train()
        tl = []
        main_batches = make_batches(pool, trn_s, rng, shuffle=True)
        schedule = [('obs' if is_ft else 'pre', bi, ws) for bi, ws in main_batches]
        if use_replay:
            n_rp = max(1, int(round(REPLAY_FRAC * len(main_batches))))
            rp = make_batches(pool, replay_s, rng, shuffle=True)[:n_rp]
            schedule += [('replay', bi, ws) for bi, ws in rp]
        rng.shuffle(schedule)

        for kind, bi, ws in schedule:
            b = pool.basins[bi]
            ykey_b = 'Yobs' if kind == 'obs' else 'Ypre'
            x, y = get_xy(b, ws, pool, ykey_b)
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            out = model(x, b['A_t'])
            loss = masked_huber(y, out, HUBER_DELTA)
            if kind == 'obs' and wb is not None:
                loss = loss * wb.get(bi, 1.0)
            if not torch.isfinite(loss) or loss.item() <= 0:
                continue
            tl.append(loss.item())
            if anchor:
                loss = loss + LAMBDA_L2SP * sum(((p - a) ** 2).sum() for p, a in anchor)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        trn_loss = float(np.mean(tl)) if tl else np.nan

        val_loss = np.nan
        if has_val:
            model.eval()
            sse = 0.0
            cnt = 0
            with torch.no_grad():
                for bi, ws in make_batches(pool, val_s, None, shuffle=False):
                    b = pool.basins[bi]
                    x, y = get_xy(b, ws, pool, ykey)
                    x, y = x.to(dev), y.to(dev)
                    out = model(x, b['A_t'])
                    m = ~torch.isnan(y)
                    sse += float(((out[m] - y[m]) ** 2).sum())
                    cnt += int(m.sum())
            val_loss = math.sqrt(sse / cnt) if cnt else np.nan
            if np.isfinite(val_loss) and val_loss < best:
                torch.save(model.state_dict(), wfile)
                best, wait = val_loss, 0
            else:
                wait += 1
        hist.append(dict(epoch=ep, trn_loss=trn_loss, val_loss=val_loss))
        log(f'  [{tag}] epoch {ep + 1:3d}  trn={trn_loss:.4f}  val={val_loss:.4f}')
        if has_val and wait > patience:
            break
    if logfile:
        pd.DataFrame(hist).to_csv(logfile, index=False)
    if not has_val or not os.path.exists(wfile):
        torch.save(model.state_dict(), wfile)
    return best


def pretrain_models(pool, S, wdir, device, in_dim, resume, readonly=False):
    """Pretrain the shared model on GloFAS, without touching any observation.

    The weights are reused only when the metadata of the pretraining stage
    matches: that covers the model shape, the target scaling, the sample set and
    every pretraining hyperparameter, but not the fine-tuning ones, because a
    change there does not invalidate the pretrained weights. In readonly mode
    the source directory is never written to, and a mismatch raises instead of
    silently retraining.
    """
    os.makedirs(wdir, exist_ok=True)
    b0 = pool.basins[0]
    meta = dict(adj=adj_fingerprint(),
                y_stat=[round(float(b0['y_mean']), 6), round(float(b0['y_std']), 6),
                        round(float(b0['eps']), 9)],
                n_basins=len(pool.basins), n_pre=len(S['pre_trn']), seq_len=SEQ_LEN,
                stride_ratio=STRIDE_RATIO, batch_windows=BATCH_WINDOWS,
                max_nodes=MAX_NODES, val_frac=VAL_FRAC, test_frac=TEST_FRAC,
                log_eps_frac=LOG_EPS_FRAC, q2mm=Q2MM, grad_clip=GRAD_CLIP,
                dropout=DROPOUT, recur_dropout=RECUR_DROPOUT,
                dyn_vars=list(pool.dyn_vars), static_vars=list(pool.static_vars),
                hidden=HIDDEN, in_dim=int(in_dim), pt_epochs=PT_EPOCHS, pt_lr=PT_LR,
                patience=PATIENCE, seed=SEED)
    mf = os.path.join(wdir, 'pretrain_meta.json')
    old = json.load(open(mf)) if os.path.exists(mf) else None
    path = os.path.join(wdir, 'pretrained.pth')
    if (resume or readonly) and os.path.exists(path) and old == meta:
        return path
    if readonly:
        diff = {k: ((old or {}).get(k), v) for k, v in meta.items() if (old or {}).get(k) != v}
        raise SystemExit(f'{path} missing or config mismatch, refusing to overwrite: {diff}')
    if old is not None and os.path.exists(path):
        diff = sorted(k for k, v in meta.items() if old.get(k) != v)
        why = ', '.join(diff) if diff else 'metadata layout changed'
        log(f'  [pretrain] cached weights invalid ({why}), retraining')
    set_seed(SEED)
    m = make_model(in_dim, device)
    log(f'  [pretrain] epochs={PT_EPOCHS} windows={len(S["pre_trn"])}')
    run_train(m, pool, S['pre_trn'], S['val'], 'Ypre', PT_EPOCHS, PT_LR, PATIENCE,
              path, os.path.join(wdir, 'pretrain_log.csv'), 'pre', SEED)
    del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not readonly:
        json.dump(meta, open(mf, 'w'), indent=1)
    return path


def replay_pool(S):
    """Replay uses the pretraining windows, so both stages see the same basins."""
    return list(S['pre_trn'])


def finetune_model(pool, S, pt_path, wdir, device, in_dim, seed, replay_s):
    """Fine-tune from the pretrained weights and return both models.

    The pretrained copy is kept so that predictions can be compared against the
    model before fine-tuning.
    """
    set_seed(seed)
    m = make_model(in_dim, device)
    m.load_state_dict(torch.load(pt_path, map_location=device))
    model_pt = copy.deepcopy(m).eval()
    ft_w = os.path.join(wdir, 'finetuned.pth')
    log(f'  [finetune] epochs={FT_EPOCHS} windows={len(S["ft_trn"])}')
    run_train(m, pool, S['ft_trn'], S['val'], 'Yobs', FT_EPOCHS, FT_LR, PATIENCE,
              ft_w, os.path.join(wdir, 'finetune_log.csv'), 'ft', seed, replay_s=replay_s)
    m.load_state_dict(torch.load(ft_w, map_location=device))
    return m.eval(), model_pt


def predict_basin(model_ft, model_pt, pool, bi, device):
    """Predict every segment and month of one basin.

    Outputs are mapped back to discharge in m3/s. Columns are the basin id,
    segment id, date, the fine-tuned prediction, the pretrained prediction,
    the observation and GloFAS.
    """
    b = pool.basins[bi]
    K = pool.keep
    ws = [int(w) for w in range(len(pool.starts)) if b['x_ok_win'][w]]
    cols = ['basin', 'seg_id_nat', 'date', 'Q_pred', 'Q_pred_pt', 'Q_obs', 'Q_glo']
    if not ws:
        return pd.DataFrame(columns=cols)

    def inv(o):
        z = o * b['y_std'] + b['y_mean']
        q = np.clip(np.exp(np.clip(z, -50, 50)) - b['eps'], 0.0, None)
        return q * b['area'][None, :, None] / Q2MM

    frames = []
    with torch.no_grad():
        for _, wsb in make_batches(pool, [(bi, w) for w in ws], None, shuffle=False):
            x, _ = get_xy(b, wsb, pool)
            x = x.to(device)
            model_ft.eval()
            model_pt.eval()
            pf = inv(model_ft(x, b['A_t'])[..., 0].cpu().numpy()[:, :, -K:])
            pp = inv(model_pt(x, b['A_t'])[..., 0].cpu().numpy()[:, :, -K:])
            idx = pool.starts[wsb][:, None] + np.arange(SEQ_LEN - K, SEQ_LEN)[None, :]
            obs = b['qobs'][idx].transpose(0, 2, 1)
            glo = b['qg'][idx].transpose(0, 2, 1)
            Bn, N, _ = pf.shape
            frames.append(pd.DataFrame({
                'basin': b['bid'],
                'seg_id_nat': np.broadcast_to(b['segs'][None, :, None], (Bn, N, K)).reshape(-1),
                'date': np.broadcast_to(DATES.values[idx][:, None, :], (Bn, N, K)).reshape(-1),
                'Q_pred': pf.reshape(-1).astype(np.float32),
                'Q_pred_pt': pp.reshape(-1).astype(np.float32),
                'Q_obs': obs.reshape(-1).astype(np.float32),
                'Q_glo': glo.reshape(-1).astype(np.float32)}))
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(['seg_id_nat', 'date']).sort_values(['seg_id_nat', 'date'])
    return df.reset_index(drop=True)


def basin_metrics(df, min_n):
    """Score one basin over all of its observed segments and months.

    The three models are scored on the same set of points so that the
    differences are comparable.
    """
    m = (np.isfinite(df['Q_obs']) & np.isfinite(df['Q_pred'])
         & np.isfinite(df['Q_pred_pt']) & np.isfinite(df['Q_glo']))
    d = df[m]
    o = d['Q_obs'].values
    row = dict(n_sites=int(d['seg_id_nat'].nunique()), n_obs=int(len(d)))
    for tag, col in (('', 'Q_pred'), ('_pt', 'Q_pred_pt'), ('_glo', 'Q_glo')):
        nse, kge, r, a, be, _ = metric_set(o, d[col].values, min_n)
        row.update({f'NSE{tag}': float(nse), f'KGE{tag}': float(kge), f'r{tag}': float(r),
                    f'alpha{tag}': float(a), f'beta{tag}': float(be)})
    row['dNSE'] = row['NSE'] - row['NSE_glo']
    row['dKGE'] = row['KGE'] - row['KGE_glo']
    row['dNSE_ft_pt'] = row['NSE'] - row['NSE_pt']
    return row


def split_labels(pool, S):
    """Map the window split onto months, labelling anything uncovered as gap."""
    labs = {}
    for key, name in (('test', 'test'), ('val', 'val'), ('ft_trn', 'train')):
        for bi, w in S[key]:
            if bi not in labs:
                labs[bi] = np.full(T_ALL, 'gap', dtype=object)
            s0 = int(pool.starts[w])
            labs[bi][s0:s0 + SEQ_LEN] = name
    return labs


def final_split_metrics(df, lab, min_n):
    """Score the train, validation, test and full series separately."""
    if lab is None:
        lab = np.full(T_ALL, 'gap', dtype=object)
    idx = DATES.get_indexer(pd.DatetimeIndex(df['date']))
    df = df.assign(split=np.where(idx >= 0, lab[np.clip(idx, 0, None)], 'gap'))
    rows = []
    for sp in ('train', 'val', 'test', 'all'):
        d = df if sp == 'all' else df[df['split'] == sp]
        rows.append(dict(split=sp, **basin_metrics(d, min_n)))
    return df, rows


def pred_dir(out_dir):
    """Single directory holding one prediction file per basin.

    Gauged basins are written by Part 3 from their dedicated model and ungauged
    basins by Part 2 from the shared model, so every basin appears exactly once.
    """
    d = os.path.join(out_dir, 'predictions')
    os.makedirs(d, exist_ok=True)
    return d


def write_metrics_wide(rows, path):
    """Write a per-basin table with one column block per data split.

    The long table has one row per basin and split, which is convenient to
    append but hard to read. This pivots it so each basin occupies one row and
    every metric carries a _train, _val, _test and _all suffix.
    """
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return
    cols = ['n_obs', 'NSE', 'KGE', 'r', 'alpha', 'beta',
            'NSE_pt', 'KGE_pt', 'alpha_pt', 'beta_pt',
            'NSE_glo', 'KGE_glo', 'alpha_glo', 'beta_glo']
    cols = [c for c in cols if c in df.columns]
    w = df.pivot(index='basin', columns='split', values=cols)
    w.columns = [f'{a}_{b}' for a, b in w.columns]
    order = []
    for c in cols:
        for sp in ('train', 'val', 'test', 'all'):
            k = f'{c}_{sp}'
            if k in w.columns:
                order.append(k)
    w[order].to_csv(path)


def run_loo(pool, cfg, folds, shared_pt, out_dir, device, in_dim):
    """Part 1: leave-one-basin-out cross validation.

    Each fold withholds one gauged basin, fine-tunes on the remaining gauged
    basins, then scores the holdout against the fine-tuned model, the
    pretrained model and GloFAS. No observation from the holdout basin is used
    at any stage.
    """
    bi_of = {b['bid']: i for i, b in enumerate(pool.basins)}
    for fi, test_ids in folds:
        fdir = os.path.join(out_dir, f'fold{fi}')
        os.makedirs(fdir, exist_ok=True)
        done_f = os.path.join(fdir, 'fold_metrics.json')
        if cached(cfg, fdir, done_f):
            log(f'[Part 1 fold {fi}] cached and unchanged, skipped')
            continue
        if cfg.resume and os.path.exists(done_f):
            log(f'[Part 1 fold {fi}] cached with a different config, retraining')
        log('')
        log(f'[Part 1 fold {fi}] holdout {sorted(test_ids)}')

        assign_groups(pool, test_ids)
        S = build_samples(pool)
        fit_y_transform(pool, S)
        setup_targets(pool)
        if not S['ft_trn']:
            log('  no fine-tuning sample, skipped')
            continue

        replay_s = replay_pool(S)
        pt_path = shared_pt if shared_pt else pretrain_models(
            pool, S, fdir, device, in_dim, cfg.resume)
        model_ft, model_pt = finetune_model(pool, S, pt_path, fdir, device, in_dim,
                                            SEED + fi, replay_s)

        rows = []
        for bid in sorted(test_ids):
            bi = bi_of[bid]
            df = predict_basin(model_ft, model_pt, pool, bi, device)
            if len(df):
                pdir = os.path.join(fdir, 'preds_holdout')
                os.makedirs(pdir, exist_ok=True)
                df.to_parquet(os.path.join(pdir, f'{bid}.parquet'), index=False)
            row = dict(fold=int(fi), basin=bid, n_seg=int(pool.basins[bi]['N']),
                       **basin_metrics(df, EVAL_MIN_N))
            rows.append(row)
            log(f'  {bid} sites={row["n_sites"]} n={row["n_obs"]} '
                f'ft NSE={row["NSE"]:6.3f} KGE={row["KGE"]:6.3f} '
                f'pt NSE={row["NSE_pt"]:6.3f} glo NSE={row["NSE_glo"]:6.3f} '
                f'dNSE={row["dNSE"]:+.3f}')
            del df
            gc.collect()
        json.dump(rows, open(done_f, 'w'), indent=1)
        write_stamp(fdir)

        del model_ft, model_pt, S
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summarize(collect_fold_rows(out_dir), out_dir)


def run_final(pool, cfg, shared_pt, out_dir, device, in_dim):
    """Part 2: the shared final model.

    All gauged basins are fine-tuned together into one model. It is scored on a
    time based split of the gauged basins and then used to predict every
    ungauged basin.
    """
    fdir = os.path.join(out_dir, 'final')
    os.makedirs(fdir, exist_ok=True)
    done_f = os.path.join(fdir, 'final_done.json')
    if cached(cfg, fdir, done_f):
        log('[Part 2 shared model] cached and unchanged, reused')
        summarize_final(fdir)
        return
    if cfg.resume and os.path.exists(done_f):
        log('[Part 2 shared model] cached with a different config, retraining')
    t0 = time.time()
    log('')
    log('[Part 2 shared model]')

    assign_groups(pool, set())
    S = build_samples(pool)
    fit_y_transform(pool, S)
    setup_targets(pool)
    gauged = [bi for bi, b in enumerate(pool.basins) if b['group'] == 'gauged']
    ungauged = [bi for bi, b in enumerate(pool.basins) if b['group'] == 'ungauged']
    log(f'  gauged={len(gauged)} ungauged={len(ungauged)}')

    pt_path = shared_pt or pretrain_models(pool, S, os.path.join(fdir, 'pretrain'),
                                          device, in_dim, cfg.resume)
    replay_s = replay_pool(S)
    model_ft, model_pt = finetune_model(pool, S, pt_path, fdir, device, in_dim,
                                        SEED + 500, replay_s)

    labs = split_labels(pool, S)
    rows = []
    for bi in gauged:
        b = pool.basins[bi]
        df = predict_basin(model_ft, model_pt, pool, bi, device)
        df, rr = final_split_metrics(df, labs.get(bi), EVAL_MIN_N)
        for r in rr:
            rows.append(dict(basin=b['bid'], n_seg=int(b['N']), **r))
        del df
        gc.collect()
    pd.DataFrame(rows).to_csv(os.path.join(fdir, 'final_metrics_by_basin.csv'), index=False)
    write_metrics_wide(rows, os.path.join(fdir, 'final_metrics_wide.csv'))

    pdir = pred_dir(out_dir)
    idx_rows = []
    log(f'  ungauged basins to predict: {len(ungauged)}')
    for bi in ungauged:
        b = pool.basins[bi]
        df = predict_basin(model_ft, model_pt, pool, bi, device)
        df = df.drop(columns=['Q_obs'])
        df.to_parquet(os.path.join(pdir, f'{b["bid"]}.parquet'), index=False)
        idx_rows.append(dict(basin=b['bid'], n_seg=int(b['N']), obs_src=b['obs_src'],
                             n_rows=len(df),
                             date_start=str(df['date'].min()) if len(df) else '',
                             date_end=str(df['date'].max()) if len(df) else ''))
        del df
        gc.collect()
    pd.DataFrame(idx_rows).to_csv(os.path.join(fdir, 'ungauged_preds_index.csv'), index=False)

    json.dump(dict(n_gauged=len(gauged), n_ungauged=len(ungauged),
                   minutes=round((time.time() - t0) / 60, 1)), open(done_f, 'w'), indent=1)
    write_stamp(fdir)
    del model_ft, model_pt, S
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    summarize_final(fdir)


def run_local(pool, cfg, shared_pt, out_dir, device, in_dim):
    """Part 3: one dedicated model per gauged basin.

    Each basin starts from the shared pretrained weights and is fine-tuned on
    its own observations only, split by time. This is the main result but it
    uses the basin's own observations, so it is a local reference and not an
    estimate for ungauged basins. The train, validation and test predictions
    are written out separately for every basin.
    """
    fdir = os.path.join(out_dir, 'local')
    os.makedirs(fdir, exist_ok=True)
    done_f = os.path.join(fdir, 'local_done.json')
    if cached(cfg, fdir, done_f):
        log('[Part 3 per-basin models] cached and unchanged, reused')
        summarize_local(fdir)
        return
    if cfg.resume and os.path.exists(done_f):
        log('[Part 3 per-basin models] cached with a different config, retraining')
    t0 = time.time()
    log('')
    log('[Part 3 per-basin models]')

    assign_groups(pool, set())
    S = build_samples(pool)
    fit_y_transform(pool, S)
    setup_targets(pool)
    gauged = [bi for bi, b in enumerate(pool.basins) if b['group'] == 'gauged']
    nw = len(pool.starts)
    gapw = max(1, int(math.ceil(SEQ_LEN / pool.stride)))
    log(f'  basins={len(gauged)}')

    pt_path = shared_pt or pretrain_models(pool, S, os.path.join(fdir, 'pretrain'),
                                          device, in_dim, cfg.resume)
    replay_s = replay_pool(S)

    pdir = pred_dir(out_dir)
    rows = []
    for k, bi in enumerate(gauged):
        b = pool.basins[bi]
        bdir = os.path.join(fdir, b['bid'])
        os.makedirs(bdir, exist_ok=True)
        done_b = os.path.join(bdir, 'local_metrics.json')
        if cached(cfg, bdir, done_b):
            rows += json.load(open(done_b))
            continue

        ws = [int(w) for w in range(nw) if b['has_obs_win'][w]]
        tr, va, te = split_obs_windows(ws, gapw)
        if not tr:
            continue
        log(f'  basin {b["bid"]} windows train/val/test={len(tr)}/{len(va)}/{len(te)}')
        S_b = dict(pre_trn=[], ft_trn=[(bi, w) for w in tr],
                   val=[(bi, w) for w in va], test=[(bi, w) for w in te], ho_all=[])

        model_ft, model_pt = finetune_model(pool, S_b, pt_path, bdir, device, in_dim,
                                            SEED + 9000 + k, replay_s)
        df = predict_basin(model_ft, model_pt, pool, bi, device)
        labs = split_labels(pool, S_b)
        df, rr = final_split_metrics(df, labs.get(bi), EVAL_MIN_N)
        if len(df):
            df.to_parquet(os.path.join(pdir, f'{b["bid"]}.parquet'), index=False)

        rows_b = [dict(basin=b['bid'], n_seg=int(b['N']), **r) for r in rr]
        json.dump(rows_b, open(done_b, 'w'), indent=1)
        write_stamp(bdir)
        rows += rows_b
        g = {r['split']: r for r in rr}
        log(f'    NSE train/val/test = {g["train"]["NSE"]:6.3f} / '
            f'{g["val"]["NSE"]:6.3f} / {g["test"]["NSE"]:6.3f}')
        del model_ft, model_pt, df
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not rows:
        return
    pd.DataFrame(rows).to_csv(os.path.join(fdir, 'local_metrics_by_basin.csv'), index=False)
    write_metrics_wide(rows, os.path.join(fdir, 'local_metrics_wide.csv'))
    json.dump(dict(n_basins=len(gauged), minutes=round((time.time() - t0) / 60, 1)),
              open(done_f, 'w'), indent=1)
    write_stamp(fdir)
    summarize_local(fdir)


def write_predictions_index(out_dir, pool):
    """Summarise the prediction files that were written.

    One row per basin, noting whether it came from the dedicated Part 3 model or
    the shared Part 2 model. The files themselves are written by those two
    steps, so this only reports what ended up in the directory.
    """
    pdir = pred_dir(out_dir)
    rows = []
    for b in pool.basins:
        f = os.path.join(pdir, f'{b["bid"]}.parquet')
        if not os.path.exists(f):
            continue
        df = pd.read_parquet(f, columns=['date'])
        rows.append(dict(basin=b['bid'],
                         source='local' if b['n_obs'] > 0 else 'shared',
                         n_seg=int(b['N']), n_rows=len(df),
                         date_start=str(df['date'].min()) if len(df) else '',
                         date_end=str(df['date'].max()) if len(df) else ''))
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'predictions_index.csv'), index=False)
        log('')
        log(f'[predictions] basins={len(rows)} written to {pdir}')


class Cfg:
    """Runtime options. Model and training settings are fixed at the top of the file."""
    pass


def build_cfg():
    ap = argparse.ArgumentParser(
        description='Graph convolutional recurrent network for monthly streamflow')
    ap.add_argument('--run-name', type=str, default='',
                    help='output directory name under OUTPUT_BASE')
    ap.add_argument('--pretrain-dir', type=str, default='',
                    help='reuse existing pretrained weights from this directory (read only)')
    ap.add_argument('--no-resume', '--fresh', dest='fresh', action='store_true',
                    help='ignore every cached fold, model and metric and retrain from scratch')
    a = ap.parse_args()

    c = Cfg()
    c.run_name = a.run_name
    c.pretrain_dir = a.pretrain_dir
    c.resume = not a.fresh
    return c


def main():
    global INPUT_BASE, OUTPUT_BASE
    cfg = build_cfg()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    run = cfg.run_name or f'run_L{SEQ_LEN}'
    out_dir = os.path.join(OUTPUT_BASE, run)
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = os.path.join(OUTPUT_BASE, 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    sys.stdout = sys.stderr = Tee(os.path.join(out_dir, 'run.log'))

    log(f'{datetime.now():%Y-%m-%d %H:%M:%S} run={run} device={device} resume={cfg.resume}')
    log(f'river_dl: {getattr(_preproc_mod, "__file__", "<namespace package>")}')
    log(f'config: seq_len={SEQ_LEN} hidden={HIDDEN} pt_epochs={PT_EPOCHS} '
        f'ft_epochs={FT_EPOCHS} replay_frac={REPLAY_FRAC} lambda_l2sp={LAMBDA_L2SP} '
        f'body_lr_mult={BODY_LR_MULT}')
    report_config_change(out_dir)

    set_seed(SEED)
    t_all = time.time()

    basins = discover_basins()
    log(f'[1] basins found: {len(basins)}')
    raws = []
    for bid, d, inp in basins:
        try:
            raws.append(load_basin(bid, d, inp, cache_dir))
        except Exception as e:
            log(f'  [{bid}] load failed: {e}')
    if not raws:
        raise SystemExit('no basin loaded successfully')
    cnt = Counter(r['obs_src'] if r['obs_src'] in ('obs', 'empty', 'missing') else 'failed'
                  for r in raws)
    log(f'  loaded={len(raws)}/{len(basins)} obs={cnt["obs"]} empty={cnt["empty"]} '
        f'missing={cnt["missing"]} failed={cnt["failed"]}')

    dyn, sta = align_vars(raws)
    pool = Pool()
    pool.dyn_vars = dyn
    pool.static_vars = sta
    pool.basins = []
    for r in raws:
        n_obs = int(np.isfinite(r['qobs']).sum())
        pool.basins.append(dict(bid=r['bid'], segs=r['segs'].astype(str), N=len(r['segs']),
                                x_raw=r['x'], static_raw=r['static'], qg=r['qg'], qobs=r['qobs'],
                                area=r['area'], A=r['A'],
                                A_t=torch.from_numpy(r['A']).to(device),
                                obs_src=r['obs_src'], n_obs=n_obs))
    del raws
    gc.collect()
    n_g = sum(1 for b in pool.basins if b['n_obs'] > 0)
    log(f'[2] gauged={n_g} ungauged={len(pool.basins) - n_g} '
        f'segments={sum(b["N"] for b in pool.basins)}')
    prep_spec(pool)

    make_windows(pool)
    annotate_windows(pool)
    write_partition_info(pool, out_dir)
    folds = make_folds(pool)

    x_mean, x_std, s_mean, s_std = fit_xs_stats(pool, list(range(len(pool.basins))))
    apply_xs(pool, x_mean, x_std, s_mean, s_std)
    in_dim = input_dim(pool)
    log(f'[3] input_dim={in_dim} windows={len(pool.starts)} folds={len(folds)}')

    json.dump(dict(run=run, folds={str(fi): sorted(ids) for fi, ids in folds},
                   gauged=sorted(b['bid'] for b in pool.basins if b['n_obs'] > 0),
                   ungauged=sorted(b['bid'] for b in pool.basins if b['n_obs'] == 0),
                   adj_cfg=adj_fingerprint(),
                   args=dict(run_name=run, pretrain_dir=cfg.pretrain_dir)),
              open(os.path.join(out_dir, 'protocol.json'), 'w'), indent=1)

    log('')
    log('[pretrain] GloFAS target, no observations')
    assign_groups(pool, set())
    S0 = build_samples(pool)
    fit_y_transform(pool, S0)
    setup_targets(pool)
    pt_dir = cfg.pretrain_dir or os.path.join(out_dir, 'pretrain_shared')
    shared_pt = pretrain_models(pool, S0, pt_dir, device, in_dim, cfg.resume,
                                readonly=bool(cfg.pretrain_dir))
    del S0

    run_loo(pool, cfg, folds, shared_pt, out_dir, device, in_dim)
    run_final(pool, cfg, shared_pt, out_dir, device, in_dim)
    run_local(pool, cfg, shared_pt, out_dir, device, in_dim)
    write_predictions_index(out_dir, pool)

    log('')
    log(f'done in {(time.time() - t_all) / 60:.1f} min, results in {out_dir}')


if __name__ == '__main__':
    main()
