#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test annual and seasonal discharge trends for each river segment.

The script aggregates monthly discharge from pred_all.parquet and reports
standard Mann-Kendall p-values (p_mk), Hamed-Rao corrected p-values (p_hrao),
and Benjamini-Hochberg q-values (q_hrao) by variable and period. Sen slopes
are reported in m3/s per decade and as log-scale percent change per decade,
with 95% confidence intervals. Use the raw-unit slope for series with
non-positive values.

Usage:
    python mk_trend.py
    python mk_trend.py --vars Q_pred --agg all
    python mk_trend.py --selftest

The default run tests annual Q_pred, Q_glo, and Q_obs with at least 35 years
per segment. Results are written to mk_trend_results.csv.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

# Constants

DEFAULT_PARQUET = r"E:/dr/riverNet/Q_pred_all_final/csv/pred_all.parquet"
DEFAULT_OUT = r"E:/dr/riverNet/Q_pred_all_final/csv/mk_trend_results.csv"

DEFAULT_VARS = ["Q_pred", "Q_glo", "Q_obs"]
SEASON_MONTHS = {
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
    "winter": (12, 1, 2),   # DJF: December is assigned to the next year
}

MIN_YEARS = 35          # minimum years for a test (1982 to 2022 is 41 years)
CONF_LEVEL = 0.95
FDR_Q = 0.05
ALPHA = 0.05
CHUNK_ROWS = 1_000_000 # rows per parquet batch (lower it if memory is tight)
MK_CHUNK = 5000         # segments per batch (bounds the pairwise slope matrix)

# normal quantile: 0.975 for the 95% CI
try:
    from scipy.special import erfc as _erfc_impl

    def _erfc(x):
        return _erfc_impl(np.asarray(x, dtype=float))
except Exception:                                    # no scipy: use math
    _erfc_vec = np.vectorize(math.erfc)

    def _erfc(x):
        return _erfc_vec(x)


def _z(p=0.975):
    """Upper standard-normal quantile, solved from erfc to avoid a dependency."""
    lo, hi = 0.0, 10.0
    # Use erfc(z / sqrt(2)) = 2 * (1 - Phi(z)) to compute the two-sided tail probability.
    target = 2.0 * (1.0 - p)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _erfc(mid / math.sqrt(2.0)) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


Z_CRIT = _z(1.0 - (1.0 - CONF_LEVEL) / 2.0)


# Read parquet and aggregate to annual / seasonal values

def _iter_batches(path, cols, chunk_rows):
    """Read parquet in chunks, yielding pandas DataFrames."""
    import pyarrow.dataset as pads

    ds = pads.dataset(path, format="parquet")
    avail = list(ds.schema.names)
    use = [c for c in cols if c in avail]
    missing = [c for c in cols if c not in avail]
    if missing:
        print(f"  [warn] columns absent from the source file, skipped: {missing}")
    scanner = ds.scanner(columns=use, batch_size=chunk_rows)
    for batch in scanner.to_batches():
        if batch.num_rows:
            yield batch.to_pandas()


def _codes_of(values, mapping, code_list):
    """
    Map a string array to dense int32 codes (0..k-1), keeping a global dictionary.
    Returns (codes, ok); ok marks the positions where the original value is set.
    """
    n = values.shape[0]
    codes = np.full(n, -1, dtype=np.int32)
    local, uniques = pd.factorize(values)     # order matters: codes first, uniques second
    lut = np.empty(len(uniques), dtype=np.int32)
    nxt = len(code_list)
    for i, u in enumerate(uniques):
        c = mapping.get(u)
        if c is None:
            c = nxt
            mapping[u] = c
            code_list.append(u)
            nxt += 1
        lut[i] = c
    ok = local >= 0                            # < 0 means missing
    codes[ok] = lut[local[ok]]
    return codes, ok


def aggregate_means(path, var_cols, period="annual",
                    chunk_rows=CHUNK_ROWS, year_range=None):
    """
    Aggregate the parquet into a (segment x period) matrix.

    Memory: about 5.8M (segment, period) cells come out of this (140k segments x
    41 years), so it **never accumulates a pandas long table with string keys**
    (that starts at several GB). Each batch keeps only small int-coded arrays;
    one final bincount sums them into a dense matrix.

    Returns a dict:
      seg   (n_seg,)   segment id (object)
      basin (n_seg,)   basin name (object)
      years (n_year,)  years, ascending (int32)
      mean  {var: float array (n_seg, n_year), NaN where missing}
    period is "annual" or spring / summer / autumn / winter.
    """
    need = ["seg_id_nat", "date", "basin"] + list(var_cols)
    seg2code, basin2code = {}, {}
    code2seg, code2basin = [], []

    sc_parts, t_parts, bc_parts = [], [], []
    sum_parts, cnt_parts = [], []
    n_rows = 0
    checked = False
    t0 = time.time()

    for df in _iter_batches(path, need, chunk_rows):
        if not checked:
            # take the columns from the first batch; drop absent variables
            for req in ("seg_id_nat", "date"):
                if req not in df.columns:
                    raise RuntimeError(f"source file is missing a required column: {req}")
            var_cols = [v for v in var_cols if v in df.columns]
            if not var_cols:
                raise RuntimeError("source file has no usable flow column")
            print(f"  variables used: {var_cols}")
            checked = True

        n_rows += len(df)
        df = df[df["seg_id_nat"].notna()]
        if df.empty:
            continue

        dt = pd.to_datetime(df["date"])
        # Drop invalid dates before converting years to integers.
        bad = dt.isna().to_numpy()
        if bad.any():
            df = df.loc[~bad]
            dt = dt.loc[~bad]
            if df.empty:
                continue
        yr = dt.dt.year.to_numpy().astype(np.int32)
        mo = dt.dt.month.to_numpy().astype(np.int32)

        if period == "annual":
            tv = yr
        else:
            if period not in SEASON_MONTHS:
                raise ValueError(f"unknown period: {period}")
            keep = np.isin(mo, SEASON_MONTHS[period])
            if not keep.any():
                continue
            df = df.loc[keep]
            yr, mo = yr[keep], mo[keep]
            # Assign December to the following year so all three winter months share one label.
            tv = np.where(mo == 12, yr + 1, yr).astype(np.int32)

        if year_range is not None:
            tm = (tv >= year_range[0]) & (tv <= year_range[1])
            if not tm.all():
                df, tv = df.loc[tm], tv[tm]
                if df.empty:
                    continue

        # segment / basin to dense int codes (no repeated string hashing later)
        # cast to str so the output lines up with HYRIV_ID in the shapefile
        sc, ok = _codes_of(df["seg_id_nat"].astype(str).to_numpy(dtype=object),
                           seg2code, code2seg)
        if not ok.all():
            df, sc, tv = df.loc[ok], sc[ok], tv[ok]
            if df.empty:
                continue

        if "basin" in df.columns:
            bvals = df["basin"].fillna("unknown").to_numpy(dtype=object)
        else:
            bvals = np.full(len(df), "unknown", dtype=object)
        bc, _ = _codes_of(bvals, basin2code, code2basin)

        tmpl = pd.DataFrame({"sc": sc, "t": tv, "bc": bc})
        for v in var_cols:
            tmpl[v] = pd.to_numeric(df[v], errors="coerce").to_numpy(
                dtype=np.float64)

        g = tmpl.groupby(["sc", "t"], sort=False, observed=True)
        s = g[list(var_cols)].sum()          # all-missing groups give 0 (count restores it)
        c = g[list(var_cols)].count()
        bcode = g["bc"].first()

        idx = s.index
        sc_parts.append(idx.get_level_values(0).to_numpy(dtype=np.int32))
        t_parts.append(idx.get_level_values(1).to_numpy(dtype=np.int32))
        bc_parts.append(bcode.to_numpy(dtype=np.int32))
        sum_parts.append(s.to_numpy(dtype=np.float64))
        cnt_parts.append(c.to_numpy(dtype=np.int32))

        del tmpl, g, s, c, bcode, df, sc, tv, bc, bvals

        if len(sum_parts) % 10 == 0:
            print(f"    ... scanned {n_rows/1e6:.0f}M rows in {time.time()-t0:.0f}s")

    if not sum_parts:
        raise RuntimeError("no data read; check the path and column names")

    sc_all = np.concatenate(sc_parts); del sc_parts
    t_all = np.concatenate(t_parts); del t_parts
    bc_all = np.concatenate(bc_parts); del bc_parts
    sums = np.concatenate(sum_parts); del sum_parts
    cnts = np.concatenate(cnt_parts); del cnt_parts

    years = np.unique(t_all).astype(np.int32)
    n_seg = len(code2seg)
    n_year = years.size
    yslot = np.searchsorted(years, t_all)

    # dense flat index for a single bincount pass
    flat = sc_all.astype(np.int64) * n_year + yslot.astype(np.int64)
    del yslot
    total = n_seg * n_year

    mean = {}
    for i, v in enumerate(var_cols):
        gs = np.bincount(flat, weights=sums[:, i], minlength=total)
        gc = np.bincount(flat, weights=cnts[:, i].astype(np.float64),
                         minlength=total)
        with np.errstate(invalid="ignore", divide="ignore"):
            grid = gs / gc
        grid[gc <= 0] = np.nan
        mean[v] = grid.reshape(n_seg, n_year)
        del gs, gc
    del flat, sums, cnts

    # basin per segment: the code from any one occurrence
    seg_basin = np.full(n_seg, -1, dtype=np.int32)
    seg_basin[sc_all] = bc_all
    basin_names = np.array(
        [code2basin[c] if c >= 0 else "unknown" for c in seg_basin], dtype=object)

    # warn when a segment spans basins (basin keeps the last value seen)
    if len(code2basin) > 1:
        pair = np.unique(sc_all.astype(np.int64) * len(code2basin) + bc_all)
        n_conf = int(np.count_nonzero(np.diff(pair // len(code2basin)) == 0))
        if n_conf:
            print(f"  [warn] {n_conf} segments span several basins; one kept")

    print(f"  aggregated {n_rows/1e6:.0f}M rows -> {n_seg} segments x {n_year} years"
          f" ({years.min()} to {years.max()}), {time.time()-t0:.0f}s")
    return dict(seg=np.array(code2seg, dtype=object),
                basin=basin_names,
                years=years,
                mean=mean)


# Statistical helpers

def _rank_rows(A):
    """Rank each row from 1 to n. Ties keep their order; no average ranks."""
    o = np.argsort(A, axis=1, kind="stable")
    r = np.empty(A.shape, dtype=float)
    rows = np.arange(A.shape[0])[:, None]
    r[rows, o] = np.broadcast_to(
        np.arange(1.0, A.shape[1] + 1.0), A.shape)
    return r


def _tie_sum(A):
    """
    Per row, sum t*(t-1)*(2t+5) over the tie groups, for the MK variance
    tie correction. A: (nk, nv), no NaN.
    """
    nk, nv = A.shape
    S = np.sort(A, axis=1)
    new_run = np.ones((nk, nv), dtype=bool)
    if nv > 1:
        new_run[:, 1:] = S[:, 1:] != S[:, :-1]
    run_id = np.cumsum(new_run, axis=1) - 1          # run index within the row, 0..n_r-1
    # Count the number of observations in each tied run using its run index.
    counts = np.zeros((nk, nv), dtype=float)
    np.add.at(counts, (np.arange(nk)[:, None], run_id), 1.0)
    t = counts[counts > 0]                           # tie-group lengths, row-major
    f = t * (t - 1.0) * (2.0 * t + 5.0)
    # start of each row inside f (f is row-major, one entry per tie group)
    runs_per_row = new_run.sum(axis=1)
    starts = np.concatenate(([0], np.cumsum(runs_per_row)[:-1]))
    return np.add.reduceat(f, starts)


def _sen_ci(slopes, varS, zcrit):
    """95% CI for the Sen slope (Gilbert 1987 order-statistic method)."""
    nk, P = slopes.shape
    srt = np.sort(slopes, axis=1)
    C = zcrit * np.sqrt(np.maximum(varS, 0.0))
    m1 = np.floor((P - C) / 2.0)
    m2 = np.ceil((P + C) / 2.0)
    m1 = np.clip(m1, 0, P - 1).astype(int)
    m2 = np.clip(m2, 0, P - 1).astype(int)
    lo_i = np.minimum(m1, m2)
    hi_i = np.maximum(m1, m2)
    rr = np.arange(nk)
    return srt[rr, lo_i], srt[rr, hi_i]


def _mk_block(X, t, zcrit):
    """
    Test one block of series sharing the same missing-data pattern.
    X: (nk, nv) without NaN; t: (nv,) years (float, strictly increasing).
    Returns a dict whose values are arrays of length nk.
    """
    nk, nv = X.shape
    iu, ju = np.triu_indices(nv, k=1)
    dt = (t[ju] - t[iu]).astype(float)          # > 0
    D = X[:, ju] - X[:, iu]                     # (nk, P), pairwise differences

    S = np.sign(D).sum(axis=1).astype(float)
    ties = _tie_sum(X)
    varS = (nv * (nv - 1.0) * (2.0 * nv + 5.0) - ties) / 18.0
    varS = np.maximum(varS, 0.0)

    safe = np.maximum(varS, 1e-12)
    z = np.where(varS > 0, (S - np.sign(S)) / np.sqrt(safe), 0.0)
    p_mk = _erfc(np.abs(z) / math.sqrt(2.0))

    # Sen slope (raw units)
    slope_raw = D / dt
    sen_raw = np.median(slope_raw, axis=1)
    lo_raw, hi_raw = _sen_ci(slope_raw, varS, zcrit)

    # Sen slope (log space)
    # Check for non-positive values separately for each segment before computing log slopes.
    sen_pct = np.full(nk, np.nan)
    lo_pct = np.full(nk, np.nan)
    hi_pct = np.full(nk, np.nan)
    ip = np.flatnonzero(np.all(X > 0, axis=1))
    if ip.size:
        Lsub = np.log10(X[ip])
        Dlog = Lsub[:, ju] - Lsub[:, iu]
        slope_log = Dlog / dt
        med_log = np.median(slope_log, axis=1)
        lo_l, hi_l = _sen_ci(slope_log, varS[ip], zcrit)
        to_pct = lambda s: (np.power(10.0, 10.0 * s) - 1.0) * 100.0
        sen_pct[ip] = to_pct(med_log)
        lo_pct[ip] = to_pct(lo_l)
        hi_pct[ip] = to_pct(hi_l)

    # Hamed-Rao (1998) variance correction
    # Set autocorrelation to zero for constant series, whose sequential ranks would otherwise suggest autocorrelation.
    flat_row = np.ptp(X, axis=1) == 0.0

    R = _rank_rows(X)
    Rc = R - R.mean(axis=1, keepdims=True)
    den = (Rc * Rc).sum(axis=1)
    den = np.where(den > 0, den, np.nan)

    rho1 = np.zeros(nk)
    acc = np.zeros(nk)
    thr = 1.96 / math.sqrt(nv)
    for k in range(1, nv):
        rk = (Rc[:, :nv - k] * Rc[:, k:]).sum(axis=1) / den
        rk = np.where(flat_row, 0.0, rk)
        if k == 1:
            rho1 = np.nan_to_num(rk)
        w = (nv - k) * (nv - k - 1) * (nv - k - 2)
        acc += np.where(np.abs(rk) > thr, rk * w, 0.0)

    ratio = 1.0 + 2.0 * acc / (nv * (nv - 1.0) * (nv - 2.0))
    ratio = np.maximum(ratio, 1e-3)
    varS_mm = varS * ratio
    safe_mm = np.maximum(varS_mm, 1e-12)
    z_mm = np.where(varS_mm > 0, (S - np.sign(S)) / np.sqrt(safe_mm), 0.0)
    p_hrao = _erfc(np.abs(z_mm) / math.sqrt(2.0))

    with np.errstate(divide="ignore", invalid="ignore"):
        n_eff = nv * (1.0 - rho1) / (1.0 + rho1)

    return dict(S=S, varS=varS, p_mk=p_mk, p_hrao=p_hrao,
                sen_raw=sen_raw, lo_raw=lo_raw, hi_raw=hi_raw,
                sen_pct=sen_pct, lo_pct=lo_pct, hi_pct=hi_pct,
                rho1=rho1, n_eff=n_eff)


def mk_family(Y, years, min_years=MIN_YEARS, zcrit=Z_CRIT):
    """
    Y: (n_seg, n_t) annual matrix, NaN where missing; years: (n_t,)
    Group by missing-data pattern, vectorise each group; returns a dict of
    arrays of length n_seg.
    """
    n_seg, n_t = Y.shape
    out_keys = ["S", "varS", "p_mk", "p_hrao", "sen_raw", "lo_raw", "hi_raw",
                "sen_pct", "lo_pct", "hi_pct", "rho1", "n_eff"]
    out = {k: np.full(n_seg, np.nan) for k in out_keys}

    ok = ~np.isnan(Y)
    n_valid = ok.sum(axis=1)
    years = np.asarray(years, dtype=float)

    # test only segments with enough years, leave the rest as NaN
    cand = np.flatnonzero(n_valid >= min_years)
    if cand.size == 0:
        return out, n_valid

    packed = np.packbits(ok[cand], axis=1)
    pat = np.ascontiguousarray(packed).view(f"S{packed.shape[1]}").ravel()
    uniq, inv = np.unique(pat, return_inverse=True)

    print(f"  segments usable: {cand.size} / {n_seg}, {len(uniq)} missing patterns")

    for g in range(len(uniq)):
        idx = cand[inv == g]
        cols = np.flatnonzero(ok[idx[0]])
        t = years[cols]
        for s in range(0, idx.size, MK_CHUNK):
            jj = idx[s:s + MK_CHUNK]
            block = Y[np.ix_(jj, cols)]
            res = _mk_block(block, t, zcrit)
            for k, v in res.items():
                out[k][jj] = v

    return out, n_valid


def bh_fdr(p):
    """Benjamini-Hochberg FDR; returns q values (NaN stays NaN)."""
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return q
    order = np.argsort(pv, kind="stable")
    ranked = pv[order]
    qv = ranked * m / np.arange(1, m + 1, dtype=float)
    qv = np.minimum.accumulate(qv[::-1])[::-1]
    qv = np.clip(qv, 0.0, 1.0)
    tmp = np.empty(m)
    tmp[order] = qv
    q[ok] = tmp
    return q


# One period x one variable

def run_one(res, var, period, min_years, fdr_q):
    """res: dict from aggregate_means(); returns the result DataFrame."""
    Y = res["mean"][var]
    years = res["years"].astype(float)
    seg = res["seg"]
    basin = res["basin"]

    t0 = time.time()
    out, n_valid = mk_family(Y, years, min_years=min_years)
    q = bh_fdr(out["p_hrao"])

    # arithmetic mean over years, missing years skipped (NaN if all missing, no warning)
    cnt = np.sum(~np.isnan(Y), axis=1)
    tot = np.nansum(Y, axis=1)
    mean_q = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)

    span = float(years.max() - years.min()) if years.size else np.nan
    sen_raw_dec = out["sen_raw"] * 10.0
    # Use slope divided by mean flow as a fallback for segments with non-positive values. Report it separately from log-scale relative change.
    with np.errstate(invalid="ignore", divide="ignore"):
        pct_of_mean = np.where(mean_q > 0, 100.0 * sen_raw_dec / mean_q, np.nan)

    df = pd.DataFrame({
        "seg_id_nat": seg,
        "basin": basin,
        "var": var,
        "period": period,
        "n_years": n_valid,
        "span_years": span,
        "mean_q": mean_q,
        "sen_raw_per_decade": sen_raw_dec,
        "sen_raw_lo": out["lo_raw"] * 10.0,
        "sen_raw_hi": out["hi_raw"] * 10.0,
        "sen_pct_per_decade": out["sen_pct"],
        "sen_pct_lo": out["lo_pct"],
        "sen_pct_hi": out["hi_pct"],
        "sen_pct_mean_per_decade": pct_of_mean,
        "p_mk": out["p_mk"],
        "p_hrao": out["p_hrao"],
        "q_hrao": q,
        "rho1": out["rho1"],
        "n_eff": out["n_eff"],
    })
    df["sig_mk"] = df["p_mk"] < ALPHA
    df["sig_hrao"] = df["q_hrao"] < fdr_q
    # direction from the log scale first, falling back to slope / mean
    sp = df["sen_pct_per_decade"].to_numpy(dtype=float).copy()
    bad = np.isnan(sp)
    if bad.any():
        sp[bad] = df["sen_pct_mean_per_decade"].to_numpy(dtype=float)[bad]
    df["dir"] = np.select(
        [np.isnan(sp), sp > 0, sp < 0], ["na", "inc", "dec"], default="flat")

    n_log_ok = int(np.isfinite(out["sen_pct"]).sum())
    print(f"  [{var} / {period}] {len(df)} segments, {n_log_ok} with a valid"
          f" log slope ({100.0*n_log_ok/max(len(df),1):.1f}%), {time.time()-t0:.0f}s")
    print_summary(df, var, period, fdr_q, min_years)
    return df


def print_summary(df, var, period, fdr_q, min_years):
    v = df[df["n_years"] >= min_years]
    n = len(v)
    if n == 0:
        print("    (no segment passes the sample-size gate)")
        return
    raw_sig = v["p_mk"] < ALPHA
    hr_sig = v["p_hrao"] < ALPHA
    fdr_sig = v["q_hrao"] < fdr_q
    sp = v["sen_pct_per_decade"]
    dec = sp < 0
    inc = sp > 0

    def line(name, mask):
        k = int(mask.sum())
        kd = int((mask & dec).sum())
        kp = int((mask & inc).sum())
        print(f"      {name:<22s} {k:>8d} ({100.0*k/n:5.1f}%)   "
              f"dec {kd:>7d}  inc {kp:>7d}")

    print(f"    n = {n} segments ({v['n_years'].min():.0f} to {v['n_years'].max():.0f} years)")
    line(f"raw MK p<{ALPHA}", raw_sig)
    line(f"Hamed-Rao p<{ALPHA}", hr_sig)
    line(f"BH-FDR q<{fdr_q} (H-R)", fdr_sig)
    if int(hr_sig.sum()):
        keep = 100.0 * int(fdr_sig.sum()) / int(hr_sig.sum())
        print(f"      -> {keep:.1f}% of Hamed-Rao significant segments survive FDR")
    print(f"      median rho1 {v['rho1'].median():.3f}, "
          f"median n_eff {v['n_eff'].median():.1f}")


# Self-test

def selftest():
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        status = "OK  " if cond else "FAIL"
        if not cond:
            ok = False
        print(f"  [{status}] {name} {extra}")

    print("== self-test ==")

    # (0) normal quantile: the two-sided 95% value must be 1.95996
    check("Z_CRIT about 1.96", abs(Z_CRIT - 1.959963985) < 1e-6, f"Z={Z_CRIT:.6f}")

    # (1) MK for a strictly monotone n=10 series:
    #     without ties S = C(10,2) = 45, Var(S) = n(n-1)(2n+5)/18 = 10*9*25/18 = 125
    X = np.arange(1.0, 11.0)[None, :]
    r = _mk_block(X, np.arange(10, dtype=float), Z_CRIT)
    check("MK S (1..10)", r["S"][0] == 45.0, f"S={r['S'][0]:.1f}")
    check("MK Var (1..10)", abs(r["varS"][0] - 125.0) < 1e-9,
          f"Var={r['varS'][0]:.6f}")
    zexp = (45 - 1) / math.sqrt(125.0)
    pexp = math.erfc(abs(zexp) / math.sqrt(2.0))
    check("MK p (1..10)", abs(r["p_mk"][0] - pexp) < 1e-12,
          f"p={r['p_mk'][0]:.3e}")

    # (2) Sen slope of a perfectly linear series = 0.5/year; the CI must cover it
    t = np.arange(41, dtype=float)
    X2 = (2.0 + 0.5 * t)[None, :]
    r2 = _mk_block(X2, t, Z_CRIT)
    check("Sen slope = 0.5", abs(r2["sen_raw"][0] - 0.5) < 1e-9,
          f"sen={r2['sen_raw'][0]:.6f}")
    check("Sen CI covers the true value", r2["lo_raw"][0] <= 0.5 <= r2["hi_raw"][0])

    # (2b) with non-positive values in only some segments, the log slope must
    #      still apply **per segment**
    X6 = np.vstack([2.0 + 0.5 * t,                      # all positive
                    np.arange(41, dtype=float) - 1.0])  # holds 0 and negatives
    r6 = _mk_block(X6, t, Z_CRIT)
    check("per-segment log: positive row has a slope", np.isfinite(r6["sen_pct"][0]),
          f"sen_pct={r6['sen_pct'][0]:.4f}")
    check("per-segment log: non-positive row has no slope", np.isnan(r6["sen_pct"][1]))

    # (3) without autocorrelation the mean of both p values is near 0.5
    rng = np.random.default_rng(0)
    X3 = rng.normal(size=(200, 41))
    r3 = _mk_block(X3, t, Z_CRIT)
    m_h = float(np.nanmean(r3["p_hrao"]))
    m_k = float(np.nanmean(r3["p_mk"]))
    check("p means sane under white noise", 0.25 < m_h < 0.95 and 0.25 < m_k < 0.95,
          f"p_hrao={m_h:.3f} vs p_mk={m_k:.3f}")

    # (4) strong positive autocorrelation: Hamed-Rao p should be larger (more conservative)
    e = rng.normal(size=(200, 41))
    X4 = np.zeros_like(e)
    X4[:, 0] = e[:, 0]
    for k in range(1, 41):
        X4[:, k] = 0.8 * X4[:, k - 1] + e[:, k]
    r4 = _mk_block(X4, t, Z_CRIT)
    check("rho1 ~0.8, strong autocorrelation", 0.60 < np.nanmedian(r4["rho1"]) < 0.92,
          f"rho1={np.nanmedian(r4['rho1']):.2f}")
    check("H-R is more conservative under strong autocorrelation",
          np.nanmedian(r4["p_hrao"]) > np.nanmedian(r4["p_mk"]),
          f"p_hrao={np.nanmedian(r4['p_hrao']):.3f} "
          f"vs p_mk={np.nanmedian(r4['p_mk']):.3f}")

    # Check that a constant series has no spurious autocorrelation.
    X5 = np.zeros((3, 41))
    r5 = _mk_block(X5, t, Z_CRIT)
    check("constant series rho1 = 0", np.allclose(r5["rho1"], 0.0),
          f"rho1={r5['rho1']}")
    check("constant series p = 1", np.allclose(r5["p_hrao"], 1.0),
          f"p={r5['p_hrao']}")

    # (5) tie correction: sum_t t(t-1)(2t+5)
    #     row0 = [1,1,2,2,2]  -> t=2,3 -> 2*1*9 + 3*2*11 = 18 + 66 = 84
    #     row1 = [7,7,7,7,7]  -> t=5   -> 5*4*15   = 300
    #     both rows together confirm the row-wise slicing never crosses over
    ts = _tie_sum(np.array([[1.0, 1.0, 2.0, 2.0, 2.0],
                            [7.0, 7.0, 7.0, 7.0, 7.0]]))
    check("tie correction", np.allclose(ts, [84.0, 300.0]), f"sum={ts}")

    # (5b) with no ties the correction must be 0 (otherwise Var(S) drops)
    ts2 = _tie_sum(np.array([[1.0, 2.0, 3.0, 4.0],
                             [9.0, 8.0, 7.0, 6.0]]))
    check("correction is 0 without ties", np.allclose(ts2, 0.0), f"sum={ts2}")

    # (6) BH-FDR: p = [0.01, 0.02, 0.03, 0.04, 0.05], m=5
    q = bh_fdr(np.array([0.01, 0.02, 0.03, 0.04, 0.05]))
    check("BH q is monotone", np.all(np.diff(q) >= -1e-12), f"q={np.round(q, 3)}")
    check("BH q matches hand calc", abs(q[0] - 0.05) < 1e-12 and abs(q[4] - 0.05) < 1e-12,
          f"q0={q[0]:.3f}, q4={q[4]:.3f}")

    # (7) missing-pattern grouping: a matrix with NaN must be sliced correctly
    Y = np.arange(1.0, 42.0)[None, :].repeat(3, axis=0)
    Y[1, 3] = np.nan
    Y[2, 5:8] = np.nan
    res, nv = mk_family(Y, t)
    check("missing pattern: n_years", list(nv) == [41, 40, 38], f"{list(nv)}")
    check("missing pattern: every S > 0", np.all(res["S"] > 0))

    # (8) end to end: write a temporary parquet, aggregate it, check the annual values
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        d = pd.date_range("2000-01-01", periods=24, freq="MS")
        rows = []
        for seg, base in (("A", 10.0), ("B", 20.0)):
            for i, dd in enumerate(d):
                rows.append(dict(seg_id_nat=seg, basin="eu_01", date=dd,
                                 Q_pred=base + i, Q_glo=base, Q_obs=np.nan))
        src = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "t.parquet")
            pq.write_table(pa.Table.from_pandas(src), p)
            m = aggregate_means(p, ["Q_pred"], period="annual",
                                chunk_rows=10)
            wide = m["mean"]["Q_pred"]
            i_seg = list(m["seg"]).index("A")
            i_yr = list(m["years"]).index(2000)
            got = float(wide[i_seg, i_yr])
            exp = np.mean([10.0 + i for i in range(12)])
            check("end-to-end aggregation (annual)", abs(got - exp) < 1e-9,
                  f"got={got:.3f}, exp={exp:.3f}")
            check("end-to-end aggregation (basin)", m["basin"][i_seg] == "eu_01",
                  f"basin={m['basin'][i_seg]}")
            # Verify that aggregation yields the same result across batch sizes.
            m2 = aggregate_means(p, ["Q_pred"], period="annual",
                                 chunk_rows=1000)
            seg2 = list(m2["seg"])
            ord2 = [seg2.index(s) for s in list(m["seg"])]
            check("cross-batch accumulation (chunk 10 vs 1000)",
                  np.allclose(m["mean"]["Q_pred"],
                              m2["mean"]["Q_pred"][ord2, :],
                              equal_nan=True))
            ms = aggregate_means(p, ["Q_pred"], period="winter",
                                 chunk_rows=10)
            check("end-to-end aggregation (DJF year assignment)", 2001 in list(ms["years"]),
                  f"years={list(ms['years'])}")
            i_seg_w = list(ms["seg"]).index("A")
            j_yr_w = list(ms["years"]).index(2001)
            got_w = float(ms["mean"]["Q_pred"][i_seg_w, j_yr_w])
            exp_w = np.mean([10 + 11, 10 + 12, 10 + 13])   # 2000-12, 2001-01, 2001-02
            check("end-to-end aggregation (DJF values)", abs(got_w - exp_w) < 1e-9,
                  f"got={got_w:.3f}, exp={exp_w:.3f}")
    except ImportError:
        print("  [skip] pyarrow not installed, skipping the end-to-end test")

    print("== self-test passed ==" if ok else "== self-test FAILED ==")
    return 0 if ok else 1


# Main

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="segment-scale MK / Hamed-Rao / Sen trend tests")
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--vars", nargs="+", default=DEFAULT_VARS)
    ap.add_argument("--agg", default="annual",
                    choices=["annual", "spring", "summer", "autumn",
                             "winter", "all"])
    ap.add_argument("--min-years", type=int, default=MIN_YEARS)
    ap.add_argument("--fdr-q", type=float, default=FDR_Q)
    ap.add_argument("--year-min", type=int, default=None)
    ap.add_argument("--year-max", type=int, default=None)
    ap.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    periods = (["annual", "spring", "summer", "autumn", "winter"]
               if args.agg == "all" else [args.agg])
    yr = (None if args.year_min is None and args.year_max is None
          else (args.year_min if args.year_min is not None else 0,
                args.year_max if args.year_max is not None else 9999))

    print(f"source file: {args.parquet}")
    print(f"variables  : {args.vars}")
    print(f"aggregation: {periods}")
    print(f"min years: >= {args.min_years} | FDR q = {args.fdr_q}")

    frames = []
    for period in periods:
        print(f"\n===== aggregating {period} =====")
        agg = aggregate_means(args.parquet, args.vars, period=period,
                              chunk_rows=args.chunk_rows,
                              year_range=yr)
        # drop variables with no valid value at all
        used = [v for v, m in agg["mean"].items() if not np.isnan(m).all()]
        if not used:
            print("  all variables are empty for this period, skipping")
            continue
        for var in used:
            df = run_one(agg, var, period, args.min_years, args.fdr_q)
            frames.append(df)
        del agg          # Release the aggregated matrix before processing the next period.

    if not frames:
        print("no results produced")
        return 1

    allres = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    allres.to_csv(args.out, index=False, float_format="%.6g")
    print(f"\nresults saved to: {args.out}")
    print(f"total {len(allres)} rows ({allres['var'].nunique()} variables x "
          f"{allres['period'].nunique()} aggregations x segments)")

    print("\n===== overall summary =====")
    tmp = allres.assign(
        _sig_hr_alpha=allres["p_hrao"] < ALPHA,
        _sig_dec=allres["sig_hrao"] & (allres["sen_pct_per_decade"] < 0),
    )
    g = tmp.groupby(["var", "period"], sort=False)
    summary = pd.DataFrame({
        "n_seg": g.size(),
        "n_sig_mk": g["sig_mk"].sum(),
        "n_sig_hrao_alpha": g["_sig_hr_alpha"].sum(),
        "n_sig_fdr": g["sig_hrao"].sum(),
        "n_sig_fdr_dec": g["_sig_dec"].sum(),
    }).astype("int64")
    summary["pct_sig_fdr"] = 100.0 * summary["n_sig_fdr"] / summary["n_seg"]
    summary["pct_fdr_dec"] = 100.0 * summary["n_sig_fdr_dec"] / summary["n_seg"]
    print(summary.to_string(float_format=lambda x: f"{x:.2f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
