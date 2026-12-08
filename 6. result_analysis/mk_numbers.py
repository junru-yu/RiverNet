#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
mk_numbers.py: combined Sen slope + Mann-Kendall result summary


Output

  MK significance x Sen direction cross table (segment counts per cell)
  Sen slope quantiles + 41-year cumulative change
  Effect size distribution within significant segments (MK sig, small effect)
  Per basin: segments / significant / rises / falls / median Sen

Usage: python mk_numbers.py
Output: screen + mk_numbers.txt
"""
import os
import sys

import numpy as np
import pandas as pd

CSV = r"E:/dr/riverNet/Q_pred_all_final/csv/mk_trend_results.csv"
OUT = r"E:/dr/riverNet/Q_pred_all_final/csv/mk_numbers.txt"
MINY = 35
ALPHA = 0.05
VARS = ["Q_pred", "Q_glo", "Q_obs"]

_lines = []


def say(s=""):
    print(s)
    _lines.append(s)


def main():
    if not os.path.exists(CSV):
        print("not found:", CSV)
        return 1

    df = pd.read_csv(CSV, low_memory=False)
    for c in ("n_years", "p_mk", "p_hrao", "q_hrao",
              "sen_pct_per_decade", "sen_pct_mean_per_decade"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["sig_hrao"] = df["sig_hrao"].astype(str).str.lower().isin(["true", "1"])
    # Sen in "%/decade": log scale first, non-positive segments use slope / mean
    df["pct"] = df["sen_pct_per_decade"].fillna(df["sen_pct_mean_per_decade"])
    df = df[df["n_years"] >= MINY].copy()

    # Cross table
    say("=" * 100)
    say(f"A. Modified MK (Hamed-Rao) x Sen direction cross table    annual 1982 to 2022, n_years >= {MINY}")
    say("=" * 100)
    for v in VARS:
        g = df[df["var"] == v]
        n = len(g)
        if n == 0:
            continue
        sig = g["p_hrao"] < ALPHA
        dec = g["pct"] < 0
        inc = g["pct"] > 0
        sd, si = int((sig & dec).sum()), int((sig & inc).sum())
        nd, ni = int((~sig & dec).sum()), int((~sig & inc).sum())
        say()
        say(f"  === {v}  (n = {n}) ===")
        say(f"  {'':<14}{'Sen<0 falling':>14}{'Sen>0 rising':>14}{'Total':>10}")
        say(f"  {'MK significant':<14}{sd:>14}{si:>14}{sd+si:>10}")
        say(f"  {'MK not signif':<14}{nd:>14}{ni:>14}{nd+ni:>10}")
        say(f"  {'Total':<14}{sd+nd:>14}{si+ni:>14}{n:>10}")
        if sd + si:
            say(f"  -> {sd+si} significant segments ({100.0*(sd+si)/n:.2f}%), "
                f"{sd} falling ({100.0*sd/(sd+si):.1f}%)"
                f", {si} rising ({100.0*si/(sd+si):.1f}%)")
        say(f"  -> random expectation ({ALPHA:.0%} false positives) about {int(n*ALPHA)} segments")

    # Sen quantiles
    say()
    say("=" * 100)
    say("B. Sen slope quantiles (%/decade) and 41-year cumulative change")
    say("   cumulative = (1 + x/100)^4 - 1  (41 years is about 4 decades)")
    say("=" * 100)
    say(f"  {'var':<8}{'p5':>9}{'p25':>9}{'median':>9}{'p75':>9}{'p95':>9}"
        f"{'cum p5':>10}{'cum med':>10}{'cum p95':>10}")

    def cum(x):
        return (np.power(1.0 + x / 100.0, 4.0) - 1.0) * 100.0

    for v in VARS:
        g = df[df["var"] == v]
        x = g["pct"].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        q = np.percentile(x, [5, 25, 50, 75, 95])
        say(f"  {v:<8}{q[0]:>9.2f}{q[1]:>9.2f}{q[2]:>9.2f}{q[3]:>9.2f}{q[4]:>9.2f}"
            f"{cum(q[0]):>9.1f}%{cum(q[2]):>9.1f}%{cum(q[4]):>9.1f}%")

    # Effect size distribution
    say()
    say("=" * 100)
    say("C. Sen amplitude within MK-significant segments (statistical vs practical)")
    say("=" * 100)
    bins = [0.0, 1.0, 2.0, 5.0, 10.0, np.inf]
    labels = ["|Sen|<1", "1-2", "2-5", "5-10", ">10"]
    for v in VARS:
        g = df[(df["var"] == v) & (df["p_hrao"] < ALPHA)]
        if len(g) == 0:
            continue
        a = np.abs(g["pct"].to_numpy(dtype=float))
        a = a[np.isfinite(a)]
        say(f"  {v}  ({len(g)} significant segments)")
        parts = []
        for lo, hi, lab in zip(bins[:-1], bins[1:], labels):
            k = int(((a >= lo) & (a < hi)).sum())
            parts.append(f"{lab}: {k} ({100.0*k/max(len(a),1):.1f}%)")
        say("    " + "   ".join(parts))

    # Per basin
    say()
    say("=" * 100)
    say("D. Per basin (Q_pred, top 20 by segment count)")
    say("=" * 100)
    g = df[df["var"] == "Q_pred"].copy()
    g["is_sig"] = g["p_hrao"] < ALPHA
    g["sig_dec"] = g["is_sig"] & (g["pct"] < 0)
    g["sig_inc"] = g["is_sig"] & (g["pct"] > 0)
    tab = g.groupby("basin").agg(
        n_seg=("seg_id_nat", "size"),
        n_sig=("is_sig", "sum"),
        n_dec=("sig_dec", "sum"),
        n_inc=("sig_inc", "sum"),
        med_sen=("pct", "median"),
    )
    tab = tab.sort_values("n_seg", ascending=False).head(20)
    tab["sig_rate"] = 100.0 * tab["n_sig"] / tab["n_seg"]
    tab = tab.rename(columns={
        "n_seg": "segments", "n_sig": "significant", "n_dec": "sig falling",
        "n_inc": "sig rising", "med_sen": "median Sen", "sig_rate": "sig rate %"})
    say(tab[["segments", "significant", "sig rate %", "sig falling", "sig rising",
             "median Sen"]].to_string(float_format=lambda x: f"{x:.2f}"))

    say()
    say("=" * 100)
    say("Columns used for plotting (in mk_trend_results.csv):")
    say("  sen_pct_per_decade   %/decade, trend size and direction (main one for plots)")
    say("  sen_raw_per_decade   m3/s/decade, absolute change")
    say("  sen_pct_lo / _hi     95% confidence interval of the Sen slope")
    say("  p_hrao               p value of the modified MK (significance)")
    say("  sig_hrao             modified MK + FDR flag")
    say("  dir / pct            direction / actual %/decade")
    say("=" * 100)

    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_lines))
    print(f"\n[saved] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
