#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Preprocessing tools that turn a distance matrix into an adjacency matrix.

Only the parts that rgcn_loo_ft.py actually uses:
    norm_seg_ids        normalise segment ids (bytes / '123.0' / 123 to '123')
    to_month            snap timestamps to the first day of the month
    select_dist_matrix  cut out the distance submatrix in segment order
    prep_adj_matrix     build the row-normalised adjacency matrix, optionally
                        returning the raw distance matrix as well

This module depends only on numpy and pandas.
"""
import numpy as np
import pandas as pd


def to_month(s):
    """Snap timestamps to the first day of the month."""
    return pd.to_datetime(s).dt.to_period('M').dt.to_timestamp()


def norm_seg_ids(a):
    """
    Normalise segment IDs to strings: decode bytes, and turn '123.0', 123 and
    b'123' into '123'. The rowcolnames in the distance matrix and seg_id_nat in
    the parquet file may have different types, so unify them before matching.
    """
    out = []
    for v in np.asarray(a).ravel():
        if isinstance(v, bytes):
            v = v.decode()
        try:
            out.append(str(int(float(v))))
        except (ValueError, TypeError):
            out.append(str(v).strip())
    return np.array(out, dtype=object)


# Compatibility alias for callers of _norm_seg_ids.
_norm_seg_ids = norm_seg_ids


def select_dist_matrix(mat, row_col_names, segs=None):
    """
    Take the requested segments out of the distance matrix.
    :param mat: [numpy array] raw distance matrix (n, n)
    :param row_col_names: [array] segment ids for the rows and columns
    :param segs: [list-like] None sorts all segments by id;
                 otherwise take the submatrix in segs order, with rows and
                 columns lined up one to one with segs
    :return: [tuple] (submatrix, matching segment ids)
    """
    mat = np.asarray(mat, dtype=np.float64)
    names = np.asarray(row_col_names)
    if segs is None:
        order = np.argsort(names, kind="stable")
        return mat[np.ix_(order, order)], names[order]
    pos = {k: i for i, k in enumerate(norm_seg_ids(names))}
    want = norm_seg_ids(segs)
    miss = [s for s in want if s not in pos]
    if miss:
        raise ValueError(f"{len(miss)} segments are not in the distance matrix, e.g. {miss[:5]}")
    idx = [pos[s] for s in want]
    return mat[np.ix_(idx, idx)], np.asarray(segs)


def prep_adj_matrix(infile, dist_type="upstream", dist_idx_name="rowcolnames",
                    segs=None, out_file=None, return_dist=False):
    """
    Process the adjacency matrix: a directed distance matrix, sliced first and
    then normalised so that each row sums to 1.
    Steps:
      1. Load the dist_type distance matrix and slice it by segs.
         Slicing comes first, so the mean, the standard deviation and the row
         normalisation below all use only the segments the model actually uses.
      2. inf / nan (no connection) become 0
      3. negate, so that closer segments get larger values
      4. standardise the non-zero entries, then sigmoid to (0, 1) weights
      5. add the self-loop I
      6. D^-1 (A + I): row normalisation, each row sums to 1
    :param infile: [str] path to the distance matrix .npz file
    :param dist_type: [str] "upstream" (default, directed) / "downstream" /
        "updown". A finite upstream[i, j] means j lies upstream of i, so with
        A @ q row i gathers upstream j, and information flows downstream.
    :param dist_idx_name: [str] name of index array in the .npz file
    :param segs: [list-like] the segments to use and their order; None sorts
        all segments by id
    :param out_file: [str] path to save the .npz file to
    :param return_dist: [bool] when True, also return the sliced raw distance
        matrix, with inf kept, for checking directions
    :return: [numpy array] processed adjacency matrix (n, n), each row sums to 1
             With return_dist=True, returns (A_hat, dist)
    """
    with np.load(infile, allow_pickle=True) as adj_matrices:
        if dist_type not in adj_matrices.files:
            raise KeyError(f"{infile} has no '{dist_type}', available: {adj_matrices.files}")
        dist, _ = select_dist_matrix(adj_matrices[dist_type],
                                     adj_matrices[dist_idx_name], segs=segs)

    adj = np.where(np.isfinite(dist), dist, 0.0)
    adj = -adj
    nz = adj != 0                                  # build the mask once, so entries that standardise to exactly 0 are not missed
    if nz.any():
        mean_adj = adj[nz].mean()
        std_adj = adj[nz].std()
        if not np.isfinite(std_adj) or std_adj == 0:
            std_adj = 1.0                          # single edge or identical distances: avoid dividing by 0, sigmoid(0) = 0.5
        adj[nz] = (adj[nz] - mean_adj) / std_adj
        adj[nz] = 1 / (1 + np.exp(-adj[nz]))

    I = np.eye(adj.shape[0])
    A_hat = adj + I
    D = np.sum(A_hat, axis=1)                      # D >= 1 because of the self-loop
    A_hat = A_hat / D[:, None]                     # same as diag(D^-1) @ A_hat, but avoids an N x N matrix product
    if out_file:
        np.savez_compressed(out_file, dist_matrix=A_hat)
    if return_dist:
        return A_hat, dist
    return A_hat
