#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
river_dl: the minimal implementation that rgcn_loo_ft.py needs.

    preproc_utils   prep_adj_matrix / select_dist_matrix / norm_seg_ids / to_month
    evaluate        metric_set / collect_fold_rows / summarize / summarize_final / summarize_local
    torch_utils     set_seed / masked_huber / make_optimizer
    postproc_utils  Tee / log
    compat          single import entry point for the four groups above

No submodule is imported here on purpose: torch is only needed once
torch_utils is used, which keeps `import river_dl` itself light.
"""
