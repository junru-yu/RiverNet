#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Single import entry point for the package.

The helper functions live in the package modules, grouped by purpose, and this
file only re-exports them so that a script can pull everything in with one line:

    from river_dl.compat import ...

    river_dl.preproc_utils   norm_seg_ids, to_month
    river_dl.evaluate        metric_set, collect_fold_rows,
                             summarize, summarize_final, summarize_local
    river_dl.torch_utils     set_seed, masked_huber, make_optimizer
    river_dl.postproc_utils  Tee, log

Each function is implemented exactly once, in one of the four modules above,
and nothing is duplicated here.
"""
from river_dl.preproc_utils import norm_seg_ids, to_month
from river_dl.evaluate import (collect_fold_rows, metric_set, summarize,
                               summarize_final, summarize_local)
from river_dl.torch_utils import masked_huber, make_optimizer, set_seed
from river_dl.postproc_utils import Tee, log

__all__ = [
    'Tee', 'log', 'set_seed', 'norm_seg_ids', 'to_month', 'metric_set',
    'masked_huber', 'make_optimizer', 'collect_fold_rows', 'summarize',
    'summarize_final', 'summarize_local',
]
