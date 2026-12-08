#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run logging.

Tee     write to the log file and to the terminal at the same time
log     print one line with an immediate flush, so the log matches the screen
"""
import sys


class Tee:
    """Write to a log file and to standard output at the same time."""

    def __init__(self, path):
        self.f = open(path, 'a', buffering=1)
        self.o = sys.__stdout__

    def write(self, s):
        self.f.write(s)
        self.o.write(s)

    def flush(self):
        self.f.flush()
        self.o.flush()


def log(msg=''):
    """Print immediately so the log file is written in real time."""
    print(msg, flush=True)
