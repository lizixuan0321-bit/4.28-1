import numpy as np
from scipy import stats


class Meter:
    """Tracks running average and 95% confidence interval."""

    def __init__(self):
        self.acc = []
        self.sum = 0.0
        self.count = 0

    def update(self, val):
        self.acc.append(val)
        self.sum += val
        self.count += 1

    def avg(self):
        if self.count == 0:
            return 0.0
        return self.sum / self.count

    def confidence_interval(self):
        if len(self.acc) < 2:
            return 0.0
        n = len(self.acc)
        se = stats.sem(self.acc)
        h = se * stats.t.ppf((1 + 0.95) / 2.0, n - 1)
        return h
