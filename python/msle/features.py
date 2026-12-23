"""Stationary bar features. Salvaged: Garman-Klass from the NIFTY engine."""
import math

import numpy as np

GK_K = 2.0 * math.log(2.0) - 1.0


def garman_klass(o, h, l, c):
    """Per-bar Garman-Klass variance: 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2. Average over N bars for sigma^2."""
    o, h, l, c = (np.asarray(x, dtype=np.float64) for x in (o, h, l, c))
    return 0.5 * np.log(h / l) ** 2 - GK_K * np.log(c / o) ** 2
