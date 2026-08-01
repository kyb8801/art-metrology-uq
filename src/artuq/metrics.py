"""Evaluation metrics for uncertainty quantification.

These score *how good an uncertainty estimate was*, not how good the
point estimate was.  Both are "lower is better".
"""

import numpy as np


def aurc(confidence, correct):
    """Area Under the Risk-Coverage curve (lower is better).

    Sorts predictions from most- to least-confident and, at every
    coverage level, measures the error rate among the predictions kept.
    A model whose confidence is well calibrated puts its mistakes at the
    low-confidence end, which drives the area down.

    Parameters
    ----------
    confidence : array_like
        Per-sample confidence score.  Higher = more confident.
    correct : array_like
        Per-sample 0/1 indicator; 1 if the prediction was correct.

    Returns
    -------
    float
    """
    confidence, correct = np.asarray(confidence), np.asarray(correct)
    if confidence.shape != correct.shape:
        raise ValueError("confidence and correct must have the same shape")
    n = len(confidence)
    order = np.argsort(-confidence)
    err = (1 - correct)[order]
    return float((np.cumsum(err) / np.arange(1, n + 1)).mean())


def winkler(y_true, lower, upper, alpha=0.1):
    """Winkler interval score (lower is better).

    Charges every interval for its width, then adds a penalty of
    ``2 / alpha`` per unit of miss whenever the truth falls outside.
    A narrow interval only pays off if it actually contains the
    truth, so the score cannot be gamed by reporting an interval
    that is either absurdly wide or dishonestly tight.

    Parameters
    ----------
    y_true : array_like
        Observed values.
    lower, upper : array_like
        Endpoints of the predicted interval, same shape as `y_true`.
    alpha : float, optional
        Miscoverage level the interval was built for; intended
        coverage is ``1 - alpha``.  Default 0.1, i.e. 90 % intervals.

    Returns
    -------
    float
        Mean score across samples, in the same unit as `y_true`.
    """
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    if not (y_true.shape == lower.shape == upper.shape):
        raise ValueError("y_true, lower and upper must have the same shape")
    width = upper - lower
    pen_low = np.where(y_true < lower, (2 / alpha) * (lower - y_true), 0)
    pen_high = np.where(y_true > upper, (2 / alpha) * (y_true - upper), 0)
    return float((width + pen_low + pen_high).mean())
