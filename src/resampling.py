"""Core bootstrap / permutation machinery, implemented from scratch.

Only numpy (random generation + arithmetic) and the standard library
(``statistics.NormalDist`` for normal quantiles) are used here.  SciPy is
deliberately NOT used in this module: it appears only in ``build.py`` for
the classical comparisons (t-tests, ANOVA, OLS standard errors), so the
resampling results are an independent implementation, not a wrapper.

Conventions
-----------
* Every function takes an explicit ``seed`` and builds its own
  ``numpy.random.Generator`` -- same seed, same answer, every run.
* Permutation / sign-flip p-values use the standard Monte Carlo
  correction ``(1 + #{|stat*| >= |stat_obs|}) / (B + 1)`` so a p-value
  is never reported as exactly 0 from a finite simulation.
* Two-sided tests throughout unless a function says otherwise.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_NORM = NormalDist()


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ----------------------------------------------------------------------
# Bootstrap distributions and confidence intervals
# ----------------------------------------------------------------------
def bootstrap_stats(x, stat_fn, n_resamples: int = 10_000,
                    seed: int = 1) -> np.ndarray:
    """Bootstrap distribution of ``stat_fn`` for a 1-D sample ``x``.

    ``stat_fn`` must accept a 2-D array (resamples x n) and reduce along
    axis 1, e.g. ``lambda a: a.mean(axis=1)``.  Vectorised: one index
    matrix draw, no Python loop over resamples.
    """
    x = np.asarray(x, dtype=float)
    rng = _rng(seed)
    idx = rng.integers(0, len(x), size=(n_resamples, len(x)))
    return np.asarray(stat_fn(x[idx]), dtype=float)


def bootstrap_mean(x, n_resamples: int = 10_000, seed: int = 1) -> np.ndarray:
    return bootstrap_stats(x, lambda a: a.mean(axis=1), n_resamples, seed)


def bootstrap_median(x, n_resamples: int = 10_000, seed: int = 1) -> np.ndarray:
    return bootstrap_stats(x, lambda a: np.median(a, axis=1),
                           n_resamples, seed)


def percentile_ci(boot: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile interval: central (1-alpha) of the bootstrap dist."""
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def basic_ci(boot: np.ndarray, estimate: float,
             alpha: float = 0.05) -> tuple[float, float]:
    """Basic (pivotal / reverse-percentile) interval.

    Reflects the bootstrap quantiles around the point estimate:
    [2*est - q_{1-a/2}, 2*est - q_{a/2}].  Corrects first-order bias
    in the opposite direction to the percentile interval.
    """
    q_lo, q_hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(2 * estimate - q_hi), float(2 * estimate - q_lo)


def jackknife_stats(x, stat_fn) -> np.ndarray:
    """Leave-one-out values of a scalar statistic (stat_fn: 1-D -> float)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    return np.array([stat_fn(np.delete(x, i)) for i in range(n)], dtype=float)


def bca_ci(x, boot: np.ndarray, estimate: float, stat_fn,
           alpha: float = 0.05) -> dict:
    """Bias-corrected and accelerated (BCa) interval, by hand.

    z0  = Phi^-1( #{boot < estimate} / B )          (bias correction)
    a   = sum((jack_mean - jack_i)^3)
          / (6 * [sum((jack_mean - jack_i)^2)]^1.5) (acceleration,
          from jackknife values of the statistic)
    Adjusted quantile levels:
        alpha1 = Phi( z0 + (z0 + z_{a/2})   / (1 - a*(z0 + z_{a/2})) )
        alpha2 = Phi( z0 + (z0 + z_{1-a/2}) / (1 - a*(z0 + z_{1-a/2})) )
    The interval is then [q_alpha1(boot), q_alpha2(boot)].
    """
    boot = np.asarray(boot, dtype=float)
    prop_below = float(np.mean(boot < estimate))
    # Guard the degenerate cases so z0 stays finite; they cannot occur
    # for a non-constant sample with B >= 100 in practice.
    prop_below = min(max(prop_below, 0.5 / len(boot)),
                     1 - 0.5 / len(boot))
    z0 = _NORM.inv_cdf(prop_below)

    jack = jackknife_stats(x, stat_fn)
    jack_mean = jack.mean()
    diffs = jack_mean - jack
    denom = 6.0 * (np.sum(diffs ** 2) ** 1.5)
    accel = float(np.sum(diffs ** 3) / denom) if denom != 0 else 0.0

    def adjusted_level(z_alpha: float) -> float:
        return _NORM.cdf(z0 + (z0 + z_alpha) / (1 - accel * (z0 + z_alpha)))

    a1 = adjusted_level(_NORM.inv_cdf(alpha / 2))
    a2 = adjusted_level(_NORM.inv_cdf(1 - alpha / 2))
    lo, hi = np.quantile(boot, [a1, a2])
    return {"ci_low": float(lo), "ci_high": float(hi), "z0": float(z0),
            "acceleration": accel, "alpha1": float(a1),
            "alpha2": float(a2), "prop_below": prop_below}


def normal_ci(estimate: float, se: float,
              alpha: float = 0.05) -> tuple[float, float]:
    z = _NORM.inv_cdf(1 - alpha / 2)
    return estimate - z * se, estimate + z * se


# ----------------------------------------------------------------------
# Permutation tests
# ----------------------------------------------------------------------
def _mc_pvalue(null_stats: np.ndarray, observed: float) -> float:
    """Two-sided Monte Carlo p with the (k+1)/(B+1) correction."""
    k = int(np.sum(np.abs(null_stats) >= abs(observed)))
    return (k + 1) / (len(null_stats) + 1)


def permutation_two_sample(a, b, n_permutations: int = 10_000,
                           seed: int = 1) -> dict:
    """Two-sample permutation test for mean(b) - mean(a).

    Labels are shuffled over the pooled sample; the null distribution
    is the difference in means under random re-labelling.  Valid under
    exchangeability (identical distributions under H0) with no normality
    assumption.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    pooled = np.concatenate([a, b])
    n_a = len(a)
    observed = float(b.mean() - a.mean())
    rng = _rng(seed)
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(pooled)
        null[i] = perm[n_a:].mean() - perm[:n_a].mean()
    return {"observed_diff": observed, "null_stats": null,
            "p_value": _mc_pvalue(null, observed)}


def paired_sign_flip(diffs, n_permutations: int = 10_000,
                     seed: int = 1) -> dict:
    """Paired permutation (sign-flip) test on within-pair differences.

    Under H0 (no effect) each difference is as likely +d as -d, so
    flipping random signs gives the null distribution of the mean
    difference.  Vectorised with a sign matrix.
    """
    d = np.asarray(diffs, dtype=float)
    observed = float(d.mean())
    rng = _rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, len(d)))
    null = (signs * d).mean(axis=1)
    return {"observed_mean_diff": observed, "null_stats": null,
            "p_value": _mc_pvalue(null, observed)}


def f_statistic(groups: list[np.ndarray]) -> float:
    """One-way ANOVA F statistic, computed from sums of squares."""
    groups = [np.asarray(g, dtype=float) for g in groups]
    all_vals = np.concatenate(groups)
    grand = all_vals.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_within = sum(np.sum((g - g.mean()) ** 2) for g in groups)
    df_between = len(groups) - 1
    df_within = len(all_vals) - len(groups)
    if ss_within == 0:
        return math.inf if ss_between > 0 else 0.0
    return float((ss_between / df_between) / (ss_within / df_within))


def permutation_anova(groups, n_permutations: int = 10_000,
                      seed: int = 1) -> dict:
    """Permutation ANOVA: shuffle group labels, recompute F each time.

    F is always >= 0, so the p-value is the upper tail:
    (1 + #{F* >= F_obs}) / (B + 1).
    """
    groups = [np.asarray(g, dtype=float) for g in groups]
    sizes = [len(g) for g in groups]
    pooled = np.concatenate(groups)
    observed_f = f_statistic(groups)
    rng = _rng(seed)
    null = np.empty(n_permutations)
    bounds = np.cumsum([0] + sizes)
    for i in range(n_permutations):
        perm = rng.permutation(pooled)
        shuffled = [perm[bounds[j]:bounds[j + 1]]
                    for j in range(len(groups))]
        null[i] = f_statistic(shuffled)
    k = int(np.sum(null >= observed_f))
    return {"observed_f": observed_f, "null_stats": null,
            "p_value": (k + 1) / (n_permutations + 1)}


def pearson_r(x, y) -> float:
    """Pearson correlation from first principles."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xc, yc = x - x.mean(), y - y.mean()
    denom = math.sqrt(float(np.sum(xc ** 2) * np.sum(yc ** 2)))
    return float(np.sum(xc * yc) / denom) if denom else 0.0


def permutation_correlation(x, y, n_permutations: int = 10_000,
                            seed: int = 1) -> dict:
    """Permutation test for Pearson r: shuffle y against fixed x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    observed = pearson_r(x, y)
    rng = _rng(seed)
    # r is a monotone function of sum(xc * y_perm) because the permuted
    # y keeps the same mean and sum of squares -- vectorise on that.
    xc = x - x.mean()
    denom = math.sqrt(float(np.sum(xc ** 2) *
                            np.sum((y - y.mean()) ** 2)))
    idx = np.argsort(rng.random((n_permutations, len(y))), axis=1)
    null = (y[idx] @ xc) / denom
    return {"observed_r": observed, "null_stats": null,
            "p_value": _mc_pvalue(null, observed)}


# ----------------------------------------------------------------------
# Two-sample bootstrap (difference and ratio) and regression slope
# ----------------------------------------------------------------------
def bootstrap_two_sample(a, b, n_resamples: int = 10_000,
                         seed: int = 1) -> dict:
    """Independent bootstrap of mean(b)-mean(a) and mean(b)/mean(a).

    Each group is resampled within itself (the groups are independent
    samples, so there is no pairing to preserve).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = _rng(seed)
    idx_a = rng.integers(0, len(a), size=(n_resamples, len(a)))
    idx_b = rng.integers(0, len(b), size=(n_resamples, len(b)))
    means_a = a[idx_a].mean(axis=1)
    means_b = b[idx_b].mean(axis=1)
    return {"diff": means_b - means_a, "ratio": means_b / means_a,
            "means_a": means_a, "means_b": means_b}


def ols_slope(x, y) -> float:
    """OLS slope of y on x from first principles."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xc = x - x.mean()
    return float(np.sum(xc * (y - y.mean())) / np.sum(xc ** 2))


def bootstrap_slope(x, y, n_resamples: int = 10_000,
                    seed: int = 1) -> np.ndarray:
    """Pairs bootstrap of the OLS slope: resample (x, y) rows together.

    Pairs (case) resampling makes no homoscedasticity assumption,
    unlike the classical OLS standard error.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    rng = _rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    xb, yb = x[idx], y[idx]
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    return np.sum(xc * yc, axis=1) / np.sum(xc ** 2, axis=1)
