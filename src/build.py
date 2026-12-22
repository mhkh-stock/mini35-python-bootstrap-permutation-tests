"""Build Mini #35 end to end (SAMPLE data): regenerate CSVs, run the 10
bootstrap / permutation lessons, write output CSVs, charts, guide
(MD + PDF) and outputs/summary.json.

Resampling is implemented from scratch in src/resampling.py (numpy only).
SciPy is used ONLY for the classical comparisons (t-tests, ANOVA,
Wilcoxon, OLS errors) so each lesson can show where the two agree or
differ.

Run: python3 src/build.py   then   python3 src/checks.py
"""
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_data
import resampling as rs
from common import ALPHA, BUSINESS, N_RESAMPLES, OUT, RAW, ROOT

B = N_RESAMPLES
LESSONS = [
    ("lesson_01_bootstrap_ci_mean", "Bootstrap CI for mean revenue per order",
     "How precisely do we know average order value?",
     "resample orders with replacement; percentile interval vs t interval"),
    ("lesson_02_bootstrap_ci_median", "Bootstrap CI for median revenue (skewed)",
     "What is the typical order, when big orders skew the mean?",
     "bootstrap median vs order-statistic (sign-test) interval"),
    ("lesson_03_percentile_basic_bca", "Percentile vs basic vs BCa intervals",
     "Does the interval method matter for skewed revenue?",
     "BCa bias correction z0 + jackknife acceleration, by hand"),
    ("lesson_04_permutation_two_sample", "Two-sample permutation test (channel)",
     "Do WhatsApp orders really beat Website orders?",
     "shuffle channel labels; Welch t-test comparison"),
    ("lesson_05_paired_sign_flip", "Paired sign-flip test (before/after)",
     "Did the loyalty programme lift customer spend?",
     "flip signs of paired differences; paired t + Wilcoxon comparison"),
    ("lesson_06_bootstrap_diff_ratio", "Bootstrap difference and ratio of means",
     "How big is the WhatsApp advantage, in PKR and as a ratio?",
     "independent within-group bootstrap; Welch + delta-method CIs"),
    ("lesson_07_permutation_anova", "Permutation ANOVA (3 channels)",
     "Do the three channels differ at all?",
     "shuffle labels, recompute F; classical ANOVA comparison"),
    ("lesson_08_correlation_permutation", "Correlation permutation test",
     "Is weekly ad spend really linked to weekly revenue?",
     "shuffle revenue against spend; t-transform + Fisher z comparison"),
    ("lesson_09_bootstrap_regression_slope", "Bootstrap regression slope CI",
     "What does one extra PKR of ad spend return?",
     "pairs bootstrap of OLS slope vs classical OLS standard error"),
    ("lesson_10_power_and_limits", "Power by simulation + when resampling fails",
     "How much data do we need, and when does resampling mislead?",
     "simulated power curves; small-n, dependence, heavy-tail demos"),
]
CHART_DATA = {}


def r2(x):
    return round(float(x), 2)


def r4(x):
    return round(float(x), 4)


def write_csv(slug, columns, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{slug}.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return {"rows": len(rows), "columns": columns}


def welch_ci(a, b, alpha=ALPHA):
    """Classical Welch CI for mean(b)-mean(a)."""
    diff = b.mean() - a.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    return diff, diff - tcrit * se, diff + tcrit * se, se, df


def main() -> int:
    counts = generate_data.generate()
    orders = pd.read_csv(RAW / "orders_SAMPLE.csv")
    paired = pd.read_csv(RAW / "paired_customers_SAMPLE.csv")
    weekly = pd.read_csv(RAW / "weekly_campaign_SAMPLE.csv")
    rev = orders["revenue_pkr"].to_numpy(float)
    website = orders.loc[orders.channel == "Website",
                         "revenue_pkr"].to_numpy(float)
    whatsapp = orders.loc[orders.channel == "WhatsApp",
                          "revenue_pkr"].to_numpy(float)
    marketplace = orders.loc[orders.channel == "Marketplace",
                             "revenue_pkr"].to_numpy(float)
    results = {}

    # ---------- Lesson 1: bootstrap CI for the mean ----------
    boot_mean = rs.bootstrap_mean(rev, B, seed=101)
    mean_rev, sd_rev, n = rev.mean(), rev.std(ddof=1), len(rev)
    pct = rs.percentile_ci(boot_mean)
    boot_se = boot_mean.std(ddof=1)
    norm = rs.normal_ci(mean_rev, boot_se)
    t_se = sd_rev / math.sqrt(n)
    tcrit = stats.t.ppf(1 - ALPHA / 2, n - 1)
    t_ci = (mean_rev - tcrit * t_se, mean_rev + tcrit * t_se)
    z_ci = rs.normal_ci(mean_rev, t_se)
    rows = []
    for method, se, ci in [("bootstrap_percentile", boot_se, pct),
                           ("bootstrap_normal_se", boot_se, norm),
                           ("classical_t", t_se, t_ci),
                           ("classical_normal_z", t_se, z_ci)]:
        rows.append({"method": method, "estimate_pkr": r2(mean_rev),
                     "se_pkr": r2(se), "ci_low_pkr": r2(ci[0]),
                     "ci_high_pkr": r2(ci[1]),
                     "ci_width_pkr": r2(ci[1] - ci[0])})
    meta1 = write_csv(LESSONS[0][0], list(rows[0]), rows)
    results[LESSONS[0][0]] = {
        "n_orders": n, "mean_revenue_pkr": r2(mean_rev),
        "sd_revenue_pkr": r2(sd_rev), "bootstrap_se_pkr": r2(boot_se),
        "classical_se_pkr": r2(t_se),
        "percentile_ci": [r2(pct[0]), r2(pct[1])],
        "t_ci": [r2(t_ci[0]), r2(t_ci[1])],
        "bootstrap_bias_pkr": r2(boot_mean.mean() - mean_rev)}
    CHART_DATA["boot_mean"] = (boot_mean, mean_rev, pct)

    # ---------- Lesson 2: bootstrap CI for the median ----------
    boot_med = rs.bootstrap_median(rev, B, seed=102)
    median_rev = float(np.median(rev))
    med_pct = rs.percentile_ci(boot_med)
    # Classical order-statistic (sign-test) CI for the median: choose
    # ranks from Binomial(n, 0.5) quantiles.
    k_lo = int(stats.binom.ppf(ALPHA / 2, n, 0.5))
    k_hi = int(stats.binom.ppf(1 - ALPHA / 2, n, 0.5))
    ordered = np.sort(rev)
    os_ci = (float(ordered[max(k_lo - 1, 0)]),
             float(ordered[min(k_hi - 1, n - 1)]))
    rows = [
        {"statistic": "median", "method": "bootstrap_percentile",
         "estimate_pkr": r2(median_rev), "ci_low_pkr": r2(med_pct[0]),
         "ci_high_pkr": r2(med_pct[1]),
         "ci_width_pkr": r2(med_pct[1] - med_pct[0])},
        {"statistic": "median", "method": "order_statistic_sign_test",
         "estimate_pkr": r2(median_rev), "ci_low_pkr": r2(os_ci[0]),
         "ci_high_pkr": r2(os_ci[1]),
         "ci_width_pkr": r2(os_ci[1] - os_ci[0])},
        {"statistic": "mean_for_contrast", "method": "bootstrap_percentile",
         "estimate_pkr": r2(mean_rev), "ci_low_pkr": r2(pct[0]),
         "ci_high_pkr": r2(pct[1]), "ci_width_pkr": r2(pct[1] - pct[0])},
    ]
    meta2 = write_csv(LESSONS[1][0], list(rows[0]), rows)
    results[LESSONS[1][0]] = {
        "median_revenue_pkr": r2(median_rev),
        "mean_revenue_pkr": r2(mean_rev),
        "mean_minus_median_pkr": r2(mean_rev - median_rev),
        "skewness": r4(stats.skew(rev)),
        "median_bootstrap_ci": [r2(med_pct[0]), r2(med_pct[1])],
        "median_order_statistic_ci": [r2(os_ci[0]), r2(os_ci[1])],
        "median_bootstrap_se_pkr": r2(boot_med.std(ddof=1))}

    # ---------- Lesson 3: percentile vs basic vs BCa ----------
    basic = rs.basic_ci(boot_mean, mean_rev)
    bca = rs.bca_ci(rev, boot_mean, mean_rev, lambda a: a.mean())
    rows = []
    for method, ci in [("percentile", pct), ("basic_pivotal", basic),
                       ("bca", (bca["ci_low"], bca["ci_high"])),
                       ("classical_t", t_ci)]:
        rows.append({"method": method, "estimate_pkr": r2(mean_rev),
                     "ci_low_pkr": r2(ci[0]), "ci_high_pkr": r2(ci[1]),
                     "ci_width_pkr": r2(ci[1] - ci[0]),
                     "ci_centre_pkr": r2((ci[0] + ci[1]) / 2),
                     "z0": r4(bca["z0"]) if method == "bca" else "",
                     "acceleration": (round(bca["acceleration"], 6)
                                      if method == "bca" else "")})
    meta3 = write_csv(LESSONS[2][0], list(rows[0]), rows)
    results[LESSONS[2][0]] = {
        "percentile_ci": [r2(pct[0]), r2(pct[1])],
        "basic_ci": [r2(basic[0]), r2(basic[1])],
        "bca_ci": [r2(bca["ci_low"]), r2(bca["ci_high"])],
        "bca_z0": r4(bca["z0"]),
        "bca_acceleration": round(bca["acceleration"], 6),
        "bca_alpha1": r4(bca["alpha1"]), "bca_alpha2": r4(bca["alpha2"]),
        "bca_centre_shift_vs_percentile_pkr": r2(
            (bca["ci_low"] + bca["ci_high"] - pct[0] - pct[1]) / 2)}

    # ---------- Lesson 4: two-sample permutation test ----------
    perm4 = rs.permutation_two_sample(website, whatsapp, B, seed=104)
    welch = stats.ttest_ind(whatsapp, website, equal_var=False)
    diff, w_lo, w_hi, w_se, w_df = welch_ci(website, whatsapp)
    rows = [
        {"method": "permutation_labels", "diff_pkr": r2(diff),
         "ci_low_pkr": "", "ci_high_pkr": "",
         "statistic": r2(diff), "p_value": r4(perm4["p_value"])},
        {"method": "welch_t_test", "diff_pkr": r2(diff),
         "ci_low_pkr": r2(w_lo), "ci_high_pkr": r2(w_hi),
         "statistic": r4(welch.statistic), "p_value": r4(welch.pvalue)},
    ]
    meta4 = write_csv(LESSONS[3][0], list(rows[0]), rows)
    results[LESSONS[3][0]] = {
        "n_website": len(website), "n_whatsapp": len(whatsapp),
        "mean_website_pkr": r2(website.mean()),
        "mean_whatsapp_pkr": r2(whatsapp.mean()),
        "observed_diff_pkr": r2(diff),
        "permutation_p": r4(perm4["p_value"]),
        "welch_t": r4(welch.statistic), "welch_df": r2(w_df),
        "welch_p": r4(welch.pvalue),
        "welch_ci": [r2(w_lo), r2(w_hi)],
        "null_sd_pkr": r2(perm4["null_stats"].std(ddof=1))}
    CHART_DATA["perm_null"] = (perm4["null_stats"], diff)

    # ---------- Lesson 5: paired sign-flip test ----------
    diffs = (paired["spend_after_pkr"]
             - paired["spend_before_pkr"]).to_numpy(float)
    flip = rs.paired_sign_flip(diffs, B, seed=105)
    paired_t = stats.ttest_rel(paired["spend_after_pkr"],
                               paired["spend_before_pkr"])
    wilc = stats.wilcoxon(diffs)
    d_se = diffs.std(ddof=1) / math.sqrt(len(diffs))
    d_tcrit = stats.t.ppf(1 - ALPHA / 2, len(diffs) - 1)
    rows = [
        {"method": "sign_flip_permutation",
         "mean_diff_pkr": r2(diffs.mean()), "ci_low_pkr": "",
         "ci_high_pkr": "", "statistic": r2(diffs.mean()),
         "p_value": r4(flip["p_value"])},
        {"method": "paired_t_test", "mean_diff_pkr": r2(diffs.mean()),
         "ci_low_pkr": r2(diffs.mean() - d_tcrit * d_se),
         "ci_high_pkr": r2(diffs.mean() + d_tcrit * d_se),
         "statistic": r4(paired_t.statistic),
         "p_value": r4(paired_t.pvalue)},
        {"method": "wilcoxon_signed_rank",
         "mean_diff_pkr": r2(diffs.mean()), "ci_low_pkr": "",
         "ci_high_pkr": "", "statistic": r2(wilc.statistic),
         "p_value": r4(wilc.pvalue)},
    ]
    meta5 = write_csv(LESSONS[4][0], list(rows[0]), rows)
    results[LESSONS[4][0]] = {
        "n_customers": len(diffs),
        "mean_before_pkr": r2(paired["spend_before_pkr"].mean()),
        "mean_after_pkr": r2(paired["spend_after_pkr"].mean()),
        "mean_diff_pkr": r2(diffs.mean()),
        "median_diff_pkr": r2(np.median(diffs)),
        "customers_up": int(np.sum(diffs > 0)),
        "sign_flip_p": r4(flip["p_value"]),
        "paired_t_p": r4(paired_t.pvalue),
        "wilcoxon_p": r4(wilc.pvalue)}

    # ---------- Lesson 6: bootstrap difference + ratio ----------
    boot6 = rs.bootstrap_two_sample(website, whatsapp, B, seed=106)
    diff_pct = rs.percentile_ci(boot6["diff"])
    ratio = whatsapp.mean() / website.mean()
    ratio_pct = rs.percentile_ci(boot6["ratio"])
    # Classical delta-method CI for the ratio, on the log scale.
    log_se = math.sqrt(website.var(ddof=1) / (len(website)
                                              * website.mean() ** 2)
                       + whatsapp.var(ddof=1) / (len(whatsapp)
                                                 * whatsapp.mean() ** 2))
    z = stats.norm.ppf(1 - ALPHA / 2)
    ratio_delta = (ratio * math.exp(-z * log_se),
                   ratio * math.exp(z * log_se))
    rows = [
        {"measure": "difference_whatsapp_minus_website_pkr",
         "method": "bootstrap_percentile", "estimate": r2(diff),
         "ci_low": r2(diff_pct[0]), "ci_high": r2(diff_pct[1])},
        {"measure": "difference_whatsapp_minus_website_pkr",
         "method": "welch_t", "estimate": r2(diff),
         "ci_low": r2(w_lo), "ci_high": r2(w_hi)},
        {"measure": "ratio_whatsapp_over_website",
         "method": "bootstrap_percentile", "estimate": r4(ratio),
         "ci_low": r4(ratio_pct[0]), "ci_high": r4(ratio_pct[1])},
        {"measure": "ratio_whatsapp_over_website",
         "method": "delta_method_log", "estimate": r4(ratio),
         "ci_low": r4(ratio_delta[0]), "ci_high": r4(ratio_delta[1])},
    ]
    meta6 = write_csv(LESSONS[5][0], list(rows[0]), rows)
    results[LESSONS[5][0]] = {
        "diff_pkr": r2(diff), "diff_bootstrap_ci": [r2(diff_pct[0]),
                                                    r2(diff_pct[1])],
        "diff_welch_ci": [r2(w_lo), r2(w_hi)],
        "ratio": r4(ratio),
        "ratio_bootstrap_ci": [r4(ratio_pct[0]), r4(ratio_pct[1])],
        "ratio_delta_ci": [r4(ratio_delta[0]), r4(ratio_delta[1])],
        "bootstrap_prob_diff_positive": r4(np.mean(boot6["diff"] > 0))}

    # ---------- Lesson 7: permutation ANOVA ----------
    groups = [website, whatsapp, marketplace]
    names = ["Website", "WhatsApp", "Marketplace"]
    perm7 = rs.permutation_anova(groups, B, seed=107)
    f_class = stats.f_oneway(*groups)
    rows = []
    for name, g in zip(names, groups):
        rows.append({"row_type": "group", "name": name, "n": len(g),
                     "mean_pkr": r2(g.mean()),
                     "median_pkr": r2(np.median(g)),
                     "sd_pkr": r2(g.std(ddof=1)),
                     "statistic_f": "", "p_value": ""})
    rows.append({"row_type": "test", "name": "permutation_anova", "n": n,
                 "mean_pkr": "", "median_pkr": "", "sd_pkr": "",
                 "statistic_f": r4(perm7["observed_f"]),
                 "p_value": r4(perm7["p_value"])})
    rows.append({"row_type": "test", "name": "classical_anova", "n": n,
                 "mean_pkr": "", "median_pkr": "", "sd_pkr": "",
                 "statistic_f": r4(f_class.statistic),
                 "p_value": r4(f_class.pvalue)})
    meta7 = write_csv(LESSONS[6][0], list(rows[0]), rows)
    grand = rev.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = float(np.sum((rev - grand) ** 2))
    results[LESSONS[6][0]] = {
        "group_means_pkr": {name: r2(g.mean())
                            for name, g in zip(names, groups)},
        "observed_f": r4(perm7["observed_f"]),
        "permutation_p": r4(perm7["p_value"]),
        "classical_f": r4(f_class.statistic),
        "classical_p": r4(f_class.pvalue),
        "eta_squared": r4(ss_between / ss_total)}

    # ---------- Lesson 8: correlation permutation ----------
    spend = weekly["ad_spend_pkr"].to_numpy(float)
    wrev = weekly["revenue_pkr"].to_numpy(float)
    perm8 = rs.permutation_correlation(spend, wrev, B, seed=108)
    r_obs = perm8["observed_r"]
    pear = stats.pearsonr(spend, wrev)
    spear = stats.spearmanr(spend, wrev)
    # Fisher z CI for r; pairs-bootstrap CI for r as a second check.
    fz = np.arctanh(r_obs)
    fz_se = 1 / math.sqrt(len(spend) - 3)
    fisher_ci = (float(np.tanh(fz - z * fz_se)),
                 float(np.tanh(fz + z * fz_se)))
    rng8 = np.random.default_rng(208)
    idx8 = rng8.integers(0, len(spend), size=(B, len(spend)))
    xb, yb = spend[idx8], wrev[idx8]
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    boot_r = (np.sum(xc * yc, axis=1)
              / np.sqrt(np.sum(xc ** 2, axis=1)
                        * np.sum(yc ** 2, axis=1)))
    boot_r_ci = rs.percentile_ci(boot_r)
    rows = [
        {"method": "permutation_shuffle_y", "correlation": r4(r_obs),
         "ci_low": "", "ci_high": "", "p_value": r4(perm8["p_value"])},
        {"method": "classical_t_transform", "correlation": r4(r_obs),
         "ci_low": r4(fisher_ci[0]), "ci_high": r4(fisher_ci[1]),
         "p_value": float(f"{pear.pvalue:.4g}")},
        {"method": "pairs_bootstrap_percentile", "correlation": r4(r_obs),
         "ci_low": r4(boot_r_ci[0]), "ci_high": r4(boot_r_ci[1]),
         "p_value": ""},
        {"method": "spearman_rank", "correlation": r4(spear.statistic),
         "ci_low": "", "ci_high": "",
         "p_value": float(f"{spear.pvalue:.4g}")},
    ]
    meta8 = write_csv(LESSONS[7][0], list(rows[0]), rows)
    results[LESSONS[7][0]] = {
        "n_weeks": len(spend), "pearson_r": r4(r_obs),
        "permutation_p": r4(perm8["p_value"]),
        "classical_p": float(f"{pear.pvalue:.4g}"),
        "fisher_ci": [r4(fisher_ci[0]), r4(fisher_ci[1])],
        "bootstrap_r_ci": [r4(boot_r_ci[0]), r4(boot_r_ci[1])],
        "spearman_rho": r4(spear.statistic)}

    # ---------- Lesson 9: bootstrap regression slope ----------
    boot_slope = rs.bootstrap_slope(spend, wrev, B, seed=109)
    slope = rs.ols_slope(spend, wrev)
    intercept = wrev.mean() - slope * spend.mean()
    slope_pct = rs.percentile_ci(boot_slope)
    slope_bca = rs.bca_ci(
        np.arange(len(spend)), boot_slope, slope,
        lambda idx: rs.ols_slope(spend[idx.astype(int)],
                                 wrev[idx.astype(int)]))
    lin = stats.linregress(spend, wrev)
    tcrit9 = stats.t.ppf(1 - ALPHA / 2, len(spend) - 2)
    ols_ci = (slope - tcrit9 * lin.stderr, slope + tcrit9 * lin.stderr)
    # Two-sided bootstrap p with (k+1)/(B+1) correction: never 0.
    boot_p = min(1.0, (2 * min(int(np.sum(boot_slope <= 0)),
                               int(np.sum(boot_slope >= 0))) + 1) / (B + 1))
    rows = [
        {"method": "pairs_bootstrap_percentile", "slope": r4(slope),
         "se": r4(boot_slope.std(ddof=1)), "ci_low": r4(slope_pct[0]),
         "ci_high": r4(slope_pct[1]), "p_value": r4(boot_p)},
        {"method": "pairs_bootstrap_bca", "slope": r4(slope),
         "se": r4(boot_slope.std(ddof=1)),
         "ci_low": r4(slope_bca["ci_low"]),
         "ci_high": r4(slope_bca["ci_high"]), "p_value": r4(boot_p)},
        {"method": "classical_ols_t", "slope": r4(slope),
         "se": r4(lin.stderr), "ci_low": r4(ols_ci[0]),
         "ci_high": r4(ols_ci[1]),
         "p_value": float(f"{lin.pvalue:.4g}")},
    ]
    meta9 = write_csv(LESSONS[8][0], list(rows[0]), rows)
    results[LESSONS[8][0]] = {
        "slope_pkr_per_pkr": r4(slope), "intercept_pkr": r2(intercept),
        "bootstrap_se": r4(boot_slope.std(ddof=1)),
        "ols_se": r4(lin.stderr),
        "bootstrap_percentile_ci": [r4(slope_pct[0]), r4(slope_pct[1])],
        "bootstrap_bca_ci": [r4(slope_bca["ci_low"]),
                             r4(slope_bca["ci_high"])],
        "ols_ci": [r4(ols_ci[0]), r4(ols_ci[1])],
        "r_squared": r4(lin.rvalue ** 2)}

    # ---------- Lesson 10: power by simulation + failure demos ----------
    rows10, power_grid = lesson10()
    meta10 = write_csv(LESSONS[9][0], list(rows10[0]), rows10)
    results[LESSONS[9][0]] = power_grid

    metas = [meta1, meta2, meta3, meta4, meta5, meta6, meta7, meta8,
             meta9, meta10]
    summary = {
        "headline": {
            "business": BUSINESS,
            "orders": n, "paired_customers": len(diffs),
            "campaign_weeks": len(spend),
            "resamples_per_lesson": B, "alpha": ALPHA,
            "mean_revenue_pkr": r2(mean_rev),
            "median_revenue_pkr": r2(median_rev),
            "whatsapp_minus_website_pkr": r2(diff),
            "whatsapp_website_ratio": r4(ratio),
            "loyalty_mean_lift_pkr": r2(diffs.mean()),
            "ad_spend_revenue_r": r4(r_obs),
            "slope_pkr_per_pkr": r4(slope),
        },
        "lessons": {slug: {"title": title, "question": q,
                           "concept": c, **meta,
                           "results": results[slug]}
                    for (slug, title, q, c), meta in zip(LESSONS, metas)},
        "raw_row_counts": counts,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    make_charts(summary)
    write_guide(summary)
    print(f"Built {len(LESSONS)} lessons, B={B}, "
          f"orders={n}, mean PKR {mean_rev:,.2f}")
    return 0


def _welch_power(n_per_group, effect_d, sims=2000, seed=110):
    """Simulated two-sided Welch t-test power, normal data, sd=1."""
    rng = np.random.default_rng(seed + n_per_group)
    a = rng.normal(0, 1, size=(sims, n_per_group))
    b = rng.normal(effect_d, 1, size=(sims, n_per_group))
    va = a.var(axis=1, ddof=1) / n_per_group
    vb = b.var(axis=1, ddof=1) / n_per_group
    t_stat = (b.mean(axis=1) - a.mean(axis=1)) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (n_per_group - 1)
                           + vb ** 2 / (n_per_group - 1))
    p = 2 * stats.t.sf(np.abs(t_stat), df)
    return float(np.mean(p < ALPHA))


def _coverage(draw_sample, true_mean, n, sims=600, boot=1000, seed=210):
    """Coverage of the 95% bootstrap percentile CI for the mean."""
    rng = np.random.default_rng(seed)
    covered = 0
    for _ in range(sims):
        sample = draw_sample(rng, n)
        idx = rng.integers(0, n, size=(boot, n))
        boot_means = sample[idx].mean(axis=1)
        lo, hi = np.quantile(boot_means, [0.025, 0.975])
        covered += bool(lo <= true_mean <= hi)
    return covered / sims


def lesson10():
    rows = []
    grid = {}
    for effect in (0.3, 0.5, 0.8):
        grid[str(effect)] = {}
        for n_pg in (20, 40, 60, 80, 120):
            power = _welch_power(n_pg, effect)
            grid[str(effect)][str(n_pg)] = r4(power)
            rows.append({"section": "power", "scenario": "welch_t_two_sample",
                         "n": n_pg, "effect_or_param": effect,
                         "estimate": r4(power),
                         "note": "simulated power, 2000 sims, alpha=0.05"})
    required = {}
    for effect in ("0.3", "0.5", "0.8"):
        hit = [int(n) for n, p in grid[effect].items() if p >= 0.8]
        required[effect] = min(hit) if hit else None
    CHART_DATA["power"] = grid

    # Failure demo 1: tiny sample from a skewed distribution.
    cov_small = _coverage(
        lambda rng, n: rng.lognormal(0.0, 1.0, size=n),
        true_mean=math.exp(0.5), n=8, seed=211)
    # Benchmark: same method, well-behaved data and n.
    cov_normal = _coverage(
        lambda rng, n: rng.normal(0, 1, size=n),
        true_mean=0.0, n=30, seed=212)
    # Failure demo 2: dependent (AR(1), rho=0.7) data, naive bootstrap
    # treats observations as independent and understates uncertainty.
    def ar1(rng, n, rho=0.7):
        e = rng.normal(0, math.sqrt(1 - rho ** 2), size=n)
        x = np.empty(n)
        x[0] = rng.normal(0, 1)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + e[i]
        return x
    cov_ar1 = _coverage(ar1, true_mean=0.0, n=60, seed=213)
    # Failure demo 3: heavy tails.  Cauchy has no finite mean; the
    # bootstrap SE of the mean swings wildly from sample to sample.
    rng = np.random.default_rng(214)
    ses_cauchy, ses_normal = [], []
    for _ in range(30):
        for draw, store in ((lambda: rng.standard_cauchy(50), ses_cauchy),
                            (lambda: rng.normal(0, 1, 50), ses_normal)):
            sample = draw()
            idx = rng.integers(0, 50, size=(1000, 50))
            store.append(sample[idx].mean(axis=1).std(ddof=1))
    cv_cauchy = float(np.std(ses_cauchy) / np.mean(ses_cauchy))
    cv_normal = float(np.std(ses_normal) / np.mean(ses_normal))

    demos = [
        ("small_n_skewed_coverage", 8, "lognormal sigma=1",
         cov_small, "95% percentile CI covers true mean this often; "
                    "below 0.95 = undercoverage at tiny n"),
        ("normal_benchmark_coverage", 30, "normal",
         cov_normal, "same method, well-behaved data: near 0.95"),
        ("dependent_ar1_naive_coverage", 60, "AR(1) rho=0.7",
         cov_ar1, "naive bootstrap ignores dependence: CI too narrow"),
        ("cauchy_bootstrap_se_cv", 50, "Cauchy",
         cv_cauchy, "CV of bootstrap SE across samples: unstable"),
        ("normal_bootstrap_se_cv", 50, "normal",
         cv_normal, "same quantity for normal data: stable"),
    ]
    for scenario, n_, param, est, note in demos:
        rows.append({"section": "failure_demo", "scenario": scenario,
                     "n": n_, "effect_or_param": param,
                     "estimate": r4(est), "note": note})
    summary10 = {"power_grid": grid,
                 "required_n_per_group_for_80pct_power": required,
                 "small_n_skewed_coverage": r4(cov_small),
                 "normal_benchmark_coverage": r4(cov_normal),
                 "dependent_ar1_naive_coverage": r4(cov_ar1),
                 "cauchy_bootstrap_se_cv": r4(cv_cauchy),
                 "normal_bootstrap_se_cv": r4(cv_normal)}
    return rows, summary10


def make_charts(summary):
    # Chart 1: bootstrap distribution of mean revenue + percentile CI.
    boot, mean_rev, pct = CHART_DATA["boot_mean"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(boot, bins=50, color="#2e6f8e", alpha=0.85)
    ax.axvline(mean_rev, color="#c0392b", lw=2,
               label=f"sample mean PKR {mean_rev:,.0f}")
    for edge in pct:
        ax.axvline(edge, color="#e67e22", lw=2, ls="--")
    ax.axvline(pct[0], color="#e67e22", lw=2, ls="--",
               label=f"95% percentile CI [{pct[0]:,.0f}, {pct[1]:,.0f}]")
    ax.set_xlabel("Bootstrap mean revenue per order (PKR)")
    ax.set_ylabel("Resamples")
    ax.set_title("Lesson 1 — Bootstrap distribution of mean revenue "
                 "(10,000 resamples, SAMPLE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "chart_bootstrap_mean.png", dpi=150)
    plt.close(fig)

    # Chart 2: permutation null distribution vs observed difference.
    null, diff = CHART_DATA["perm_null"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(null, bins=50, color="#7f8c8d", alpha=0.85,
            label="null: label-shuffled differences")
    ax.axvline(diff, color="#c0392b", lw=2,
               label=f"observed diff PKR {diff:,.0f}")
    ax.axvline(-diff, color="#c0392b", lw=1, ls=":")
    ax.set_xlabel("WhatsApp minus Website mean revenue (PKR)")
    ax.set_ylabel("Permutations")
    ax.set_title("Lesson 4 — Permutation null distribution "
                 "(10,000 shuffles, SAMPLE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "chart_permutation_null.png", dpi=150)
    plt.close(fig)

    # Chart 3: simulated power curves.
    grid = CHART_DATA["power"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for effect, series in grid.items():
        ns = [int(n) for n in series]
        ax.plot(ns, [series[str(n)] for n in ns], marker="o",
                label=f"effect size d = {effect}")
    ax.axhline(0.8, color="#c0392b", ls="--", lw=1.5,
               label="80% power target")
    ax.set_xlabel("Orders per group")
    ax.set_ylabel("Simulated power (Welch t, alpha = 0.05)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Lesson 10 — Power by simulation (2,000 sims per point)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "chart_power_curves.png", dpi=150)
    plt.close(fig)


def _fmt(x):
    return f"{x:,.2f}" if isinstance(x, float) else f"{x:,}"


def write_guide(summary):
    h = summary["headline"]
    L = {slug: v["results"] for slug, v in summary["lessons"].items()}
    l1 = L["lesson_01_bootstrap_ci_mean"]
    l2 = L["lesson_02_bootstrap_ci_median"]
    l3 = L["lesson_03_percentile_basic_bca"]
    l4 = L["lesson_04_permutation_two_sample"]
    l5 = L["lesson_05_paired_sign_flip"]
    l6 = L["lesson_06_bootstrap_diff_ratio"]
    l7 = L["lesson_07_permutation_anova"]
    l8 = L["lesson_08_correlation_permutation"]
    l9 = L["lesson_09_bootstrap_regression_slope"]
    l10 = L["lesson_10_power_and_limits"]
    req = l10["required_n_per_group_for_80pct_power"]
    lines = [
        "# Bootstrap & Permutation Tests — Guide (Mini #35)",
        "",
        "**SAMPLE / DEMO data only.** Quetta Dry Fruits Online is a "
        "fictional business invented for this pack; no real client work "
        "is claimed. Every number below comes from "
        "`outputs/summary.json` and is recomputed independently by "
        "`src/checks.py`.",
        "",
        f"Data: {h['orders']} orders (Website / WhatsApp / Marketplace), "
        f"{h['paired_customers']} paired customers before/after a "
        f"loyalty programme, {h['campaign_weeks']} weeks of ad spend vs "
        f"revenue. Each lesson uses {h['resamples_per_lesson']:,} "
        "resamples/permutations with fixed seeds, implemented from "
        "scratch in `src/resampling.py` (numpy only); SciPy appears "
        "only for the classical comparisons.",
        "",
        "## 1. Bootstrap CI for mean revenue per order",
        f"Mean revenue PKR {_fmt(l1['mean_revenue_pkr'])} over "
        f"{l1['n_orders']} orders. Bootstrap percentile 95% CI "
        f"[{_fmt(l1['percentile_ci'][0])}, {_fmt(l1['percentile_ci'][1])}]; "
        f"classical t CI [{_fmt(l1['t_ci'][0])}, {_fmt(l1['t_ci'][1])}]. "
        f"Bootstrap SE PKR {_fmt(l1['bootstrap_se_pkr'])} vs classical "
        f"SE PKR {_fmt(l1['classical_se_pkr'])} — at n=240 they agree "
        "closely, which is itself the lesson: the bootstrap earns its "
        "keep when formulas do not exist (median, ratio, slope), not "
        "by contradicting t intervals on large samples.",
        "",
        "## 2. Bootstrap CI for the median (skewed revenue)",
        f"Median PKR {_fmt(l2['median_revenue_pkr'])} vs mean PKR "
        f"{_fmt(l2['mean_revenue_pkr'])} (skewness {l2['skewness']}). "
        f"Bootstrap median CI [{_fmt(l2['median_bootstrap_ci'][0])}, "
        f"{_fmt(l2['median_bootstrap_ci'][1])}]; classical "
        f"order-statistic CI "
        f"[{_fmt(l2['median_order_statistic_ci'][0])}, "
        f"{_fmt(l2['median_order_statistic_ci'][1])}]. The median is "
        "the honest 'typical order'; the mean is pulled up by bulk "
        "orders and should not be quoted as typical.",
        "",
        "## 3. Percentile vs basic vs BCa",
        f"Percentile [{_fmt(l3['percentile_ci'][0])}, "
        f"{_fmt(l3['percentile_ci'][1])}], basic "
        f"[{_fmt(l3['basic_ci'][0])}, {_fmt(l3['basic_ci'][1])}], BCa "
        f"[{_fmt(l3['bca_ci'][0])}, {_fmt(l3['bca_ci'][1])}] "
        f"(z0 = {l3['bca_z0']}, acceleration = "
        f"{l3['bca_acceleration']}). BCa shifts the interval centre by "
        f"PKR {_fmt(l3['bca_centre_shift_vs_percentile_pkr'])} versus "
        "percentile, correcting for bias and skewness in the bootstrap "
        "distribution. BCa is the better default for skewed means; "
        "percentile is simpler and fine at large n.",
        "",
        "## 4. Two-sample permutation test (WhatsApp vs Website)",
        f"WhatsApp mean PKR {_fmt(l4['mean_whatsapp_pkr'])} vs Website "
        f"PKR {_fmt(l4['mean_website_pkr'])}: difference PKR "
        f"{_fmt(l4['observed_diff_pkr'])}. Permutation p = "
        f"{l4['permutation_p']}; Welch t p = {l4['welch_p']}. Both "
        "reject 'no difference' — the permutation test needs no "
        "normality assumption, only exchangeability of labels under "
        "the null.",
        "",
        "## 5. Paired sign-flip test (loyalty programme)",
        f"Mean lift PKR {_fmt(l5['mean_diff_pkr'])} per customer "
        f"(median {_fmt(l5['median_diff_pkr'])}; {l5['customers_up']} "
        f"of {l5['n_customers']} customers spent more). Sign-flip "
        f"p = {l5['sign_flip_p']}, paired t p = {l5['paired_t_p']}, "
        f"Wilcoxon p = {l5['wilcoxon_p']}. Pairing removes "
        "between-customer variation; all three methods agree the "
        "lift is real in this SAMPLE.",
        "",
        "## 6. Bootstrap difference and ratio of means",
        f"Difference PKR {_fmt(l6['diff_pkr'])}, bootstrap CI "
        f"[{_fmt(l6['diff_bootstrap_ci'][0])}, "
        f"{_fmt(l6['diff_bootstrap_ci'][1])}] (Welch "
        f"[{_fmt(l6['diff_welch_ci'][0])}, "
        f"{_fmt(l6['diff_welch_ci'][1])}]). Ratio "
        f"{l6['ratio']}x, bootstrap CI "
        f"[{l6['ratio_bootstrap_ci'][0]}, {l6['ratio_bootstrap_ci'][1]}] "
        f"vs delta-method [{l6['ratio_delta_ci'][0]}, "
        f"{l6['ratio_delta_ci'][1]}]. The ratio has no simple exact "
        "classical interval — the bootstrap handles it directly.",
        "",
        "## 7. Permutation ANOVA (3 channels)",
        f"Group means: " + ", ".join(
            f"{k} PKR {_fmt(v)}" for k, v in
            l7["group_means_pkr"].items())
        + f". F = {l7['observed_f']}, permutation p = "
        f"{l7['permutation_p']}, classical ANOVA p = "
        f"{l7['classical_p']}, eta-squared = {l7['eta_squared']}. "
        "The omnibus test says channels differ; Lesson 4/6 locate "
        "the difference (WhatsApp).",
        "",
        "## 8. Correlation permutation test (ad spend vs revenue)",
        f"Pearson r = {l8['pearson_r']} over {l8['n_weeks']} weeks; "
        f"permutation p = {l8['permutation_p']} (the smallest "
        "reportable value at 10,000 permutations with the (k+1)/(B+1) "
        f"correction), classical p = {l8['classical_p']}, Fisher CI "
        f"[{l8['fisher_ci'][0]}, {l8['fisher_ci'][1]}], bootstrap CI "
        f"[{l8['bootstrap_r_ci'][0]}, {l8['bootstrap_r_ci'][1]}], "
        f"Spearman rho = {l8['spearman_rho']}.",
        "",
        "## 9. Bootstrap regression slope CI",
        f"Slope PKR {l9['slope_pkr_per_pkr']} revenue per PKR 1 of ad "
        f"spend (intercept PKR {_fmt(l9['intercept_pkr'])}, "
        f"R-squared {l9['r_squared']}). Pairs-bootstrap percentile CI "
        f"[{l9['bootstrap_percentile_ci'][0]:.4f}, "
        f"{l9['bootstrap_percentile_ci'][1]:.4f}], BCa "
        f"[{l9['bootstrap_bca_ci'][0]:.4f}, "
        f"{l9['bootstrap_bca_ci'][1]:.4f}], "
        f"classical OLS CI [{l9['ols_ci'][0]:.4f}, "
        f"{l9['ols_ci'][1]:.4f}]. "
        "Pairs bootstrap makes no homoscedasticity assumption; here "
        "it closely matches OLS, suggesting the classical SE is not "
        "badly wrong on this SAMPLE.",
        "",
        "## 10. Power by simulation + when resampling fails",
        f"Simulated Welch-t power: 80% power needs about "
        f"{req['0.8']} orders/group at d=0.8, {req['0.5']} at d=0.5, "
        f"and {req['0.3'] or 'more than 120'} at d=0.3 (grid up to "
        "120/group). Honest limits, measured not asserted: 95% "
        f"bootstrap percentile CI coverage is "
        f"{l10['small_n_skewed_coverage']:.4f} at n=8 from a skewed "
        f"lognormal (undercoverage), "
        f"{l10['normal_benchmark_coverage']:.4f} for normal data at "
        f"n=30, and only {l10['dependent_ar1_naive_coverage']:.4f} "
        "under AR(1) "
        "dependence (rho=0.7) with a naive bootstrap — dependence "
        "needs block resampling. With Cauchy heavy tails the "
        "bootstrap SE of the mean has coefficient of variation "
        f"{l10['cauchy_bootstrap_se_cv']:.4f} across samples vs "
        f"{l10['normal_bootstrap_se_cv']:.4f} for normal data: the "
        "mean "
        "itself is the wrong statistic there; use the median.",
        "",
        "## Honest limits",
        "- SAMPLE teaching data with planted effects; methods, not "
        "amounts, are the point.",
        "- Permutation tests assume exchangeability; bootstrap assumes "
        "the sample represents the population and observations are "
        "independent (Lesson 10 measures what breaks otherwise).",
        "- Monte Carlo error: p-values near 0.05 carry simulation "
        "noise of roughly sqrt(p(1-p)/B); seeds are fixed so results "
        "reproduce exactly.",
    ]
    guide_md = "\n".join(lines) + "\n"
    (OUT / "bootstrap_permutation_guide.md").write_text(
        guide_md, encoding="utf-8")
    write_guide_pdf(lines)


def write_guide_pdf(lines):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate,
                                    Spacer)
    styles = getSampleStyleSheet()
    story = []
    for line in lines:
        if line.startswith("# "):
            story.append(Paragraph(line[2:], styles["Title"]))
        elif line.startswith("## "):
            story.append(Paragraph(line[3:], styles["Heading2"]))
        elif line.startswith("- "):
            story.append(Paragraph(line, styles["Normal"]))
        elif line.strip():
            text = (line.replace("**", "").replace("`", ""))
            story.append(Paragraph(text, styles["Normal"]))
            story.append(Spacer(1, 3 * mm))
    for chart in ("chart_bootstrap_mean.png", "chart_permutation_null.png",
                  "chart_power_curves.png"):
        story.append(Image(str(OUT / chart), width=160 * mm,
                           height=90 * mm))
        story.append(Spacer(1, 4 * mm))
    doc = SimpleDocTemplate(str(OUT / "bootstrap_permutation_guide.pdf"),
                            pagesize=A4,
                            title="Bootstrap & Permutation Tests Guide "
                                  "(Mini #35, SAMPLE)",
                            author="Muhammad Hashir")
    doc.build(story)


if __name__ == "__main__":
    raise SystemExit(main())
