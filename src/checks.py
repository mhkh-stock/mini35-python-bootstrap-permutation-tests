"""Independent checks for Mini #35 -- Bootstrap & Permutation Tests (SAMPLE).

Three layers, none of which trusts build.py:
1. Known-answer tests of src/resampling.py (identical groups -> p = 1,
   constant data -> degenerate CI, exact enumeration of small
   permutation / sign-flip distributions vs Monte Carlo, hand-computed
   F / slope / correlation / jackknife / BCa pieces).
2. Simulation validity on known distributions (bootstrap CI coverage,
   permutation test size under H0, power sanity).
3. Every lesson headline recomputed from the raw SAMPLE CSVs in pure
   Python (csv + statistics); resampling quantities recomputed with
   DIFFERENT seeds and compared within Monte Carlo tolerance.
Plus README/guide <-> summary consistency, LICENSE identity and
artefact sanity.

Run: python3 src/checks.py   (exit 0 = all checks pass)
"""
import csv
import hashlib
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resampling as rs
from common import OUT, RAW, ROOT

PASSED, FAILED = 0, []


def check(name, ok, detail=""):
    global PASSED
    if ok:
        PASSED += 1
        print(f"PASS {name}")
    else:
        FAILED.append(name)
        print(f"FAIL {name} {detail}")


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    summary = json.loads((OUT / "summary.json").read_text())
    h = summary["headline"]
    L = {slug: v["results"] for slug, v in summary["lessons"].items()}

    # ================= 1. known-answer tests =================
    # Constant data: every bootstrap statistic is the constant.
    boot_const = rs.bootstrap_mean([7.5] * 20, 500, seed=1)
    check("constant data bootstrap all equal",
          bool(np.all(boot_const == 7.5)))
    check("constant data percentile CI degenerate",
          rs.percentile_ci(boot_const) == (7.5, 7.5))
    check("constant data basic CI degenerate",
          rs.basic_ci(boot_const, 7.5) == (7.5, 7.5))
    bca_const = rs.bca_ci([7.5] * 20, boot_const, 7.5, lambda a: a.mean())
    check("constant data BCa CI degenerate",
          bca_const["ci_low"] == 7.5 and bca_const["ci_high"] == 7.5)
    check("constant data BCa acceleration 0",
          bca_const["acceleration"] == 0.0)

    # Identical groups: observed diff 0, every |null| >= 0, so p = 1.
    same = [3.0, 5.0, 9.0, 4.0, 6.0]
    perm_same = rs.permutation_two_sample(same, same, 2000, seed=2)
    check("identical groups observed diff 0",
          perm_same["observed_diff"] == 0.0)
    check("identical groups permutation p == 1",
          perm_same["p_value"] == 1.0)
    # Zero differences: sign-flip p = 1.
    flip_zero = rs.paired_sign_flip([0.0] * 10, 1000, seed=3)
    check("zero diffs sign-flip p == 1", flip_zero["p_value"] == 1.0)
    # Identical groups ANOVA: F = 0, p = 1.
    anova_same = rs.permutation_anova([same, same, same], 1000, seed=4)
    check("identical groups ANOVA F == 0", anova_same["observed_f"] == 0.0)
    check("identical groups ANOVA p == 1", anova_same["p_value"] == 1.0)

    # Exact enumeration vs Monte Carlo, two-sample permutation.
    a_small, b_small = [1.0, 2.0, 4.0], [7.0, 9.0, 10.0, 12.0]
    pooled = a_small + b_small
    obs = statistics.mean(b_small) - statistics.mean(a_small)
    exact_hits = exact_total = 0
    for combo in itertools.combinations(range(7), 3):
        grp_a = [pooled[i] for i in combo]
        grp_b = [pooled[i] for i in range(7) if i not in combo]
        exact_total += 1
        if abs(statistics.mean(grp_b) - statistics.mean(grp_a)) >= abs(obs):
            exact_hits += 1
    exact_p = exact_hits / exact_total
    mc = rs.permutation_two_sample(a_small, b_small, 20000, seed=5)
    check("permutation MC p near exact enumeration",
          close(mc["p_value"], exact_p, 0.02),
          f"mc={mc['p_value']} exact={exact_p}")
    check("exact enumeration counted C(7,3)=35", exact_total == 35)

    # Exact sign-flip enumeration (2^8) vs Monte Carlo.
    diffs_small = [2.0, -1.0, 3.0, 5.0, -2.0, 4.0, 1.0, 6.0]
    obs_flip = statistics.mean(diffs_small)
    hits = sum(1 for signs in itertools.product([-1, 1], repeat=8)
               if abs(statistics.mean([s * d for s, d in
                                       zip(signs, diffs_small)]))
               >= abs(obs_flip))
    exact_flip_p = hits / 256
    mc_flip = rs.paired_sign_flip(diffs_small, 20000, seed=6)
    check("sign-flip MC p near exact enumeration",
          close(mc_flip["p_value"], exact_flip_p, 0.02),
          f"mc={mc_flip['p_value']} exact={exact_flip_p}")

    # Hand-computed statistics.
    check("pearson r perfect line == 1",
          close(rs.pearson_r([1, 2, 3, 4], [2, 4, 6, 8]), 1.0, 1e-12))
    check("pearson r reversed line == -1",
          close(rs.pearson_r([1, 2, 3, 4], [8, 6, 4, 2]), -1.0, 1e-12))
    check("pearson r hand value",
          close(rs.pearson_r([1, 2, 3], [1, 2, 4]),
                3 / math.sqrt(2 * 14 / 3), 1e-9))
    check("ols slope exact line",
          close(rs.ols_slope([0, 1, 2, 3], [1, 3, 5, 7]), 2.0, 1e-12))
    check("ols slope hand value",
          close(rs.ols_slope([1, 2, 3], [1, 2, 4]), 1.5, 1e-12))
    # F by hand: groups [1,2,3],[4,5,6]: SSB=13.5, SSW=4, df 1/4 -> F=13.5
    check("F statistic hand value",
          close(rs.f_statistic([[1, 2, 3], [4, 5, 6]]), 13.5, 1e-12))
    check("F statistic equal means == 0",
          rs.f_statistic([[1, 3], [2, 2]]) == 0.0)
    # Jackknife of the mean: leave-one-out means, known closed form.
    jack = rs.jackknife_stats([1.0, 2.0, 3.0, 10.0], lambda a: a.mean())
    check("jackknife mean values",
          bool(np.allclose(jack, [5.0, 14 / 3, 13 / 3, 2.0])))
    check("jackknife mean of jackknife == sample mean",
          close(jack.mean(), 4.0, 1e-12))
    # Percentile / basic CI arithmetic on a known array.
    known = np.arange(101.0)  # 0..100, quantiles are exact
    check("percentile CI known quantiles",
          rs.percentile_ci(known) == (2.5, 97.5))
    check("basic CI reflection arithmetic",
          rs.basic_ci(known, 60.0) == (22.5, 117.5))
    # BCa on a symmetric sample should sit close to percentile.
    rng = np.random.default_rng(7)
    sym = rng.normal(100, 10, size=200)
    boot_sym = rs.bootstrap_mean(sym, 10000, seed=8)
    pct_sym = rs.percentile_ci(boot_sym)
    bca_sym = rs.bca_ci(sym, boot_sym, sym.mean(), lambda a: a.mean())
    check("BCa near percentile for symmetric data (low)",
          close(bca_sym["ci_low"], pct_sym[0], 0.6),
          f"bca={bca_sym['ci_low']} pct={pct_sym[0]}")
    check("BCa near percentile for symmetric data (high)",
          close(bca_sym["ci_high"], pct_sym[1], 0.6))
    check("BCa z0 small for symmetric data", abs(bca_sym["z0"]) < 0.1)
    check("BCa alpha levels ordered",
          0 < bca_sym["alpha1"] < bca_sym["alpha2"] < 1)
    # Determinism: same seed identical, different seed differs.
    d1 = rs.bootstrap_mean(sym, 1000, seed=42)
    d2 = rs.bootstrap_mean(sym, 1000, seed=42)
    d3 = rs.bootstrap_mean(sym, 1000, seed=43)
    check("bootstrap same seed deterministic", bool(np.array_equal(d1, d2)))
    check("bootstrap different seed differs",
          not np.array_equal(d1, d3))
    p1 = rs.permutation_two_sample(sym[:50], sym[50:], 1000, seed=44)
    p2 = rs.permutation_two_sample(sym[:50], sym[50:], 1000, seed=44)
    check("permutation same seed deterministic",
          p1["p_value"] == p2["p_value"]
          and bool(np.array_equal(p1["null_stats"], p2["null_stats"])))
    # Bootstrap mean of means centres on the sample mean; SE ~ sd/sqrt(n).
    check("bootstrap distribution centred on sample mean",
          close(boot_sym.mean(), sym.mean(), 0.15))
    check("bootstrap SE near sd/sqrt(n)",
          close(boot_sym.std(ddof=1),
                sym.std(ddof=1) / math.sqrt(len(sym)), 0.08))
    # Correlation permutation: perfect correlation -> tiny p.
    corr_perm = rs.permutation_correlation(
        list(range(20)), [2 * i + 1 for i in range(20)], 5000, seed=9)
    check("perfect correlation permutation p at floor",
          corr_perm["p_value"] <= 2 / 5001)
    check("perfect correlation r == 1",
          close(corr_perm["observed_r"], 1.0, 1e-12))
    # Two-sample bootstrap with constant groups: diff/ratio exact.
    two_const = rs.bootstrap_two_sample([10.0] * 15, [25.0] * 15,
                                        500, seed=10)
    check("constant groups bootstrap diff exact",
          bool(np.all(two_const["diff"] == 15.0)))
    check("constant groups bootstrap ratio exact",
          bool(np.all(two_const["ratio"] == 2.5)))
    # Slope bootstrap on an exact line: every slope identical.
    slopes_line = rs.bootstrap_slope(np.arange(20.0),
                                     3 + 2 * np.arange(20.0),
                                     500, seed=11)
    check("exact-line slope bootstrap constant",
          bool(np.allclose(slopes_line, 2.0)))
    # p-value floor: never 0.
    strong = rs.permutation_two_sample(rng.normal(0, 1, 40),
                                       rng.normal(5, 1, 40), 2000, seed=12)
    check("permutation p never zero", strong["p_value"] >= 1 / 2001)
    check("huge effect permutation p tiny", strong["p_value"] <= 0.001)

    # ================= 2. simulation validity =================
    # Coverage of 95% percentile CI, normal data n=30 (known mean 0).
    rng_cov = np.random.default_rng(99)
    covered, sims = 0, 400
    for _ in range(sims):
        sample = rng_cov.normal(0, 1, size=30)
        idx = rng_cov.integers(0, 30, size=(800, 30))
        lo, hi = np.quantile(sample[idx].mean(axis=1), [0.025, 0.975])
        covered += bool(lo <= 0 <= hi)
    coverage = covered / sims
    check("bootstrap CI coverage normal n=30 in [0.90, 0.99]",
          0.90 <= coverage <= 0.99, f"coverage={coverage}")
    # Coverage, lognormal n=60 (known mean exp(0.125) for sigma=0.5).
    covered = 0
    for _ in range(sims):
        sample = rng_cov.lognormal(0, 0.5, size=60)
        idx = rng_cov.integers(0, 60, size=(800, 60))
        lo, hi = np.quantile(sample[idx].mean(axis=1), [0.025, 0.975])
        covered += bool(lo <= math.exp(0.125) <= hi)
    coverage_ln = covered / sims
    check("bootstrap CI coverage lognormal n=60 in [0.88, 0.99]",
          0.88 <= coverage_ln <= 0.99, f"coverage={coverage_ln}")
    # Permutation test size under H0: rejection rate near alpha.
    rng_size = np.random.default_rng(100)
    rejects, size_sims = 0, 200
    for s in range(size_sims):
        res = rs.permutation_two_sample(rng_size.normal(0, 1, 25),
                                        rng_size.normal(0, 1, 25),
                                        1000, seed=1000 + s)
        rejects += res["p_value"] < 0.05
    size_rate = rejects / size_sims
    check("permutation test size near 0.05 in [0.01, 0.11]",
          0.01 <= size_rate <= 0.11, f"size={size_rate}")
    # Power sanity: large effect rejected almost always.
    rng_pow = np.random.default_rng(101)
    rejects = 0
    for s in range(100):
        res = rs.permutation_two_sample(rng_pow.normal(0, 1, 30),
                                        rng_pow.normal(1.0, 1, 30),
                                        1000, seed=2000 + s)
        rejects += res["p_value"] < 0.05
    check("permutation power at d=1.0, n=30 above 0.85",
          rejects / 100 > 0.85, f"power={rejects / 100}")

    # ================= 3. recompute from raw CSVs =================
    orders = read_csv(RAW / "orders_SAMPLE.csv")
    paired = read_csv(RAW / "paired_customers_SAMPLE.csv")
    weekly = read_csv(RAW / "weekly_campaign_SAMPLE.csv")
    rev = [float(r["revenue_pkr"]) for r in orders]
    by_channel = {c: [float(r["revenue_pkr"]) for r in orders
                      if r["channel"] == c]
                  for c in ("Website", "WhatsApp", "Marketplace")}
    check("raw orders count", len(orders) == summary["raw_row_counts"]
          ["orders_SAMPLE.csv"] == h["orders"])
    check("raw paired count", len(paired) == h["paired_customers"])
    check("raw weekly count", len(weekly) == h["campaign_weeks"])
    check("channels are exactly the three expected",
          {r["channel"] for r in orders}
          == {"Website", "WhatsApp", "Marketplace"})
    for c, vals in by_channel.items():
        check(f"channel {c} count positive", len(vals) > 0)
        check(f"channel {c} revenue all positive",
              all(v > 0 for v in vals))
    check("order ids unique",
          len({r["order_id"] for r in orders}) == len(orders))
    check("customer ids unique",
          len({r["customer_id"] for r in paired}) == len(paired))

    mean_rev = statistics.mean(rev)
    median_rev = statistics.median(rev)
    l1 = L["lesson_01_bootstrap_ci_mean"]
    check("L1 mean recomputed", close(mean_rev, l1["mean_revenue_pkr"], 0.01))
    check("L1 sd recomputed",
          close(statistics.stdev(rev), l1["sd_revenue_pkr"], 0.01))
    check("L1 classical SE recomputed",
          close(statistics.stdev(rev) / math.sqrt(len(rev)),
                l1["classical_se_pkr"], 0.01))
    # Different-seed bootstrap: CI endpoints within MC tolerance.
    boot_alt = rs.bootstrap_mean(np.array(rev), 10000, seed=999)
    alt_ci = rs.percentile_ci(boot_alt)
    check("L1 percentile CI low (alt seed)",
          close(alt_ci[0], l1["percentile_ci"][0], 60),
          f"alt={alt_ci[0]} summary={l1['percentile_ci'][0]}")
    check("L1 percentile CI high (alt seed)",
          close(alt_ci[1], l1["percentile_ci"][1], 60))
    check("L1 bootstrap SE near classical SE",
          close(l1["bootstrap_se_pkr"], l1["classical_se_pkr"], 15))
    check("L1 t CI contains mean",
          l1["t_ci"][0] < mean_rev < l1["t_ci"][1])
    check("L1 percentile CI contains mean",
          l1["percentile_ci"][0] < mean_rev < l1["percentile_ci"][1])

    l2 = L["lesson_02_bootstrap_ci_median"]
    check("L2 median recomputed",
          close(median_rev, l2["median_revenue_pkr"], 0.01))
    check("L2 mean above median (right skew)", mean_rev > median_rev)
    check("L2 skewness positive", l2["skewness"] > 0.5)
    boot_med_alt = rs.bootstrap_median(np.array(rev), 10000, seed=998)
    alt_med_ci = rs.percentile_ci(boot_med_alt)
    check("L2 median CI low (alt seed)",
          close(alt_med_ci[0], l2["median_bootstrap_ci"][0], 120))
    check("L2 median CI high (alt seed)",
          close(alt_med_ci[1], l2["median_bootstrap_ci"][1], 120))
    check("L2 order-statistic CI contains median",
          l2["median_order_statistic_ci"][0] <= median_rev
          <= l2["median_order_statistic_ci"][1])
    ordered = sorted(rev)
    check("L2 order-statistic bounds are observed values",
          any(close(v, l2["median_order_statistic_ci"][0], 0.01)
              for v in ordered)
          and any(close(v, l2["median_order_statistic_ci"][1], 0.01)
                  for v in ordered))

    l3 = L["lesson_03_percentile_basic_bca"]
    basic_alt = rs.basic_ci(boot_alt, mean_rev)
    check("L3 basic CI low (alt seed)",
          close(basic_alt[0], l3["basic_ci"][0], 80))
    check("L3 basic CI high (alt seed)",
          close(basic_alt[1], l3["basic_ci"][1], 80))
    bca_alt = rs.bca_ci(np.array(rev), boot_alt, mean_rev,
                        lambda a: a.mean())
    check("L3 BCa CI low (alt seed)",
          close(bca_alt["ci_low"], l3["bca_ci"][0], 80))
    check("L3 BCa CI high (alt seed)",
          close(bca_alt["ci_high"], l3["bca_ci"][1], 80))
    check("L3 BCa z0 sign matches prop below 0.5",
          (bca_alt["z0"] > 0) == (bca_alt["prop_below"] > 0.5))
    check("L3 acceleration positive for right-skewed mean",
          l3["bca_acceleration"] > 0)
    check("L3 all CIs contain the mean",
          all(ci[0] < mean_rev < ci[1] for ci in
              (l3["percentile_ci"], l3["basic_ci"], l3["bca_ci"])))

    web, wa, mp = (by_channel["Website"], by_channel["WhatsApp"],
                   by_channel["Marketplace"])
    diff = statistics.mean(wa) - statistics.mean(web)
    l4 = L["lesson_04_permutation_two_sample"]
    check("L4 website mean recomputed",
          close(statistics.mean(web), l4["mean_website_pkr"], 0.01))
    check("L4 whatsapp mean recomputed",
          close(statistics.mean(wa), l4["mean_whatsapp_pkr"], 0.01))
    check("L4 diff recomputed", close(diff, l4["observed_diff_pkr"], 0.01))
    check("L4 counts recomputed",
          l4["n_website"] == len(web) and l4["n_whatsapp"] == len(wa))
    perm_alt = rs.permutation_two_sample(web, wa, 10000, seed=997)
    check("L4 permutation p (alt seed) close",
          close(perm_alt["p_value"], l4["permutation_p"], 0.0015),
          f"alt={perm_alt['p_value']} summary={l4['permutation_p']}")
    check("L4 permutation and Welch agree on significance",
          (l4["permutation_p"] < 0.05) == (l4["welch_p"] < 0.05))
    check("L4 null SD positive and below observed diff",
          0 < l4["null_sd_pkr"] < diff)

    diffs = [float(r["spend_after_pkr"]) - float(r["spend_before_pkr"])
             for r in paired]
    l5 = L["lesson_05_paired_sign_flip"]
    check("L5 mean diff recomputed",
          close(statistics.mean(diffs), l5["mean_diff_pkr"], 0.01))
    check("L5 median diff recomputed",
          close(statistics.median(diffs), l5["median_diff_pkr"], 0.01))
    check("L5 customers up recomputed",
          sum(1 for d in diffs if d > 0) == l5["customers_up"])
    check("L5 before/after means recomputed",
          close(statistics.mean([float(r["spend_before_pkr"])
                                 for r in paired]),
                l5["mean_before_pkr"], 0.01)
          and close(statistics.mean([float(r["spend_after_pkr"])
                                     for r in paired]),
                    l5["mean_after_pkr"], 0.01))
    flip_alt = rs.paired_sign_flip(diffs, 10000, seed=996)
    check("L5 sign-flip p (alt seed) close",
          close(flip_alt["p_value"], l5["sign_flip_p"], 0.001))
    check("L5 all three tests agree on significance",
          l5["sign_flip_p"] < 0.05 and l5["paired_t_p"] < 0.05
          and l5["wilcoxon_p"] < 0.05)

    l6 = L["lesson_06_bootstrap_diff_ratio"]
    ratio = statistics.mean(wa) / statistics.mean(web)
    check("L6 ratio recomputed", close(ratio, l6["ratio"], 0.0001))
    check("L6 diff equals L4 diff",
          close(l6["diff_pkr"], l4["observed_diff_pkr"], 0.01))
    boot6_alt = rs.bootstrap_two_sample(np.array(web), np.array(wa),
                                        10000, seed=995)
    alt_diff_ci = rs.percentile_ci(boot6_alt["diff"])
    alt_ratio_ci = rs.percentile_ci(boot6_alt["ratio"])
    check("L6 diff CI low (alt seed)",
          close(alt_diff_ci[0], l6["diff_bootstrap_ci"][0], 120))
    check("L6 diff CI high (alt seed)",
          close(alt_diff_ci[1], l6["diff_bootstrap_ci"][1], 120))
    check("L6 ratio CI low (alt seed)",
          close(alt_ratio_ci[0], l6["ratio_bootstrap_ci"][0], 0.03))
    check("L6 ratio CI high (alt seed)",
          close(alt_ratio_ci[1], l6["ratio_bootstrap_ci"][1], 0.03))
    check("L6 ratio CI excludes 1", l6["ratio_bootstrap_ci"][0] > 1)
    check("L6 diff CI excludes 0", l6["diff_bootstrap_ci"][0] > 0)
    check("L6 bootstrap prob diff positive near 1",
          l6["bootstrap_prob_diff_positive"] > 0.99)

    l7 = L["lesson_07_permutation_anova"]
    for c, vals in by_channel.items():
        check(f"L7 group mean {c} recomputed",
              close(statistics.mean(vals), l7["group_means_pkr"][c], 0.01))
    # F recomputed in pure Python.
    grand = mean_rev
    ssb = sum(len(v) * (statistics.mean(v) - grand) ** 2
              for v in by_channel.values())
    ssw = sum(sum((x - statistics.mean(v)) ** 2 for x in v)
              for v in by_channel.values())
    f_py = (ssb / 2) / (ssw / (len(rev) - 3))
    check("L7 F recomputed pure Python", close(f_py, l7["observed_f"], 0.001))
    check("L7 permutation F equals classical F",
          close(l7["observed_f"], l7["classical_f"], 0.001))
    anova_alt = rs.permutation_anova([web, wa, mp], 10000, seed=994)
    check("L7 permutation p (alt seed) close",
          close(anova_alt["p_value"], l7["permutation_p"], 0.0015))
    check("L7 eta-squared in (0,1)", 0 < l7["eta_squared"] < 1)
    check("L7 eta-squared recomputed",
          close(ssb / (ssb + ssw), l7["eta_squared"], 0.001))

    spend = [float(r["ad_spend_pkr"]) for r in weekly]
    wrev = [float(r["revenue_pkr"]) for r in weekly]
    l8 = L["lesson_08_correlation_permutation"]
    r_py = rs.pearson_r(spend, wrev)
    check("L8 r recomputed", close(r_py, l8["pearson_r"], 0.0001))
    check("L8 r matches statistics.correlation",
          close(statistics.correlation(spend, wrev), l8["pearson_r"],
                0.0001))
    corr_alt = rs.permutation_correlation(spend, wrev, 10000, seed=993)
    check("L8 permutation p at floor (alt seed)",
          corr_alt["p_value"] <= 0.0002)
    check("L8 Fisher CI contains r",
          l8["fisher_ci"][0] < r_py < l8["fisher_ci"][1])
    check("L8 bootstrap CI contains r",
          l8["bootstrap_r_ci"][0] < r_py < l8["bootstrap_r_ci"][1])
    check("L8 Spearman same sign and strong",
          l8["spearman_rho"] > 0.7)

    l9 = L["lesson_09_bootstrap_regression_slope"]
    slope_py = rs.ols_slope(spend, wrev)
    check("L9 slope recomputed", close(slope_py, l9["slope_pkr_per_pkr"],
                                       0.0001))
    # Slope via statistics.linear_regression, different code path.
    lr = statistics.linear_regression(spend, wrev)
    check("L9 slope matches statistics.linear_regression",
          close(lr.slope, l9["slope_pkr_per_pkr"], 0.0001))
    check("L9 intercept recomputed",
          close(lr.intercept, l9["intercept_pkr"], 0.5))
    boot_slope_alt = rs.bootstrap_slope(np.array(spend), np.array(wrev),
                                        10000, seed=992)
    alt_slope_ci = rs.percentile_ci(boot_slope_alt)
    check("L9 slope CI low (alt seed)",
          close(alt_slope_ci[0], l9["bootstrap_percentile_ci"][0], 0.08))
    check("L9 slope CI high (alt seed)",
          close(alt_slope_ci[1], l9["bootstrap_percentile_ci"][1], 0.08))
    check("L9 bootstrap and OLS SEs within 25%",
          abs(l9["bootstrap_se"] - l9["ols_se"]) / l9["ols_se"] < 0.25)
    check("L9 R-squared equals r squared",
          close(l9["r_squared"], r_py ** 2, 0.001))
    check("L9 all slope CIs exclude 0",
          l9["bootstrap_percentile_ci"][0] > 0
          and l9["bootstrap_bca_ci"][0] > 0
          and l9["ols_ci"][0] > 0)

    l10 = L["lesson_10_power_and_limits"]
    grid = l10["power_grid"]
    for effect, series in grid.items():
        powers = [series[str(n)] for n in (20, 40, 60, 80, 120)]
        check(f"L10 power monotone in n (d={effect})",
              all(powers[i] <= powers[i + 1] + 0.03
                  for i in range(len(powers) - 1)))
        check(f"L10 power in [0,1] (d={effect})",
              all(0 <= p <= 1 for p in powers))
    check("L10 power increases with effect size at n=40",
          grid["0.3"]["40"] < grid["0.5"]["40"] < grid["0.8"]["40"])
    req = l10["required_n_per_group_for_80pct_power"]
    check("L10 required n d=0.8 consistent with grid",
          grid["0.8"][str(req["0.8"])] >= 0.8)
    check("L10 required n d=0.5 consistent with grid",
          grid["0.5"][str(req["0.5"])] >= 0.8)
    check("L10 small-n skewed coverage below nominal",
          l10["small_n_skewed_coverage"] < 0.90)
    check("L10 normal benchmark coverage near nominal",
          0.90 <= l10["normal_benchmark_coverage"] <= 0.99)
    check("L10 dependence coverage badly below nominal",
          l10["dependent_ar1_naive_coverage"] < 0.80)
    check("L10 Cauchy SE instability far above normal",
          l10["cauchy_bootstrap_se_cv"]
          > 3 * l10["normal_bootstrap_se_cv"])

    # ================= outputs / artefacts =================
    for slug, meta in summary["lessons"].items():
        rows = read_csv(OUT / f"{slug}.csv")
        check(f"{slug} row count matches summary",
              len(rows) == meta["rows"])
        check(f"{slug} columns match summary",
              list(rows[0].keys()) == meta["columns"])
        for i, row in enumerate(rows):
            for col, val in row.items():
                if val in ("", None):
                    continue
                try:
                    num = float(val)
                except ValueError:
                    continue
                if not math.isfinite(num):
                    check(f"{slug} row {i} {col} finite", False)
            lo = row.get("ci_low_pkr") or row.get("ci_low")
            hi = row.get("ci_high_pkr") or row.get("ci_high")
            if lo and hi:
                check(f"{slug} row {i} CI ordered",
                      float(lo) <= float(hi))
            if row.get("p_value"):
                check(f"{slug} row {i} p in (0,1]",
                      0 < float(row["p_value"]) <= 1)

    for chart in ("chart_bootstrap_mean.png", "chart_permutation_null.png",
                  "chart_power_curves.png"):
        data = (OUT / chart).read_bytes()
        check(f"{chart} is a PNG", data[:8] == b"\x89PNG\r\n\x1a\n")
        check(f"{chart} non-trivial size", len(data) > 10_000)
    pdf = (OUT / "bootstrap_permutation_guide.pdf").read_bytes()
    check("guide PDF header", pdf[:4] == b"%PDF")
    check("guide PDF non-trivial size", len(pdf) > 20_000)

    licence = (ROOT / "LICENSE").read_bytes()
    check("LICENSE is 270 bytes", len(licence) == 270)
    canonical = ROOT.parent.parent.parent.parent / "LICENSE-all-rights-reserved.txt"
    if canonical.exists():
        check("LICENSE byte-identical to canonical",
              hashlib.sha256(licence).hexdigest()
              == hashlib.sha256(canonical.read_bytes()).hexdigest())

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    guide = (OUT / "bootstrap_permutation_guide.md").read_text(
        encoding="utf-8")
    check("README labels SAMPLE", "SAMPLE" in readme)
    check("README names fictional business",
          "Quetta Dry Fruits Online" in readme)
    check("guide labels SAMPLE", "SAMPLE" in guide)
    expected_strings = [
        f"{h['mean_revenue_pkr']:,.2f}",
        f"{h['median_revenue_pkr']:,.2f}",
        f"{l1['percentile_ci'][0]:,.2f}", f"{l1['percentile_ci'][1]:,.2f}",
        f"{l3['bca_ci'][0]:,.2f}", f"{l3['bca_ci'][1]:,.2f}",
        f"{l4['observed_diff_pkr']:,.2f}",
        f"{l5['mean_diff_pkr']:,.2f}",
        f"{l6['ratio']:.4f}",
        f"{l7['observed_f']:.4f}",
        f"{l8['pearson_r']:.4f}",
        f"{l9['slope_pkr_per_pkr']:.4f}",
        f"{l9['bootstrap_bca_ci'][1]:.4f}",
        f"{l10['small_n_skewed_coverage']:.4f}",
        f"{l10['dependent_ar1_naive_coverage']:.4f}",
        f"{l10['cauchy_bootstrap_se_cv']:.4f}",
    ]
    for s in expected_strings:
        check(f"README contains {s}", s in readme)
        check(f"guide contains {s}", s in guide)
    check("headline mean matches L1",
          h["mean_revenue_pkr"] == l1["mean_revenue_pkr"])
    check("headline ratio matches L6", h["whatsapp_website_ratio"]
          == l6["ratio"])
    check("resamples recorded as 10000",
          h["resamples_per_lesson"] == 10_000)

    print(f"\n{PASSED} passed, {len(FAILED)} failed")
    if FAILED:
        print("FAILED:", ", ".join(FAILED))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
