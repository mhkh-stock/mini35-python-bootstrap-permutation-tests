# Mini #35 — Python Statistics: Bootstrap & Permutation Tests Pack

**SAMPLE / DEMO data only.** I invented Quetta Dry Fruits Online (an
online dry-fruits seller) for this pack — a fresh fictional name, not
reused from my earlier minis. I never claim this as real client work.

**Why I built this pack:** classical formulas stop at the mean of a
normal sample. A data analyst constantly needs intervals and tests for
medians of skewed revenue, ratios of group means, regression slopes,
and group differences without normality assumptions. All ten lessons
implement resampling **from scratch with numpy** (`src/resampling.py`:
bootstrap distributions, percentile/basic/BCa intervals with jackknife
acceleration, label-shuffling permutation tests, sign-flips) — SciPy is
used only for the classical comparison in each lesson, so every lesson
shows where resampling and classical methods agree or differ. Fixed
seeds and 10,000 resamples per lesson make every number reproducible,
and `src/checks.py` verifies the pack independently (known-answer
tests, exact-enumeration cross-checks, coverage simulations, and
recomputation from the raw CSVs by a different code path).

## Business question

"For a small online seller: what is a typical order worth, do WhatsApp
orders really beat Website orders and by how much, did the loyalty
programme lift spend, does ad spend actually return revenue, how much
data would we need to detect smaller effects — and when does
resampling itself mislead?"

## Headline numbers (verified, SAMPLE data)

| Measure | Value |
|---|---|
| Data | 240 orders (Website 90 / WhatsApp 80 / Marketplace 70), 60 paired customers, 52 campaign weeks; 10,000 resamples per lesson |
| Mean revenue / order | PKR 6,796.02, bootstrap 95% CI [6,277.54, 7,334.83] vs t CI [6,261.73, 7,330.31] |
| Median revenue / order | PKR 5,896.78 (skewness 1.4791), bootstrap CI [5,341.07, 6,380.13] — the honest "typical order" |
| BCa vs percentile | BCa CI [6,305.77, 7,360.18] (z0 = 0.0125, acceleration = 0.015913), centre shifted +PKR 26.79 vs percentile |
| WhatsApp vs Website | PKR 8,108.27 vs 6,055.22, diff PKR 2,053.05; permutation p = 0.0015, Welch p = 0.0021; ratio 1.3391x, bootstrap CI [1.1185, 1.5964] |
| Loyalty programme | Mean lift PKR 1,181.61/customer (median 991.41, 41 of 60 up); sign-flip p = 0.0001 |
| 3-channel ANOVA | Marketplace mean PKR 6,248.76; F = 6.1479, permutation p = 0.0019 vs classical p = 0.0025, eta-squared 0.0493 |
| Ad spend vs revenue | Pearson r = 0.8413, permutation p = 0.0001 (floor at 10,000 shuffles), classical p = 5.822e-15, Spearman rho = 0.865 |
| Regression slope | PKR 4.5544 revenue per PKR 1 ad spend; pairs-bootstrap CI [3.8117, 5.2863], BCa [3.8666, 5.3380], OLS CI [3.7231, 5.3856], R-squared 0.7078 |
| Power (simulated) | 80% power needs 40 orders/group at d = 0.8, 80/group at d = 0.5, more than 120/group at d = 0.3 |
| When resampling fails | 95% CI coverage: 0.8017 at n = 8 skewed lognormal, 0.935 normal n = 30, 0.6000 under AR(1) dependence; Cauchy bootstrap-SE CV 0.7262 vs 0.0967 normal |

## The 10 lessons

Each lesson is computed by `src/build.py` from the SAMPLE CSVs and
written to `outputs/<lesson>.csv`; the guide explains each result.

1. **Bootstrap CI for the mean** — resample 240 orders; percentile CI vs t/z intervals (they agree at this n, honestly).
2. **Bootstrap CI for the median** — skewed revenue; bootstrap median vs classical order-statistic interval.
3. **Percentile vs basic vs BCa** — BCa implemented by hand (bias correction z0, jackknife acceleration).
4. **Two-sample permutation test** — shuffle Website/WhatsApp labels; Welch t comparison.
5. **Paired sign-flip test** — loyalty before/after; paired t and Wilcoxon comparisons.
6. **Bootstrap difference + ratio** — effect size in PKR and as a ratio; Welch and delta-method CIs.
7. **Permutation ANOVA** — 3 channels, F statistic under label shuffling; classical ANOVA comparison.
8. **Correlation permutation test** — shuffle weekly revenue against ad spend; Fisher-z and bootstrap CIs for r.
9. **Bootstrap regression slope** — pairs bootstrap (no homoscedasticity assumption) vs classical OLS error.
10. **Power by simulation + limits** — simulated power curves; measured undercoverage at small n, under dependence, and with heavy tails.

## How to run

```bash
pip install -r requirements.txt
python3 src/build.py    # regenerate data + outputs + charts + guide + summary.json
python3 src/checks.py   # independent verification (exit 0 = pass)
```

Build takes well under a minute. `src/resampling.py` needs only numpy;
pandas/matplotlib/reportlab serve data handling, charts and the guide,
and SciPy is used solely for classical comparisons.

## Outputs

`outputs/` holds per-lesson result CSVs, three charts (bootstrap
distribution, permutation null distribution, power curves), the guide
(`bootstrap_permutation_guide.md` + PDF) and `summary.json` — every
number above comes from that file and is checked against the README
by `src/checks.py`.

## Honest limits

- Teaching-scale SAMPLE data with planted effects (channel
  multipliers, ~9% loyalty lift, ad-spend slope); the methods, not
  the amounts, are the point. Realised sample effects differ from
  the planted ones by sampling variation.
- Permutation tests assume exchangeability under the null; the
  bootstrap assumes independent observations from a representative
  sample. Lesson 10 measures the damage when that fails: small
  skewed samples undercover, dependence needs block resampling,
  and for heavy tails the mean is the wrong statistic.
- Monte Carlo error is real: a p-value near 0.05 from 10,000
  permutations carries simulation noise of about
  sqrt(p(1-p)/B) ≈ 0.002. Seeds are fixed so results reproduce
  exactly; p-values use the (k+1)/(B+1) correction and are never
  reported as exactly 0.
