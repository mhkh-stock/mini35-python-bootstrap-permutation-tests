# Mini #35 — Documentation

SAMPLE data only (fictional Quetta Dry Fruits Online). Built 22 Dec 2026.
Local build; publishing is a separate step.

## Layout

- `src/resampling.py` — the core library, from scratch: bootstrap
  distributions (vectorised index matrices), percentile / basic / BCa
  intervals (BCa z0 + jackknife acceleration by hand; normal quantiles
  from `statistics.NormalDist`), two-sample label-shuffling permutation,
  paired sign-flip, permutation ANOVA (F from sums of squares),
  correlation permutation, two-sample bootstrap (difference + ratio),
  pairs-bootstrap OLS slope. numpy only — no SciPy, so the resampling
  results are not wrappers around a library.
- `src/generate_data.py` — deterministic SAMPLE generator (fixed seed
  20261222): 240 orders across Website/WhatsApp/Marketplace with
  lognormal (skewed) basket values and planted channel multipliers
  (WhatsApp x1.15, Marketplace x0.90), 60 paired customers with a
  planted ~9% loyalty lift, 52 weekly campaign rows with planted
  slope 4.2 PKR revenue per PKR ad spend. Realised sample effects
  differ from planted values by sampling variation (e.g. realised
  WhatsApp/Website ratio 1.3391) — reported as-is, not tuned away.
- `src/common.py` — paths and shared constants (10,000 resamples,
  alpha 0.05).
- `src/build.py` — regenerate everything (data, 10 lesson CSVs, 3
  charts, guide MD/PDF, `outputs/summary.json`). SciPy is imported
  here only for classical comparisons (t-tests, ANOVA, Wilcoxon,
  OLS standard errors, binomial ranks for the order-statistic CI).
- `src/checks.py` — independent verification: known-answer unit tests
  of the resampling library (identical groups give permutation
  p = 1, constant data gives a degenerate CI, exact enumeration of
  small permutation/sign-flip distributions vs Monte Carlo, hand-
  computed F / slope / correlation / jackknife), coverage and
  test-size simulations on known distributions, recomputation of
  every lesson headline from the raw CSVs in pure Python
  (`csv` + `statistics`, different seeds for resampling comparisons
  with Monte Carlo tolerances), README/guide ↔ summary number
  consistency, LICENSE byte-identity, artefact sanity.

## Method notes

- P-values use the (k+1)/(B+1) Monte Carlo correction, so the
  smallest reportable p at B = 10,000 is 0.0001, never 0.
- BCa adjusted levels use the standard Efron formula; acceleration
  comes from jackknife values of the statistic. For the regression
  slope (Lesson 9) the jackknife is over observation indices.
- Correlation permutation vectorises on sum(x_centred * y_permuted),
  valid because permuting y preserves its mean and sum of squares.
- Lesson 10 power is simulated Welch-t power (2,000 sims per grid
  point); coverage demos use 600 simulated samples x 1,000 bootstrap
  resamples each. All seeds fixed.

## Bugs / design decisions during the build (deep review)

1. **First data draw washed out the channel effect** (items-count and
   basket variance swamped the planted multipliers; Welch p = 0.63).
   Fixed by strengthening the planted design (multipliers, basket
   sigma 0.45, items 2 + Poisson(1.5)) rather than seed-hunting —
   the realised ratio (1.3391) still exceeds the planted 1.15 and is
   reported honestly.
2. **ReportLab style name** (carried from Mini #34): use `Normal`,
   not the non-existent `Caption` style.
3. **Guide PDF text** strips Markdown emphasis/backticks before
   handing lines to ReportLab Paragraph (which would otherwise try
   to parse them as markup).

## Honest limits

- Teaching-scale SAMPLE data; planted effects. Bootstrap assumes
  independence and a representative sample; permutation assumes
  exchangeability. Lesson 10 quantifies small-n undercoverage
  (0.8017 at n = 8 lognormal), dependence failure (0.6000 coverage
  under AR(1) rho = 0.7 with naive resampling) and heavy-tail
  instability (Cauchy bootstrap-SE CV 0.7262).
- Monte Carlo error at B = 10,000 is ~0.002 for p near 0.05;
  fixed seeds make the pack exactly reproducible.
