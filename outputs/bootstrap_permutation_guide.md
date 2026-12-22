# Bootstrap & Permutation Tests — Guide (Mini #35)

**SAMPLE / DEMO data only.** Quetta Dry Fruits Online is a fictional business invented for this pack; no real client work is claimed. Every number below comes from `outputs/summary.json` and is recomputed independently by `src/checks.py`.

Data: 240 orders (Website / WhatsApp / Marketplace), 60 paired customers before/after a loyalty programme, 52 weeks of ad spend vs revenue. Each lesson uses 10,000 resamples/permutations with fixed seeds, implemented from scratch in `src/resampling.py` (numpy only); SciPy appears only for the classical comparisons.

## 1. Bootstrap CI for mean revenue per order
Mean revenue PKR 6,796.02 over 240 orders. Bootstrap percentile 95% CI [6,277.54, 7,334.83]; classical t CI [6,261.73, 7,330.31]. Bootstrap SE PKR 270.95 vs classical SE PKR 271.22 — at n=240 they agree closely, which is itself the lesson: the bootstrap earns its keep when formulas do not exist (median, ratio, slope), not by contradicting t intervals on large samples.

## 2. Bootstrap CI for the median (skewed revenue)
Median PKR 5,896.78 vs mean PKR 6,796.02 (skewness 1.4791). Bootstrap median CI [5,341.07, 6,380.13]; classical order-statistic CI [5,302.08, 6,374.20]. The median is the honest 'typical order'; the mean is pulled up by bulk orders and should not be quoted as typical.

## 3. Percentile vs basic vs BCa
Percentile [6,277.54, 7,334.83], basic [6,257.21, 7,314.50], BCa [6,305.77, 7,360.18] (z0 = 0.0125, acceleration = 0.015913). BCa shifts the interval centre by PKR 26.79 versus percentile, correcting for bias and skewness in the bootstrap distribution. BCa is the better default for skewed means; percentile is simpler and fine at large n.

## 4. Two-sample permutation test (WhatsApp vs Website)
WhatsApp mean PKR 8,108.27 vs Website PKR 6,055.22: difference PKR 2,053.05. Permutation p = 0.0015; Welch t p = 0.0021. Both reject 'no difference' — the permutation test needs no normality assumption, only exchangeability of labels under the null.

## 5. Paired sign-flip test (loyalty programme)
Mean lift PKR 1,181.61 per customer (median 991.41; 41 of 60 customers spent more). Sign-flip p = 0.0001, paired t p = 0.0001, Wilcoxon p = 0.0002. Pairing removes between-customer variation; all three methods agree the lift is real in this SAMPLE.

## 6. Bootstrap difference and ratio of means
Difference PKR 2,053.05, bootstrap CI [787.06, 3,333.58] (Welch [759.28, 3,346.83]). Ratio 1.3391x, bootstrap CI [1.1185, 1.5964] vs delta-method [1.1205, 1.6002]. The ratio has no simple exact classical interval — the bootstrap handles it directly.

## 7. Permutation ANOVA (3 channels)
Group means: Website PKR 6,055.22, WhatsApp PKR 8,108.27, Marketplace PKR 6,248.76. F = 6.1479, permutation p = 0.0019, classical ANOVA p = 0.0025, eta-squared = 0.0493. The omnibus test says channels differ; Lesson 4/6 locate the difference (WhatsApp).

## 8. Correlation permutation test (ad spend vs revenue)
Pearson r = 0.8413 over 52 weeks; permutation p = 0.0001 (the smallest reportable value at 10,000 permutations with the (k+1)/(B+1) correction), classical p = 5.822e-15, Fisher CI [0.7378, 0.9061], bootstrap CI [0.7705, 0.8976], Spearman rho = 0.865.

## 9. Bootstrap regression slope CI
Slope PKR 4.5544 revenue per PKR 1 of ad spend (intercept PKR 120,400.69, R-squared 0.7078). Pairs-bootstrap percentile CI [3.8117, 5.2863], BCa [3.8666, 5.3380], classical OLS CI [3.7231, 5.3856]. Pairs bootstrap makes no homoscedasticity assumption; here it closely matches OLS, suggesting the classical SE is not badly wrong on this SAMPLE.

## 10. Power by simulation + when resampling fails
Simulated Welch-t power: 80% power needs about 40 orders/group at d=0.8, 80 at d=0.5, and more than 120 at d=0.3 (grid up to 120/group). Honest limits, measured not asserted: 95% bootstrap percentile CI coverage is 0.8017 at n=8 from a skewed lognormal (undercoverage), 0.9350 for normal data at n=30, and only 0.6000 under AR(1) dependence (rho=0.7) with a naive bootstrap — dependence needs block resampling. With Cauchy heavy tails the bootstrap SE of the mean has coefficient of variation 0.7262 across samples vs 0.0967 for normal data: the mean itself is the wrong statistic there; use the median.

## Honest limits
- SAMPLE teaching data with planted effects; methods, not amounts, are the point.
- Permutation tests assume exchangeability; bootstrap assumes the sample represents the population and observations are independent (Lesson 10 measures what breaks otherwise).
- Monte Carlo error: p-values near 0.05 carry simulation noise of roughly sqrt(p(1-p)/B); seeds are fixed so results reproduce exactly.
