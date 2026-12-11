> Historical methods note. Numerical comparisons below describe archived experiments;
> the root README and `reports/` contain the retained release results.

# Statistical methods and interpretation

All primary statistics use only the 80 FD001 fitting engines selected by seed 42.
Validation and official test outcomes do not influence the distribution fits,
paired tests, sensor filters, imputation or scaling. FD002 condition analysis
uses a separate 80% training-engine partition. Actual tables and figures are in
the original archive; this document explains their estimands and limitations.

## Descriptive analysis and dependence

The problem is to separate degradation signals from noise, redundant sensors
and operating-condition variation. `src/statistical_analysis.py:descriptive`
reports count, mean, sample standard deviation, variance, extrema, 5/25/50/75/95th
percentiles, skewness and excess kurtosis, overall and by health band. These
cycle-weighted summaries describe recorded observations; they do not estimate
independent-engine sampling error. Higher standardized moments characterize
asymmetry and tail shape; raw fourth moments would largely reflect sensor units
and are not added as redundant statistics.

Covariance preserves physical scales; Pearson correlation measures linear
association; Spearman correlation measures monotone association. Per-stage
correlations reveal that pooled relationships partly reflect health-group shifts.
Eigenvalues and the standardized design condition number diagnose redundancy.
The correlation filter greedily retains the first sensor in source order when
absolute correlation exceeds .95; it is interpretable but order-dependent.
A raw-variance threshold of 1e-4 removes the six constants and near-constant s6;
it is deliberately more restrictive than the original 1e-6 and is unit-dependent.
Alternative scale-invariant filtering or PCA could be evaluated with grouped
validation; PCA already exists upstream but high variance alone does not imply
RUL information. None of these correlations establishes causation.

FD002 operating settings are standardized and clustered with training-only
six-center K-means. Centers recover the separated settings near op1=0,10,20,25,35,42.
`fd002_condition_health.csv` compares s2/s11/s15 within regime and health stage;
`fd002_regime_*_correlation.csv` and `fd002_condition_paired_tests.csv` show
condition-specific associations and paired shifts. Correction in the latter is
within each regime's three-sensor family; cross-regime findings are exploratory,
not one globally corrected confirmatory family. Pooled FD002 sensor distributions
mix operational effects and wear. Regime-normalized predictive models are deferred
until this confounding can be evaluated in grouped experiments.

## Lifetime distributions, likelihoods and estimation

The problem is to construct a transparent age-conditioned population reference,
not to infer an engine-specific sensor risk without a model. One recorded lifetime
`max(cycle)` per training engine is used. These are simulated trajectory lengths
from the start of observation, with unobserved initial wear; they should not be
interpreted as physical lifetimes from manufacture. Families assume independent,
identically distributed lifetimes within FD001 and complete run-to-failure
observation. No censored test lifetimes enter fitting.

For observations x_i and parameters theta, likelihood is
`L(theta)=product_i f(x_i;theta)` and log likelihood is `ell=sum_i log f(x_i;theta)`.
The implementation evaluates log densities to avoid underflow.

| Family | Density and support | Estimation / reason |
|---|---|---|
| Gaussian | exp(-(x-mu)^2/(2 sigma^2))/(sigma sqrt(2 pi)), real x | Explicit mu=mean(x), sigma^2=mean((x-mu)^2); symmetric comparison with some negative-lifetime mass |
| Exponential | lambda exp(-lambda x), x>0 | Explicit lambda=1/mean(x); memoryless risk reference |
| Gamma | x^(k-1) exp(-x/theta)/(Gamma(k) theta^k), x>0 | Explicit numerical MLE, flexible positive skew |
| Weibull | (k/lambda)(x/lambda)^(k-1) exp(-(x/lambda)^k), x>0 | SciPy MLE; shape controls increasing/decreasing hazard |
| Log-normal | exp(-(log x-mu)^2/(2 sigma^2))/(x sigma sqrt(2 pi)), x>0 | SciPy MLE; multiplicative lifetime variation |

For gamma, the optimized negative log likelihood is
`n[log Gamma(k)+k log(theta)]-(k-1) sum(log x)+sum(x)/theta`.
Optimization uses L-BFGS-B in log(k),log(theta), enforcing positivity and broad
finite bounds. `gammaln` avoids Gamma overflow. Failed convergence is an error,
not silently accepted. All fits require finite, nonconstant samples; positive
families reject nonpositive values. Location is fixed to zero for the positive
families to avoid an unconstrained threshold that can overfit 80 lifetimes.
SciPy-compatible parameters are saved, including fixed location; the Gaussian
and exponential estimates are also custom, rather than library-only exercises.
Custom and SciPy gamma log likelihood differ by approximately 2.4e-10 in this run.

Goodness of fit uses density overlays, empirical/fitted CDF, Q-Q and P-P plots,
KS statistic, AIC=`2k-2ell` and BIC=`k log(n)-2ell`. The exponential has one free
parameter; other families have two. For each KS bootstrap replicate, data are
simulated from the fitted family, that family is **refitted**, and KS recalculated.
The p-value is `(1+count(D_boot>=D_observed))/(B+1)`, B=199. This accounts for
parameter estimation; ordinary fixed-parameter KS p-values would not be valid.
Lifetimes are recorded at integer cycles whereas fitted families are continuous;
rounding and small sample size limit precision. Bootstrap probabilities are
Monte Carlo estimates, with minimum attainable value .005 here.

Log-normal has the smallest AIC (833.262), followed by gamma (836.814), normal
(847.594), Weibull (857.306) and exponential (1015.245). **Every candidate has
bootstrap KS p=.005**. Thus log-normal is the best relative approximation among
these candidates, not an adequate validated lifetime law. Its fitted parameters
are log-scale sigma=.213260 and exp(mu)=202.186864 cycles. Considering only AIC
would conceal this model misspecification. Empirical survival, mixtures or richer
failure-time models are reasonable future alternatives; no extra family was
added merely to improve the ranking.

## Conditional failure risk

For recorded lifetime T, survival S(t)=1-F(t),

`P(T<=t+h | T>t) = [F(t+h)-F(t)]/[1-F(t)] = 1-S(t+h)/S(t)`.

`conditional_failure` evaluates `-expm1(log S(t+h)-log S(t))` to avoid subtraction
of nearly equal CDFs. Negative ages/horizons are rejected; numerically undefined
survival conditioning returns NaN. It produces horizons 10,20,30,60 and population
survival/risk curves. Exponential risk is independent of age, providing a useful
unit test. These are probabilities for a hypothetical FD001 population following
the fitted law; they are not sensor-conditioned or real-aircraft probabilities.

For example, the fitted log-normal predicts .230736 risk over the next 30 cycles
at observed age 150. Resampling the 80 engines with replacement, refitting the
chosen family, and recomputing risk gives a percentile interval approximately
[.179845,.289269] with 199 replicates. This interval conditions on the selected
family and excludes model misspecification and family-selection uncertainty.
`validation_failure_risk.json` compares age risk and unweighted sensor logistic
risk at the same endpoint/horizon, using ROC-AUC, average precision (the reported
PR-AUC convention), Brier loss and thresholded precision/recall/F1. ROC-AUC is
omitted if the evaluation sample has only one class. This comparison distinguishes
risk discrimination from calibration; a high AUC does not establish calibration.

## Paired degradation tests and feature selection

The problem is to identify systematic within-engine sensor changes while
respecting repeated observations. Each engine contributes its mean in RUL>60
and RUL<=30; only engines with both summaries enter a sensor's test. H0 is zero
mean paired shift; the alternative is a nonzero shift. The paired t statistic is
`mean(d)/(sd(d)/sqrt(n))` with n-1 degrees of freedom. A 95% t interval describes
the mean engine-level shift. Cohen dz=`mean(d)/sd(d)` measures standardized shift.
Wilcoxon signed rank complements t tests when differences have heavy tails,
under a symmetry assumption. Constant zero differences receive p=1 and dz=0;
nonzero deterministic shifts use Wilcoxon inference and leave dz undefined.

BH adjustment sorts p-values and computes monotone adjusted values
`q_(i)=min_{j>=i}(m p_(j)/j,1)`, separately for the t and Wilcoxon families across
21 sensors. BH's conventional FDR guarantee assumes independent or suitably
positively dependent tests; correlated sensor tests need not satisfy every
condition, so q-values are exploratory evidence. Welch/Mann-Whitney/ANOVA were
not added: these same engines are paired, not independent health-stage groups.
Engine bootstrap or mixed-effects models are reasonable alternatives, especially
for incomplete stage coverage.

All 15 nonconstant sensors show BH-adjusted paired shifts below .05 on the 80
training engines. Constants do not. Strong effects include s21 dz=-6.352, s20
-5.989, s15 +5.986 and s4 +5.877. The statistically filtered configuration takes
the top eight absolute dz among q<.05 sensors, after near-constant filtering.
It avoids treating cycle counts as independent replicates. Statistically significant
s6 still has almost no raw variation; a tiny p-value is not proof of useful
predictive signal. Downstream ablations, not p-values, decide what to retain.

## Gaussian sensor assumptions

Only s2/s11/s15 are examined, motivated by the original degradation plots.
Within each FD001 health stage, one mean per engine is fitted to a normal law;
this reduces temporal dependence and avoids fitting a family to every sensor.
Anderson-Darling statistics use the parameter-estimated normal reference's
critical values; this is not an uncorrected fixed-parameter KS test.
Healthy engine means give AD statistics about 1.256, 1.238 and 1.055, above the
5% critical value .745. Warn/critical means fall below it. These nine exploratory
checks are not a multiple-testing-adjusted confirmatory finding. Failure to
reject does not prove normality, and Gaussian engine means do not imply Gaussian
cycle-level residuals. FD002 condition/health summaries are supplied before any
claim that pooled sensor values are Gaussian. Missing initial wear and health
mixing remain important sources of heterogeneity.

## Temporal features and controlled prediction

The problem is that a noisy instantaneous sensor snapshot can obscure wear.
`temporal_features` sorts by engine and cycle and returns features in original
row order. For each selected sensor and window w, the compact design includes:

- Current reading x_t and rolling mean over available observations t-w+1..t.
- Rolling population standard deviation (ddof=0), reducing initial-cycle NaNs.
- Consecutive difference x_t-x_(t-1); the first difference is zero.
- EWMA m_t=alpha x_t+(1-alpha)m_(t-1), alpha=2/(w+1), m_1=x_1.
- Historical endpoint slope (x_t-x_(t-w+1))/(cycle_t-cycle_(t-w+1)),
  missing until w observations; this is a secant, not a fitted OLS slope.
- Difference from the first observed reading x_t-x_1. This anchor is available
  immediately; a future initial-window average would violate causality.

An optional extended design implements rolling variance/min/max, lag-one,
skewness and excess kurtosis. It is tested but excluded from the primary sweep:
variance duplicates standard deviation, and high moments over short windows are
noisy. Historical sensor correlations were considered but not retained because
of redundant features and quadratic sensor-pair growth. No claim is made that
these untested options improve prediction.

Windows 5,10,20 are evaluated with the same endpoint split. Early missing slopes
and other missing measurements are imputed using training medians; empty columns
are retained as zero by the imputer. Scaling is trained inside the fitted pipeline.
The full temporal configuration has 14 sensors x 7 features + cycle = 99 columns,
compared with 16 for the original features. The combination uses eight statistically
selected sensors and window 10 (57 columns). Raw/variance/correlation/statistical
ablations use exactly the same OLS, RF and GBR controls. Training times and
feature counts accompany their metrics. Tree impurity importance is descriptive,
not causal or robust to correlated features; standardized OLS coefficients have
similar collinearity limits. Full numerical prediction results are in
BASELINE_RESULTS.md (see the original archive).

## Repairing the original probabilistic classifier

The original model intended a Gaussian posterior approximation around a logistic
MAP estimate. `LaplaceLogistic` now optimizes
`sum(log(1+exp(z_i w))-y_i z_i w)+sum_j w_j^2/(2v)` for slopes j only;
intercept has a flat prior. `logaddexp` and `expit` improve numerical stability.
The exact matching Hessian is `Z' diag(p(1-p)) Z + diag(0,1/v,...,1/v)`.
Its inverse supplies the Laplace covariance and sampled probability intervals.
The unweighted likelihood avoids interpreting class-balanced probabilities as
population risk. This optimizes the existing logistic model; it adds none of the
grouped model comparison classifiers or custom gradient descent algorithms.

On held-out engine endpoints, corrected Laplace ROC-AUC=.989899,
average precision=.988889, F1=.875 and Brier=.072146. These 20 validation engines
are not the 100 test engines used by the original classifier, so these values
cannot be presented as a direct performance improvement over its test scores.
The cycle likelihood remains dependent in reality: posterior intervals are
conditional working-model uncertainty and likely understate fleet uncertainty.
Engine-level inference or a hierarchical likelihood remains future work.
