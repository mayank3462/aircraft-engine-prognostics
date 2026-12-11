> Historical methods note. Numerical comparisons below describe archived experiments;
> the root README and `reports/` contain the retained release results.

# Probabilistic modelling and uncertainty — grouped model comparison

This work concerns simulated NASA C-MAPSS recorded degradation trajectories.
None of its probabilities or experimental costs establishes physical aircraft
reliability, an aviation maintenance policy or a safety guarantee. Source methods,
parameter settings and actual evidence are described below; grouped model comparison_RESULTS.md
contains tables generated directly from saved runs.

## Data, labels and information available at prediction

`research_train` computes complete-trajectory uncapped RUL `T_i-cycle`, plus the
earlier baseline analysis capped target `min(RUL,125)`. Horizons 10/20/30/60 use uncapped truth,
which gives the same binary labels as the 125 cap for these horizons. Healthy,
warn and critical are respectively RUL>60, 30<RUL<=60, RUL<=30. The explicit
Markov failed state additionally separates RUL=0 from critical 0<RUL<=30.

grouped model comparison uses only official **training trajectories**. A retrospectively sampled
inspection stops observation at that cycle; full future failure time is used only
as evaluation/training label. Sensor features use present/past observations,
current cycle and fitted training transformations. Engine ID, lifetime, RUL,
health label, normalized fraction of lifetime and future HMM observations never
enter prediction inputs. The fraction-of-life sampling grid (.30,.60,.85,.97)
ensures late-stage examples but creates an artificial inspection population.
In particular, all 20 audit engines have a positive observation at the 10-cycle
horizon; nearby horizon labels can be very similar on this sparse grid. Near-perfect
ranking here must not be extrapolated to arbitrary operational inspection times.
No official truncated test observation is labeled a non-failure from censoring.
No new candidate is evaluated on the already exposed official test set.

The 60 fitting / 20 calibration / 20 audit engine partition, five development folds,
and equal training budgets are shared with classical_ml_models.md. Calibration
uses one random grid inspection per calibration engine. Audit risk metrics use
four inspections per engine, with equal total engine weight and engine-block
bootstrap intervals. This is separate from the one-endpoint conformal evaluation.
Audit engines were used for earlier baseline analysis validation, so current audit outcomes are not
a new independent blind benchmark. No current model choices use their outcomes.

## 1. Population lifetime risk: why it remains only a reference

**Motivation.** earlier baseline analysis found that age-only lifetime laws poorly describe observed
lifetimes; a richer sensor baseline must beat this explicitly identified limitation.
**Choice and mathematics.** The previously AIC-preferred log-normal family is
fixed in advance, then refitted on each relevant fitting fold's engine lifetimes.
Using earlier baseline analysis's 80-engine parameters directly would expose some current calibration
engines; refitting avoids that error. Risk is
`1-S(t+h)/S(t) = -expm1(log S(t+h)-log S(t))`.
**Assumptions.** Recorded trajectory lengths are exchangeable and the chosen law
is an adequate population approximation; observation starts include unobserved
initial wear. These are not manufactured-engine lifetimes.
**Alternatives.** Age-only logistic learns a discriminative boundary for each
horizon, avoiding the particular log-normal lifetime shape. Sensor classifiers
and stochastic-state models test additional information.
**Evidence.** All five earlier baseline analysis lifetime families had refitted-bootstrap KS p=.005.
grouped model comparison retains that rejection rather than rebranding a relative AIC winner as
validated. The risk tables include both population and age-logistic controls.
**Limits.** Misspecification, simulated lifetimes and synthetic inspection sampling
limit the literal probability interpretation. Tail extrapolation and fitted-family
uncertainty are not resolved by adding more decimal places.

## 2. Gaussian generative risk and discriminative risk

**Motivation.** Correlated sensors and changing stage distributions can carry
failure information beyond age. A transparent family of classifiers separates
conditional-independence assumptions from covariance modeling.
**Choice and mathematics.** `GaussianBayes` estimates priors and Gaussian class
means/covariances, uses log densities and normalizes with logsumexp. Diagonal
Naive Bayes, shared covariance (linear generative boundary) and separate covariance
(quadratic boundary) share the same training fold and feature setup. Logistic
instead models `P(Y_h=1|x)=sigmoid(w'x+b)` without specifying the marginal sensor
density. CART, RF and gradient boosting supply nonlinear probability estimates.
Custom `LogisticGD` and the existing repaired Laplace logistic are also included.
**Assumptions.** Gaussian approximations or linear log odds need not be exactly
true for useful discrimination; fitted probabilities still require evaluation.
Class priors reflect an equal-engine, evenly spaced fitting-cycle sample, which
differs from the stratified audit inspection distribution. Calibration therefore
also addresses a sampling/prevalence shift, not just estimator distortion.
**Alternatives.** Thirteen models per horizon compare population, age, sensor
logistic/GD/Laplace, three Gaussian covariance forms, CART, RF, raw/temporal GBC
and an absorbing chain. HMM-derived risk is evaluated separately after its own
inner selection. This is a controlled subset, not a full algorithm/feature grid.
**Evidence.** Fitting-engine grouped mean Brier chooses temporal GBC at horizons
10/20/60 and Bayesian logistic at 30. The raw selected audit Brier scores are
.017735, .012889, .037857 and .022675, respectively. These are 80 correlated
inspections from 20 engines, not 80 independent failures. Full age/sensor and
Gaussian comparisons are in grouped model comparison_RESULTS.md and risk_cv/audit JSON.
**Limits.** High ROC-AUC does not validate density assumptions or calibration.
Tiny sampled classes can produce unstable covariance, threshold and calibration
estimates. No claim of universal algorithm superiority follows from these horizons.

## 3. Explicit absorbing Markov chain (`stochastic_models.py`)

**Motivation.** A lifetime law ignores current health; a static classifier ignores
possible stochastic progression. A small chain supplies interpretable transition
and event-time calculations.
**Choice.** Four ordered states: healthy, degrading, critical, failed. Training
uses complete engine trajectories and true RUL-derived states. Consecutive-cycle
transition counts are accumulated within engines only; no transition is counted
across an engine boundary. States are intentionally defined by remaining-life
thresholds, not empirically validated physical damage levels.

**Mathematics and estimation.** For state a to b counts N_ab, unconstrained row
MLE is `P_ab=N_ab/sum_b N_ab`. The formulation additionally permits only self or
next-state transitions and fixes the failed row to [0,0,0,1]. This is justified by
the chosen nonincreasing RUL states; it would not be valid for arbitrary noisy
sensor-state definitions. Smoothing adds .5 to the two permitted outgoing counts
for each transient state, a symmetric Dirichlet-style posterior-mean estimate
rather than pure MLE. Exact zero-smoothing MLE is saved for comparison. It does
not add impossible backward/skip transitions or weaken absorption.

H-step transition is P^h. For observable/predicted initial state distribution q,
`P(failure by h | q)=q' P^h e_failed`. Because failure is absorbing, being failed
at h equals having entered failure by h. With transient block Q,
`N=(I-Q)^-1` is the fundamental matrix; `N 1` gives expected cycles to absorption.
The implementation solves linear systems rather than forming an explicit inverse.

**Inference and unavailable truth.** True RUL is never supplied to initialize
an audit prediction. A multinomial logistic model, trained on fitting sensors and
cycle from positive-RUL observations only, predicts healthy/warn/critical
probabilities. Excluding RUL=0 rows aligns the classifier with the chain's
critical-versus-failed distinction. These initialize q with zero
current failed probability, because the sampled engine is still observed operating.
The chain propagates that distribution. RUL-derived states occur only in fitting
and retrospective evaluation.

**Assumptions.** First-order Markov dependence, time-homogeneous transition
probabilities, chosen state discretization and geometrically distributed residence
times. These assumptions are strong: all complete training engines spend exactly
30 cycles in both degrading and positive-RUL critical states by construction, so
their empirical residence-time variance is zero, while a geometric model has
positive variance. Aggregating lifetime heterogeneity into a healthy self-transition
also hides age effects. This is a pedagogically meaningful but misspecified
stochastic reference, not a discovered physical law.

**Alternatives and evidence.** Age-only lifetime/logistic, static sensor classifiers
and causal HMM/logistic risk are compared on identical audit rows. Saved MLE
critical exit rate is 1/30; .5-smoothed rate is .0335924. Smoothed expected
absorption times from [healthy,degrading,critical] are approximately
[203.6364,59.5372,29.7686] cycles. Counts, MLE/smoothed matrices, multi-step matrices,
residence summaries and inference details are saved. The failure-risk tables
show where this chain loses to flexible sensor models; stochastic complexity
alone is not treated as evidence of predictive improvement.

**Limits.** Sparse age/regime-conditioned transition tables would add parameters
to an already artificial state partition. They were considered but not executed;
semi-Markov duration models or an explicit discrete hazard model are more natural
next comparisons. This chain estimates a population transition reference rather
than a calibrated duration model. Future event time is not identifiable merely
from labeling a health state “critical.”

## 4. Gaussian HMM and causal inference (`run_grouped model comparison_hmm.py`)

**Motivation.** Sensor noise can make independent stage predictions flicker;
latent temporal persistence might improve stage estimation.
**Choice and fitting.** Reuse `hmmlearn.GaussianHMM`, fit complete chronological
engines with explicit sequence lengths, diagonal Gaussian emissions and seed 42.
An inner split of the 60 fitting engines compares 3/4/5 states and standardized
raw sensors versus three custom PCA components. Cycle is excluded from the
emission inputs. Sensor imputation, scale and PCA fit only on inner fitting engines.
Maximum 60 Baum-Welch iterations and tolerance .01 bound computation. Criteria
include train AIC/BIC, per-cycle validation likelihood, occupancy, transitions
and stage association. Likelihood values across different-dimensional emission
spaces have different density units and cannot rank raw versus PCA directly;
selection uses inner-engine stage macro-F1 instead.

**Mathematics.** Hidden state z_t has initial pi and transition A; observations
have Gaussian emission density b_j(x_t). The causal forward filter is
`alpha_t(j) proportional to b_j(x_t) sum_i alpha_(t-1)(i) A_ij`, with
`alpha_1(j) proportional to pi_j b_j(x_1)`. The implementation uses logsumexp and
per-cycle normalization, accumulating predictive log likelihood. Tests match
hmmlearn forward likelihood and enumerate a small chain exactly.

For explanation, backward recursion is
`beta_t(i)=sum_j A_ij b_j(x_(t+1)) beta_(t+1)(j)`.
Smoothing uses alpha_t beta_t and therefore later observations. Baum-Welch EM
uses smoothed state/transition responsibilities to update initial probabilities,
transitions and emission moments on **training** sequences. Viterbi uses a
max-product recurrence and backpointers to find a joint most-likely path. Training
EM and retrospective descriptions may use complete trajectories; online inputs
at cycle t may not use backward smoothing or complete-trajectory Viterbi labels.
The filter helper is prefix invariant and resets at every engine boundary.

**State interpretation and inference.** Latent numeric IDs are arbitrary. A
training-only responsibility-weighted table estimates P(health band | latent state)
with .5 smoothing. Applying it to causal filtered probabilities yields stage
probabilities. No “last state = failure” shortcut is used. A static emission-only
comparison uses the same fitted Gaussian emissions with training occupancy priors;
its own training mapping enables a controlled temporal-persistence comparison.

Horizon risk uses logistic models on **causal filtered latent probabilities plus
observed age**, with training labels for each horizon. This is a supervised risk
head on HMM features, not an absorbing event-time probability derived from an
unconstrained HMM. Each risk head and probability calibration respects the fit/cal
engine split. It answers whether temporal representation helps, without assigning
an unsupported physical failure meaning to arbitrary latent states.

**Assumptions and alternatives.** First-order time-homogeneous latent transitions,
conditional Gaussian/diagonal emissions and conditional observation independence
given state. PCA and raw emissions, state counts, independent emissions, static
sensor logistic and the explicit absorbing chain are alternatives.

**Evidence.** Inner selection chooses four raw-sensor states. The final fit stops
after 44 iterations, last log-likelihood change .00709. Training weighted mean
capped RUL by arbitrary latent ID is [115.64,96.02,22.91,29.95], which is not a
strict ordered damage sequence. Filtered audit macro-F1=.61227 versus emission-only
.61190: negligible improvement, and neither predicts the warn class at argmax
(warn recall zero). Filtering improves log loss modestly (.41117 vs .42712),
illustrating different decision/probability criteria. Retrospective smoothing and
Viterbi are saved separately for one engine and are never used as early-cycle inputs.
HMM-feature horizon-60 raw risk Brier=.03228, while its sigmoid-calibrated variant
worsens to .16225 with log loss 3.4432.

**Limits.** States do not uniquely identify health or failure modes; an HMM can
split sensor variation unrelated to the warn stage. Train AIC/BIC and convergence
are not validation of the physical latent process. The selected HMM uses a single
inner grouped split to bound computation, not a nested five-fold HMM search.
Its audit risk is an additional descriptive comparison, not part of the main
risk CV model-selection pool.

## 5. Probability calibration and decisions (`uncertainty.py`)

**Motivation.** A classifier can rank failures well while overstating probabilities;
maintenance decisions also depend on explicit false-alarm/missed-failure trade-offs.
**Choice and mathematics.** Freeze fitting-engine models, predict one endpoint
on each of 20 separate calibration engines, and fit sigmoid calibration
`P(Y=1|p)=sigmoid(a logit(clip(p))+b)`. Clipping at 1e-8 avoids infinite logits.
The calibrating logistic C=1e6 is deliberately near unpenalized; this exposes how
a small separable calibration sample can overfit. Current audit outcomes never
fit this mapping or select its parameters.

**Metrics.** ROC-AUC measures ranking; PR-AUC is average precision, especially
sensitive to prevalence. Binary Brier is `mean((p-y)^2)` and log loss is
`-mean(y log p+(1-y) log(1-p))`. Reliability curves compare bin-average predicted
risk with observed failure fractions (six fixed bins). Thresholded precision,
recall/F1 and confusion matrices describe decisions. No raw accuracy-only claim
is used for failure prediction. Multiclass Brier elsewhere sums all class squared
errors, a different convention from binary Brier.

**Cost assumptions and procedure.** Experimental false-alarm cost is 1; missed
failure cost is 1,5 or10. These are assumed unitless costs, not industry facts.
For each horizon's CV-selected model, choose a threshold in .05.. .95 on raw
**calibration** probabilities by minimizing mean experimental cost. Evaluate
that frozen threshold on audit predictions. The grid and all false-positive/
false-negative counts are saved in threshold_costs.json. This threshold experiment
uses raw probabilities; it does not mix a raw-calibration threshold with a
post-calibration audit probability.

**Alternatives and evidence.** Raw and sigmoid-calibrated probabilities are both
reported, not selected by whichever audit result looks better. Horizon-10 selected
GBC ranking is perfect on this synthetic audit grid, and calibration reduces Brier
from .017735 to .000015. In contrast, horizon-30 selected Bayesian Brier worsens
from .037857 to .061831, and selected GBC horizon-60 worsens from .022675 to .031441.
The HMM horizon-60 example is more severe. Near-unpenalized calibration can produce
saturated probabilities and tied floating-point rankings. Isotonic calibration
would be even more flexible with only 20 points; grouped out-of-fold calibration,
regularized sigmoid fitting or more calibration engines are reasonable next steps.
These alternatives were not tuned after seeing audit failures.

**Limits.** Twenty calibration outcomes are a small sample and a cost threshold
can overfit them. Reusing one point per engine respects dependence but does not
create more information. Reliability bins based on 80 repeated inspections are
exploratory; engine-block intervals acknowledge dependence for summary metrics.
Calibration under the synthetic sampling distribution need not transfer to an
operationally sampled fleet. No calibrated-model superiority is presumed.

## 6. What each uncertainty statement means

**Parameter uncertainty.** Sampling variability of estimated coefficients or
transition probabilities; repeated cycles do not supply independent engines.
**Bayesian credible intervals.** Laplace posterior probability intervals condition
on prior, model and working likelihood. They concern epistemic parameter-driven
variation of p(x), not a future binary outcome interval. Cycle independence can
understate them.
**Metric confidence intervals.** `engine_bootstrap_interval` resamples whole
engines with their four inspection rows. One thousand percentile resamples yield,
for example, audit RMSE interval [9.3491,14.3234] around 11.6784, and stage
macro-F1 interval [.5855,.8080] around .6955. Fold standard deviation is a separate
quantity, not a 95% confidence interval. Selection and historical adaptive reuse
are not corrected by these bootstrap intervals. An AUC bootstrap [1,1] on this
finite grid does not prove zero population uncertainty.
**Individual prediction uncertainty.** Future RUL differs from its estimated
conditional mean because of unobserved wear, sensor noise and model error; this
requires a prediction interval rather than a coefficient confidence interval.

## 7. Engine-endpoint split conformal RUL intervals

**Motivation and choice.** Supply a distribution-light RUL prediction interval
without treating thousands of correlated cycles as independent calibration data.
`SplitConformal` uses exactly one endpoint per engine and rejects duplicate
calibration engine IDs. The selected regressor is trained on the 60 fitting
engines only; the 20 calibration engines never fit its parameters.

**Mathematics.** Let scores `s_i=|y_i-f(x_i)|` on n=20 calibration engines.
For alpha=.1 take the order statistic at
`k=ceil((n+1)(1-alpha))=19`, without an interpolated quantile. The interval is
`[f(x)-q,f(x)+q]`; if k>n, the implementation correctly uses infinite radius.
Under an algorithm fixed independently of exchangeable calibration/test examples,
this rank correction gives marginal finite-sample coverage. Correlated cycles
are not calibration examples here; engines with one identically sampled inspection
are the exchangeable units.

**Assumptions.** Comparable independent engines, identical random-grid endpoint
sampling for calibration and audit, frozen fitting procedure, and target cap 125.
The current historically reused benchmark limits a formal untouched-data guarantee;
we report empirical coverage, not a guaranteed 90% coverage claim for this research
history or real aircraft. Marginal coverage does not imply conditional stage
coverage. Fixed-width symmetric intervals also ignore heteroscedastic degradation.

**Alternatives and evidence.** Quantile regression plus conformal adjustment,
normalized residual scores or an independent new fleet are future alternatives.
Here q=20.0663 cycles, mean width=40.1325 and empirical audit coverage is 18/20=.90.
Healthy coverage is 2/3, warn 5/5, critical 11/12. The healthy shortfall and small
subgroups are explicit; condition-specific FD002 intervals were not executed.
Uncapped RUL was not the interval target. Intervals are left untruncated, so their
endpoints need not remain inside [0,125]. Saved calibration residual inputs and
prediction bounds allow independent reconstruction of the quantile and coverage.

**Limits.** Only 20 calibration and 20 audit endpoints give coarse coverage estimates.
The method offers no automatic aircraft reliability guarantee. It cannot repair
a biased inspection mechanism or historical feature-selection exposure, and
constant-width intervals can be inefficient across stages.
