> Historical methods note. Numerical comparisons below describe archived experiments;
> the root README and `reports/` contain the retained release results.

# Classical ML models — mathematical implementation and interview guide

grouped model comparison source and evidence are separate from the original lab and earlier baseline analysis.
See the original archived project for attribution and the archived research report for generated numerical
tables. Custom implementations are deliberately small, inspectable research
estimators. They are not replacements for mature general-purpose libraries.

## Experimental contract

`src/cv_framework.py` reuses earlier baseline analysis loading, capped RUL, health bands,
engine partitions, temporal features and task metrics. The original 80/20 engine
split is subdivided into **60 fitting / 20 calibration / 20 audit** engines.
Five shuffled GroupKFold folds (seed 42) operate only on the 60 fitting engines.
Each fold trains on 48 engines with 40 evenly spaced observations per engine;
features at those rows use their full **past** histories. Every validation engine
contributes inspections at .30, .60, .85 and .97 of its recorded lifetime.
These fractions are retrospective sampling metadata, never predictor columns.
They deliberately include late degradation; they are not a deployment inspection
policy or NASA's censoring distribution. Unit IDs are grouping keys only.

Raw predictors are 14 predeclared varying sensors (earlier baseline analysis sensors minus s6),
plus observed cycle, for 15 columns. Temporal predictors reuse window-five
earlier baseline analysis features (99 columns). PCA/LDA fit inside each fold, following training-only
median imputation and standardization. Projected coordinates are standardized
again to make regularization and distance comparisons meaningful. The primary
controlled sweeps do not use class balancing; class-specific recalls and macro
F1 expose minority-stage errors. Each engine receives the same training budget;
this does not make its within-engine observations independent.

The audit engines equal earlier baseline analysis's validation engines, and the official test has
also been seen historically. Therefore neither is a pristine new confirmation
sample. No grouped model comparison candidate is scored on the official test. All model choices
use current fitting-engine validation, not audit outcomes. Current calibration
parameters are fitted on separate engines; historical adaptive reuse limits
strong formal inferential claims. Results are simulated-engine research evidence.

## 1. Covariance PCA (`decomposition.py:NumpyPCA`)

**Problem and suitability.** Correlated sensors make models unstable and can
waste neighbor-search dimensions. Unsupervised orthogonal projection compresses
redundancy without using degradation labels.

**Mathematics and estimation.** Fit training mean mu and optional population
standard deviations s. For Z=(X-mu)/s, estimate C=Z'Z/(n-1). A unit direction v
has projected variance v'Cv. Maximizing this Rayleigh quotient under v'v=1
using a Lagrange multiplier gives Cv=lambda v. The largest eigenvalue therefore
identifies the maximum-variance direction; subsequent orthogonal eigenvectors
solve the constrained residual problems. `np.linalg.eigh` exploits symmetry.
Eigenvalues are sorted descending and tiny negative roundoff values clipped to
zero. Ratios lambda_j/sum(lambda) define explained variance and cumulative
thresholds. Scores are Z V_k and reconstruction is `(scores V_k')*s+mu`.
Reconstruction MSE uses the input coordinate system; reported FD001 diagnostic
MSE is in already standardized coordinates. Constant columns use scale 1.

**Assumptions and hyperparameters.** Linear structure and variance are useful
summaries; high variance need not encode degradation. Component counts or variance
thresholds (.90/.95/.99 in controlled comparisons) are training fitted choices.
Eigenvector signs are arbitrary. Repeated eigenvalues identify an eigenspace,
not unique eigenvectors, so reference tests compare projection matrices/subspaces.

**Alternatives and evidence.** Raw features, Fisher LDA, correlation filtering
from earlier baseline analysis and .90/.99 thresholds are compared. On 2,400 balanced fitting rows,
95% variance needs ten components, reconstruction MSE=.047459, and the custom/
sklearn projection matrices differ by at most about 1.58e-14. PC1 explains .6362
of variance and has |correlation with capped RUL|=.8381; later PCs carry less
individual RUL association. This is descriptive, not a supervised selection rule.
PCA improves some classifiers but worsens KNN regression: raw KNN k=15 mean CV
RMSE=17.1564 versus 22.9246 after PCA95 and projected-coordinate standardization.
This comparison changes geometry as well as dimension; it does not isolate
truncation alone. FD002 raw sensor PCA95 needs only two components, whose
between-regime variance fractions are .9994 and .9970: operating conditions can
dominate the supposedly informative high-variance directions.

**Limits.** Covariance PCA squares the design condition number compared with SVD;
float64 and a small sensor dimension keep this experiment practical. A numerically
more stable SVD is an alternative for severely ill-conditioned/high-dimensional
inputs. PCA is not a health-stage detector or a monotonicity constraint.

## 2. Fisher LDA projection (`decomposition.py:FisherLDA`)

**Problem and suitability.** Unsupervised PCA can discard small-variance but
class-informative directions. Health bands are available for training, motivating
supervised separation.

**Mathematics and estimation.** With class means mu_c, global mean mu and counts
n_c, within scatter is `S_W=sum_c sum_(i in c)(x_i-mu_c)(x_i-mu_c)'` and between
scatter is `S_B=sum_c n_c(mu_c-mu)(mu_c-mu)'`. Fisher's objective is
`v'S_B v / v'S_W v`. The regularized generalized eigensystem is
`S_B v = lambda [S_W + rho trace(S_W)/p I] v`, solved by `scipy.linalg.eigh`.
Descending eigenvectors project centered observations. Rank(S_B)<=C-1 restricts
the transform to at most min(p,C-1) directions: one for binary labels and two
for the three health bands. Invalid requests raise errors. Regularization defaults
to 1e-5; comparisons use 1e-4 and reference equivalence uses zero on full-rank data.

**Assumptions.** Fisher projection itself optimizes sample scatter separation;
Gaussian shared-covariance assumptions enter its generative classifier
interpretation, not the algebraic definition of the projection. Labels used in
projection fitting must belong exclusively to that training fold. Correlated
cycles mean scatters are descriptive rather than independent-observation inference.

**Alternatives and evidence.** Raw, PCA95 and LDA coordinates are compared using
logistic, KNN, Gaussian full-covariance, linear SVM and RBF SVM. Custom/sklearn
LDA subspace angle is approximately 6.21e-14 radians on actual fitting data.
For logistic, mean macro-F1 is .7364 raw, .7571 LDA and .7666 PCA95. Thus supervised
projection retains much stage information in two coordinates but does not beat
PCA here. For linear SVM the values are .7625 raw, .7407 LDA and .7668 PCA95.
No universal superiority of LDA is inferred.

**Limits.** Supervised projection can overfit and assumes linear separation in
scatter space. A two-dimensional transform can erase within-class structure useful
to nonlinear methods. Regularization changes the generalized eigenproblem; exact
reference subspaces need not agree if shrinkage conventions differ.

## 3. OLS and batch gradient descent (`linear_models.py`)

**Problem and suitability.** Interpretable linear coefficients establish whether
complex models are necessary and provide transparent optimization exercises.

**Objective and optimization.** Include an intercept in Z=[1,X]. OLS minimizes
`J(w)=||Zw-y||^2/(2n)` with gradient `Z'(Zw-y)/n`.
`LinearRegressor(solver='analytic')` calls `np.linalg.lstsq`, not normal-equation
matrix inversion. With rank deficiency this yields a minimum-norm least-squares
solution. Batch descent updates `w <- w-eta grad J`. The exact Hessian/Gram
matrix is `Z'Z/n`. A spectral Lipschitz constant L gives an automatic step 1/L;
explicit steps must lie in (0,2/L). Precomputing the Gram matrix makes repeated
linear gradients cheap. History stores objective, iteration and weights; the
numerical experiment derives training/validation loss curves from these weights.
Stopping uses infinity norm of the update divided by step, with a recorded
iteration cap and convergence flag.

**Assumptions and parameters.** Squared error targets the conditional mean under
the sampled training distribution. Normal/homoscedastic independent residuals
are not required to compute predictions; they would be required for classical
coefficient standard errors, which are not claimed here. Learning rate, iteration
budget, tolerance and scaling control convergence.

**Alternatives and evidence.** Analytic OLS, custom GD, sklearn OLS, regularized
linear models, local KNN and tree ensembles are compared. Actual-data analytic
predictions agree with sklearn within 4.5e-13; scaled GD converges in 3,209 iterations
and agrees within 1.8e-5 cycles. An intentionally unscaled 3,000-iteration control
does not converge and has audit RMSE=49.50, versus 16.71 for scaled converged OLS
on those same observations. This demonstrates conditioning, not a universal need
for scaling every model. Across development folds OLS RMSE=21.4877, GD=21.4877,
and temporal GBR=13.9723; linear interpretability costs prediction accuracy here.

**Limits.** Global linear trends cannot represent all plateau/degradation
nonlinearities. Coefficients of correlated sensors are unstable and not causal.
The audit convergence curves are diagnostics, never an early-stopping selector.

## 4. Ridge and Lasso (`linear_models.py:LinearRegressor`)

**Problem and suitability.** Sensor multicollinearity motivates shrinkage;
redundant predictors motivate possible sparsity.

**Mathematics and optimization.** Ridge adds `lambda_2 ||w_slopes||^2/2`, excluding
the intercept. Its gradient adds lambda_2 w to slopes. The analytical solution
uses augmented least squares `[Z; sqrt(n lambda_2) D]` and `[y;0]`, with D's
intercept entry zero. The sklearn comparison uses Ridge alpha=n*lambda_2.
Lasso adds `lambda_1 ||w_slopes||_1`. Because |w| is nondifferentiable at zero,
`solver='proximal'` performs a gradient step on the smooth objective and then
soft-thresholds slopes: `soft(u,eta lambda)=sign(u) max(|u|-eta lambda,0)`.
The intercept is not thresholded. sklearn Lasso alpha equals lambda_1 under the
same mean-loss convention. Ordinary GD with an L1 penalty is explicitly rejected.

**Assumptions and parameters.** Standardization makes penalties comparable
across features. Shrinkage trades some bias for lower variance; sparsity is
useful only if dropping coefficients preserves generalization. Tested ridge
strengths are .001,.1,1 and Lasso .01,.1,1. Positive L2 also stabilizes rank-deficient
problems; L1 solutions can be nonunique with strongly redundant features.

**Alternatives and evidence.** Ridge .1 improves mean CV RMSE slightly over OLS
(21.2166 vs 21.4877), without approaching temporal GBR. PCA-ridge does not improve
it. Actual-data analytical ridge agrees with sklearn within 1.4e-12 cycles;
proximal Lasso .1 agrees within 1.8e-5 and converges in 3,242 iterations. Lasso
.01 retains all 15 slopes in every fold; .1 retains 14–15 and 1 retains 13–14.
Larger penalties make modestly sparser models but worse predictive scores here.

**Limits.** Sparse coefficients do not prove sensor irrelevance or identify a
unique physical cause. Penalized covariance eigen-directions can include useful
weak signals. Penalty values must be matched to the objective convention when
comparing libraries.

## 5. Weighted KNN (`neighbors.py:WeightedKNN`)

**Problem and suitability.** Similar recent sensor trajectories may imply similar
remaining life without a global linear relationship. KNN provides a local baseline
for both regression and classification.

**Mathematics and computation.** Euclidean distance is `sqrt(sum (x-z)^2)`, Manhattan
is `sum |x-z|`, and Mahalanobis is `sqrt((x-z)' Sigma_reg^-1 (x-z))`.
Training covariance is regularized by `.01 trace(Sigma)/p I`; a pseudoinverse is
used, fitted only on training rows. Exact pairwise distances use `scipy.cdist` in
128-query chunks. Stable sorting breaks equal-distance ties by training row.
Regression predicts `sum_i a_i y_i/sum_i a_i`; class posteriors sum neighbor
weights within each class. Weights are either uniform or 1/d. If any selected
neighbors have zero distance, only these exact matches vote. Probability rows
are normalized after accumulation to avoid roundoff values slightly above one.

**Assumptions and parameters.** Distances in the chosen geometry capture useful
local similarity; observations need suitable scaling. K=5,15,35, three distances,
uniform/distance weights, raw/temporal/PCA features are compared selectively.
Equal-budget 40-row-per-engine sampling reduces the dominance of longer engines;
it does not guarantee one neighbor per engine and correlated neighbors remain.

**Alternatives and evidence.** Reference tests match sklearn distances,
regression predictions and class probabilities for all six distance/weight
combinations. Raw Euclidean k=15 mean CV RMSE=17.1564; uniform=17.1828;
Manhattan=17.3212; Mahalanobis=28.0117; temporal k=15=16.1111.
An equal-sized cycle-uniform random training sample yields 18.3648, worse than
engine-balanced sampling in this comparison; sample selection and engine weighting
both change, so this is not an isolated causal engine-weight effect. Raw KNN
beats raw OLS but loses to temporal GBR. PCA95/whitened-coordinate distances
worsen regression to 22.9246.

**Limits.** Exact retrieval still scales with training size; bounded training
and query chunks make this run feasible, not arbitrarily scalable. Euclidean
geometry can exploit correlated signal; covariance whitening can magnify noisy
low-variance directions. A small sampled neighbor library discards some fine
trajectory resolution. Local estimates are not intrinsically calibrated risks.

## 6. Gaussian Bayes (`gaussian_bayes.py:GaussianBayes`)

**Problem and suitability.** earlier baseline analysis found correlated sensor shifts. Generative
classifiers test whether modeling those dependencies improves stage estimates
relative to a conditional-independence model.

**Mathematics and estimation.** Class priors are n_c/n, means and covariances are
class-conditional MLEs. Bayes decision uses
`log p(c|x) = log pi_c + log p(x|c) - logsumexp_c(log pi_c+log p(x|c))`.
Diagonal mode assumes conditional sensor independence, summing univariate
Gaussian log densities with a global variance-smoothing epsilon, matching
sklearn GaussianNB's convention. Full mode uses separate covariances:
`log p(x|c)=-[p log(2pi)+log det(Sigma_c)+(x-mu_c)'Sigma_c^-1(x-mu_c)]/2`.
Shared mode pools class covariances weighted by class counts. Full/shared matrices
receive isotropic ridge `.01 trace(Sigma)/p` plus numerical epsilon. Log determinants
use `slogdet`; precision matrices are computed with linear solves. Posterior
normalization is in log space.

**Assumptions and parameters.** Gaussian class-conditional approximation,
representative priors and sufficient class data. Diagonal independence is stronger
than shared/full Gaussian assumptions. Shared covariance induces linear decision
boundaries (generative LDA); distinct covariance induces quadratic boundaries
(QDA). Fisher LDA projection and a shared Gaussian classifier are related but
serve different roles in this code.

**Alternatives and evidence.** Naive Bayes, shared/full Gaussians, logistic and
SVM use identical raw data. Raw mean macro-F1: diagonal=.6617, shared=.7347,
full=.7168, logistic=.7364, linear SVM=.7625. Modeling dependence helps relative
to diagonal Bayes; additional full-covariance flexibility does not beat shared
covariance here. PCA95 full Bayes reaches .7472. Tests match GaussianNB and
SciPy multivariate Gaussian log densities, including extreme stable posteriors.

**Limits.** Good classification does not validate Gaussian density assumptions.
Covariance estimates can be noisy, and posterior confidence can be poor even
when MAP labels are useful. Historical cycle correlation makes likelihood-based
independence interpretations approximate. Probability calibration is evaluated
separately in the failure-risk experiments.

## 7. Logistic and Bayesian logistic (`linear_models.py:LogisticGD`, `bayesian_logistic.py`)

**Problem and suitability.** Need discriminative, interpretable failure-horizon
probabilities and an explicit contrast between point estimates and parameter
uncertainty.

**Mathematics and optimization.** p=expit(Zw), binary mean cross-entropy
`J=mean(logaddexp(0,Zw)-y Zw)+lambda ||w_slopes||^2/2`, gradient
`Z'(p-y)/n + lambda D w`. `expit` and `logaddexp` avoid overflow.
Batch descent uses a conservative Lipschitz bound
`.25 lambda_max(Z'Z/n)+lambda`; intercept is unpenalized. Reference sklearn
C is `1/(n lambda)`, not 1/lambda, because sklearn's usual penalized summed-loss
and the custom mean-loss objectives must match. This is binary logistic; sklearn
multinomial logistic handles three-class comparisons.

earlier baseline analysis's repaired `LaplaceLogistic` is retained: it minimizes summed Bernoulli
negative log likelihood plus slope Gaussian-prior penalty, then uses the exact
matching Hessian inverse as a local Gaussian parameter posterior. Sampling that
posterior gives credible intervals on conditional failure probability. The prior
and objective differ from the fixed .001 mean-loss custom GD control; their scores
are comparisons of estimators, not an identical-regularization proof.

**Assumptions and parameters.** Linear log odds in transformed features; L2
strength, learning rate and tolerance affect optimization. Frequentist point
estimates do not themselves provide posterior parameter uncertainty. The Bayesian
model's independent-cycle likelihood is a working approximation and can produce
intervals too narrow for engine-level uncertainty.

**Alternatives and evidence.** Actual-data custom logistic converges in 5,489
iterations (strict numerical-reference tolerance) and differs from sklearn by at
most 2.84e-6 in audit probability. Custom and Laplace horizon-60 audit ROC-AUC
both equal .9975; Brier losses are about .02635 and .02673, respectively.
Bayesian credible probability width averages .06784. These are the same audit
inspections but different estimators/prior conventions; no Bayesian superiority
is claimed. Failure risk also compares age-only logistic, Gaussian, trees, boosting,
Markov and HMM-derived predictions across four horizons.

**Limits.** Binary classes need both outcomes in fitting/calibration. Parameter
credible intervals are neither RUL prediction intervals nor metric confidence
intervals. Coefficient correlation and engine dependence limit interpretation.
Cost-threshold and calibration analyses appear in PROBABILISTIC_MODELLING.md.

## 8. SVM (library `sklearn.svm.SVC` reused)

**Problem and suitability.** Determine whether nonlinear stage boundaries help
beyond linear separation after meaningful feature construction.

**Objective and estimation.** A soft-margin linear SVM minimizes
`||w||^2/2 + C sum_i max(0,1-y_i(w'x_i+b))`. Support vectors determine the margin.
RBF kernels `exp(-gamma ||x-z||^2)` supply nonlinear implicit features. C trades
margin width against violations; gamma sets locality. Scaling is fitted within
folds. Multiclass SVC uses one-vs-one decisions.

**Assumptions and hyperparameters.** A useful margin geometry exists and selected
regularization generalizes. Bounded comparisons use linear C=1, RBF C=1 or 10,
gamma='scale' or .01; raw/PCA/LDA and temporal alternatives are targeted, not a
large Cartesian grid. Polynomial kernels were omitted because RBF already tests
nonlinearity and adds sufficient bounded alternatives. No custom QP solver is needed.

**Alternatives and evidence.** Temporal linear SVM has best stage CV macro-F1
.7794 +/- .0307; temporal RBF C10=.7318. Raw linear=.7625 versus raw RBF C1=.7367.
Kernel nonlinearity does not improve these controlled stage comparisons. The
selected audit macro-F1 falls to .6955, with warn recall .30; overall accuracy .825
would hide this weakness. Support-vector counts and fit times are saved per fold.

**Limits.** This bounded grid cannot rule out all useful nonlinear kernels.
SVC's internal probability-fitting CV would not be engine-grouped, so
`probability=False` is retained and probability metrics are omitted for these
margin-only stage models. Risk calibration uses explicit held-out engine groups
for models that produce probabilities.

## 9. Trees and ensembles (existing sklearn implementations reused)

**Problem and suitability.** Piecewise nonlinear effects, interactions and
plateaus can defeat global linear models. Trees supply readable partitions;
ensembles test variance reduction and sequential fitting.

**Mathematics and estimation.** CART greedily maximizes parent-minus-weighted-child
impurity reduction. Classification criteria are Gini `1-sum p_c^2` or entropy
`-sum p_c log p_c`; regression uses squared-error reduction. Depth and minimum leaf
size constrain complexity. Random forests bootstrap observations and randomly
subsample split features to decorrelate trees, reducing averaging variance.
Gradient boosting sequentially fits negative gradients of the chosen loss; here
squared-error regression and multinomial/binary log loss classifications.
AdaBoost adds weak trees by upweighting misclassified training examples;
this pinned sklearn uses its available AdaBoostClassifier implementation rather
than assuming a particular historical SAMME.R interface. Voting regressor averages
RF80, GBR100 and ridge .1 predictions with fixed equal weights.

**Assumptions and hyperparameters.** Flexible partitions have enough representative
training engines. CV examines CART depths 3/6 and Gini/entropy, RF80/min leaf5,
GBR100/learning rate .05/depth3, GBC80/depth2, AdaBoost60/rate .5.
Risk sweeps use documented smaller 60-estimator controls. All random seeds are 42.
Forest bootstrap resamples cycles, not engines; no independence-based forest
uncertainty claim is made. Equal engine budgets help training representation.

**Alternatives and evidence.** Raw/temporal/PCA GBR, RF, shallow trees, voting,
linear models and KNN are compared. Best regression is temporal GBR, mean grouped
RMSE=13.9723 +/-1.9499 versus raw GBR=17.2001 and raw OLS=21.4877.
An audit with 20 engines/four inspections gives RMSE=11.6784; it is a different
estimand from earlier baseline analysis's official-test RMSE=13.3563, so it is not a new test record.
For stages, AdaBoost=.7051 and GBC=.6805 macro-F1 do not beat the selected SVM.

**Limits.** Impurity importance can favor variable/high-cardinality predictors
and arbitrarily split credit among correlated sensors. Held-out permutation
importance (five repeats, fixed selected regressor) measures score sensitivity,
not causal importance. Permutations across audit inspections break natural
history correlations; results are descriptive, not independent-observation tests.
These diagnostics did not revise feature selection on the audit set.

## 10. Operating regimes and clustering (`clustering.py`, `regime_normalization.py`)

**Problem and suitability.** FD002 sensors mix operational and degradation shifts.
Unsupervised setting clusters can motivate condition-aware normalization.

**Mathematics and estimation.** Custom K-means uses distance-weighted initialization,
nearest-center assignment, mean-centroid updates, inertia `sum ||x_i-mu_z_i||^2`,
movement tolerance, five starts and reseeding empty centers to poorly represented
points. It is compared with sklearn on standardized operating settings only.
Library Gaussian mixtures use EM: E-step posterior responsibilities, M-step
weights/means/covariances; log likelihood, AIC/BIC compare 4/6/8 components with
diagonal/full covariance. Ward, complete and average hierarchical linkage describe
156 full-life, regime-normalized training engine profiles. Ward minimizes increased
within-cluster squared dispersion; complete uses maximum pair distance; average
uses average pair distance. These profiles are retrospective and excluded from
predictive features.

`RegimeNormalizer` fits operating-setting scale and six-center K-means on the
relevant training sample, then per-regime sensor means/standard deviations.
Inference assigns its current settings to a center and normalizes current sensors;
cycle is retained. All these transformations refit within prediction CV folds.
Global controls include operating settings so the model can learn condition effects.

**Assumptions and parameters.** Six is motivated by the original FD002 simulation
context, not selected using a predictive audit score. Stable operating regimes
have comparable sensor distributions; within-regime means mix health stages and
are not automatically healthy-reference baselines. K=4/6/8 diagnostics, mixture
covariance choices and linkage methods test sensitivity.

**Alternatives and evidence.** Six-center NumPy/sklearn assignment ARI=1 and inertia
agrees to roundoff; audit operating silhouette=.99709 versus .85538 at k=4.
ARI here compares algorithms, not known physical labels. FD002 five-fold GBR
mean RMSE is 20.9732 globally scaled, 17.5688 regime normalized, 18.4395 regime
normalized + PCA95. Ridge similarly improves from 31.9714 to 21.4292.
Thus condition normalization helps; additional PCA does not improve those models.

**Limits.** No claim identifies physical failure modes from clusters. Different
K-means starts can find local minima; mixture BIC's iid observation assumption is
imperfect for correlated cycles. Hierarchical resampling requires future lifetime
and is descriptive only. Learned normalization can still entangle wear and regime
if their prevalence changes. The retained official FD003/FD004 benchmark is described in the root README.
