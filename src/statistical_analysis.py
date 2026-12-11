"""Engine-level inference, lifetime MLE and age-conditioned population risk."""
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

DISTRIBUTIONS = {'gaussian': stats.norm, 'exponential': stats.expon,
                 'gamma': stats.gamma, 'weibull': stats.weibull_min, 'lognormal': stats.lognorm}


def mle(sample, family):
    """Fit location-scale normal or zero-location positive-support families.

    Explicit normal and exponential MLE, gamma log-parameter optimization.
    Return SciPy-compatible parameter tuples for pdf/cdf/logsf/rvs.
    """
    x = np.asarray(sample, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.var(x) <= 0:
        raise ValueError('Need a finite nonconstant one-dimensional sample')
    if family not in DISTRIBUTIONS:
        raise ValueError('Unknown family')
    if family == 'gaussian':
        return (float(x.mean()), float(np.sqrt(np.mean((x-x.mean())**2))))
    if np.any(x <= 0):
        raise ValueError('Positive-support distributions require positive samples')
    if family == 'exponential':
        return (0., float(x.mean()))
    if family == 'gamma':
        # ell = (k-1) sum(log x) - sum(x)/theta - n[k log(theta)+log Gamma(k)].
        shape = x.mean()**2/x.var()
        def nll(z):
            k, theta = np.exp(z)
            return len(x)*(special.gammaln(k)+k*np.log(theta))-(k-1)*np.log(x).sum()+x.sum()/theta
        fit = optimize.minimize(nll, np.log([shape, x.var()/x.mean()]),
                                method='L-BFGS-B', bounds=[(-12, 16), (-16, 20)])
        if not fit.success:
            raise RuntimeError(f'Gamma MLE failed: {fit.message}')
        k, theta = np.exp(fit.x)
        return (float(k), 0., float(theta))
    return tuple(float(v) for v in DISTRIBUTIONS[family].fit(x, floc=0))


def fit_lifetimes(sample, bootstrap=199, seed=42):
    """Refitted parametric-bootstrap KS p-values, AIC/BIC and MLE crosschecks."""
    x = np.asarray(sample, float)
    rng = np.random.default_rng(seed)
    rows = []
    for family, dist in DISTRIBUTIONS.items():
        params = mle(x, family)
        ll = float(dist.logpdf(x, *params).sum())
        k = 1 if family == 'exponential' else 2
        ks = float(stats.kstest(x, lambda v: dist.cdf(v, *params)).statistic)
        boot = []
        for _ in range(bootstrap):
            y = dist.rvs(*params, size=len(x), random_state=rng)
            bp = mle(y, family)
            boot.append(stats.kstest(y, lambda v: dist.cdf(v, *bp)).statistic)
        scipy_params = dist.fit(x) if family == 'gaussian' else dist.fit(x, floc=0)
        scipy_ll = float(dist.logpdf(x, *scipy_params).sum())
        rows.append(dict(family=family, n=len(x), parameters=list(params), log_likelihood=ll,
                         aic=2*k-2*ll, bic=k*np.log(len(x))-2*ll, ks=ks,
                         bootstrap_ks_p=(1+np.sum(np.array(boot)>=ks))/(bootstrap+1),
                         bootstrap_replicates=bootstrap, scipy_parameters=list(scipy_params),
                         scipy_loglik_difference=ll-scipy_ll))
    return pd.DataFrame(rows).sort_values('aic').reset_index(drop=True)


def conditional_failure(age, horizon, family, parameters):
    """1 - S(t+h)/S(t), evaluated in log space to avoid CDF cancellation.

    Undefined when numerical survival at t is exactly zero: return NaN.
    """
    age, horizon = np.broadcast_arrays(np.asarray(age, float), np.asarray(horizon, float))
    if np.any(age < 0) or np.any(horizon < 0):
        raise ValueError('Age and horizon must be nonnegative')
    dist = DISTRIBUTIONS[family]
    l0, l1 = dist.logsf(age, *parameters), dist.logsf(age+horizon, *parameters)
    with np.errstate(invalid='ignore'):
        risk = np.clip(-np.expm1(l1-l0), 0., 1.)
    return np.where(np.isfinite(l0), risk, np.nan)


def benjamini_hochberg(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    ranked = p[order]*len(p)/np.arange(1, len(p)+1)
    out = np.empty(len(p))
    out[order] = np.minimum(1., np.minimum.accumulate(ranked[::-1])[::-1])
    return out


def paired_sensor_tests(frame, sensors):
    """H0: mean within-engine late-minus-healthy shift is zero.

    Health summaries RUL>60 and RUL<=30, one paired observation per engine.
    Signed-rank tests complement t tests; both families receive BH correction.
    """
    rows = []
    for sensor in sensors:
        early = frame[frame.RUL > 60].groupby('unit')[sensor].mean()
        late = frame[frame.RUL <= 30].groupby('unit')[sensor].mean()
        pair = pd.concat([early.rename('early'), late.rename('late')], axis=1).dropna()
        d = (pair.late-pair.early).to_numpy()
        n = len(d)
        sd = d.std(ddof=1) if n > 1 else 0.
        if n < 2 or (sd < 1e-12 and (not n or abs(d.mean()) < 1e-12)):
            t, p, w, wp, effect = 0., 1., 0., 1., 0.
            ci = (float(d.mean()) if n else np.nan,)*2
        elif sd < 1e-12:
            # A nonzero deterministic shift has no finite standardized effect.
            # Use signed-rank inference rather than dividing by numerical zero.
            w, wp = stats.wilcoxon(d)
            t, p, effect = np.nan, wp, np.nan
            ci = (float(d.mean()), float(d.mean()))
        else:
            t, p = stats.ttest_rel(pair.late, pair.early)
            w, wp = stats.wilcoxon(d)
            effect = d.mean()/sd
            half = stats.t.ppf(.975, n-1)*sd/np.sqrt(n)
            ci = (d.mean()-half, d.mean()+half)
        rows.append(dict(sensor=sensor, n_engines=n, healthy_mean=pair.early.mean(),
                         critical_mean=pair.late.mean(), mean_shift=d.mean() if n else np.nan,
                         shift_ci_low=ci[0], shift_ci_high=ci[1], paired_t=t, p_value=p,
                         wilcoxon_statistic=w, wilcoxon_p=wp, cohen_dz=effect))
    table = pd.DataFrame(rows)
    table['q_value'] = benjamini_hochberg(table.p_value)
    table['wilcoxon_q'] = benjamini_hochberg(table.wilcoxon_p)
    return table


def descriptive(frame, sensors, groups=None):
    def summarize(f):
        x = f[sensors]
        out = x.describe(percentiles=[.05, .25, .5, .75, .95]).T
        out['variance'] = x.var()
        out['skewness'] = x.skew()
        out['excess_kurtosis'] = x.kurt()
        return out.rename_axis('sensor').reset_index()
    if not groups:
        return summarize(frame)
    tables = []
    for keys, f in frame.groupby(groups, observed=True):
        tab = summarize(f)
        keys = keys if isinstance(keys, tuple) else (keys,)
        for name, value in zip(groups, keys):
            tab[name] = value
        tables.append(tab)
    return pd.concat(tables, ignore_index=True)


def sensor_gaussian_check(frame, sensor):
    """One mean per engine within a health/condition stratum, reducing dependence."""
    means = frame.groupby('unit')[sensor].mean().dropna().to_numpy()
    if len(means) < 8 or means.std() < 1e-12:
        return dict(sensor=sensor, n_engines=len(means), status='insufficient variation')
    p = mle(means, 'gaussian')
    ad = stats.anderson(means, dist='norm')
    return dict(sensor=sensor, n_engines=len(means), mean=p[0], sigma=p[1],
                anderson_darling=float(ad.statistic), critical_5pct=float(ad.critical_values[2]),
                status='engine means; not a test of independent cycle residuals')
