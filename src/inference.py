"""Engine-block confidence intervals, paired loss tests and horizon coherence."""
import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from statistical_analysis import benjamini_hochberg


def engine_indices(groups,replicates=2000,seed=42):
    groups=np.asarray(groups)
    if groups.ndim!=1 or not len(groups): raise ValueError('Nonempty one-dimensional groups required')
    units=np.unique(groups);blocks=[np.flatnonzero(groups==u) for u in units]
    rng=np.random.default_rng(seed)
    for _ in range(replicates):
        yield np.concatenate([blocks[i] for i in rng.integers(0,len(units),len(units))])


def bootstrap_metrics(groups,statistic,replicates=2000,seed=42):
    """statistic(indices) -> dict; undefined metrics are NaN and counted, not zero."""
    point=statistic(np.arange(len(groups)))
    samples={name:[] for name in point}
    for idx in engine_indices(groups,replicates,seed):
        result=statistic(idx)
        for name in point:
            value=result.get(name,np.nan)
            if np.isfinite(value):samples[name].append(float(value))
    out={}
    for name,value in point.items():
        values=samples[name]
        out[name]=dict(estimate=float(value) if np.isfinite(value) else None,
            ci95=np.quantile(values,[.025,.975]).tolist() if values else None,
            valid_replicates=len(values),undefined_replicates=replicates-len(values))
    return dict(n_engines=len(np.unique(groups)),replicates=replicates,metrics=out,
                uncertainty='Conditional on fitted models and inspection sampling; no retraining')


def paired_engine_comparison(groups,baseline_loss,candidate_loss,replicates=2000,seed=42):
    """Two-sided engine-level sign-flip test; candidate-minus-baseline mean loss.

    H0: exchangeable loss signs within independent engines (symmetric zero shift).
    Not a t-test on overlapping fold scores. For OOF data, shared fitted training
    sets still induce dependence, so label those analyses descriptive/exploratory.
    """
    groups=np.asarray(groups);a=np.asarray(baseline_loss,float);b=np.asarray(candidate_loss,float)
    if a.shape!=b.shape or len(a)!=len(groups) or not np.isfinite(a-b).all():
        raise ValueError('Matched finite losses required')
    units=np.unique(groups);d=np.array([np.mean((b-a)[groups==u]) for u in units])
    rng=np.random.default_rng(seed); observed=float(d.mean())
    null=(rng.choice([-1.,1.],size=(replicates,len(d)))*d).mean(axis=1)
    p=float((1+np.sum(np.abs(null)>=abs(observed)-1e-15))/(replicates+1))
    boot=d[rng.integers(0,len(d),(replicates,len(d)))].mean(axis=1)
    sd=d.std(ddof=1) if len(d)>1 else 0.
    return dict(n_engines=len(d),null='Zero symmetric engine-level paired mean loss difference',
        alternative='Nonzero paired mean loss difference',statistic=observed,p_value=p,
        effect_cohen_dz=float(observed/sd) if sd>1e-12 else None,
        ci95=np.quantile(boot,[.025,.975]).tolist(),replicates=replicates,
        direction='Negative candidate-minus-baseline loss favors candidate',
        assumptions='Independent engine loss pairs; sign exchangeability/symmetry under null')


def adjust_comparisons(rows):
    q=benjamini_hochberg([row['p_value'] for row in rows])
    p=np.array([row['p_value'] for row in rows]);order=np.argsort(p)
    holm=np.empty(len(rows));holm[order]=np.minimum(1.,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    for row,value,corrected in zip(rows,q,holm):
        row['bh_q_value']=float(value)
        row['holm_p_value']=float(corrected)
        row['conclusion']='Evidence of a paired loss difference (exploratory)' if corrected<.05 else 'Insufficient evidence; not equivalence'
    return rows


def coherent_horizons(probabilities):
    """Euclidean projection onto nondecreasing horizon probabilities, no labels."""
    p=np.asarray(probabilities,float)
    if p.ndim!=2 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Finite probability matrix in [0,1] required')
    x=np.arange(p.shape[1])
    return np.array([IsotonicRegression(increasing=True,y_min=0,y_max=1).fit_transform(x,row) for row in p])


def monotonicity_report(probabilities):
    p=np.asarray(probabilities,float);d=np.diff(p,axis=1)
    return dict(n_observations=len(p),violating_observations=int(np.sum((d < -1e-12).any(axis=1))),
        adjacent_violations=int(np.sum(d < -1e-12)),max_downward_step=float(max(0.,-d.min())))


def binomial_coverage_interval(covered,total,confidence=.95):
    if not 0<=covered<=total or total<1:raise ValueError('Invalid coverage counts')
    a=(1-confidence)/2
    lo=0. if covered==0 else float(stats.beta.ppf(a,covered,total-covered+1))
    hi=1. if covered==total else float(stats.beta.ppf(1-a,covered+1,total-covered))
    return dict(covered=int(covered),total=int(total),coverage=covered/total,ci95=[lo,hi],
                method='Clopper-Pearson; independent engine coverage indicators conditional on fitted procedure')
