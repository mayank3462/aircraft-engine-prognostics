"""Engine-endpoint split conformal intervals and held-out probability calibration."""
import numpy as np
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression


class SplitConformal:
    def __init__(self,alpha=.1):
        if not 0<alpha<1: raise ValueError('alpha must be in (0,1)')
        self.alpha=alpha

    def fit(self,y,pred,groups):
        y,pred,groups=np.asarray(y),np.asarray(pred),np.asarray(groups)
        if not len(y) or len(np.unique(groups))!=len(y):
            raise ValueError('Use exactly one calibration endpoint per engine')
        if len(pred)!=len(y) or not np.isfinite(y-pred).all(): raise ValueError('Invalid residuals')
        rank=int(np.ceil((len(y)+1)*(1-self.alpha)))
        self.quantile_=np.inf if rank>len(y) else float(np.sort(np.abs(y-pred))[rank-1])
        self.n_calibration_=len(y)
        return self

    def predict_interval(self,pred):
        pred=np.asarray(pred,float)
        return np.column_stack([pred-self.quantile_,pred+self.quantile_])


class SigmoidCalibration:
    """Platt-style calibration on frozen-model, engine-held-out predictions."""
    def fit(self,probabilities,y):
        if len(np.unique(y))!=2: raise ValueError('Calibration requires both classes')
        self.model_=LogisticRegression(C=1e6,max_iter=2000).fit(
            logit(np.clip(probabilities,1e-8,1-1e-8)).reshape(-1,1),y)
        return self

    def predict(self,probabilities):
        return self.model_.predict_proba(logit(np.clip(probabilities,1e-8,1-1e-8)).reshape(-1,1))[:,1]


def interval_metrics(y,interval):
    y=np.asarray(y); v=np.asarray(interval)
    return dict(coverage=float(np.mean((y>=v[:,0])&(y<=v[:,1]))),
                mean_width=float(np.mean(v[:,1]-v[:,0])),n=len(y))


def engine_bootstrap_interval(groups,statistic,replicates=1000,seed=42):
    """Percentile metric CI; statistic accepts resampled observation indices.

    Every selected engine contributes its complete block of inspection observations.
    This describes the inspection population, not independent cycle sampling.
    """
    g=np.asarray(groups);units=np.unique(g)
    blocks=[np.flatnonzero(g==unit) for unit in units]
    rng=np.random.default_rng(seed)
    estimates=[]
    for _ in range(replicates):
        idx=np.concatenate([blocks[j] for j in rng.integers(0,len(units),len(units))])
        estimates.append(float(statistic(idx)))
    return dict(estimate=float(statistic(np.arange(len(g)))),
                ci95=np.quantile(estimates,[.025,.975]).tolist(),
                n_engines=len(units),replicates=replicates)
