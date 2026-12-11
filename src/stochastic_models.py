"""Absorbing health chains and log-domain causal Gaussian-HMM filtering."""
import numpy as np
from scipy.special import logsumexp


def health_states(rul):
    """0 healthy>60; 1 degrading 30<RUL<=60; 2 critical 0<RUL<=30; 3 failed RUL=0."""
    r=np.asarray(rul)
    if np.any(r<0): raise ValueError('Negative RUL')
    return np.select([r==0,r<=30,r<=60],[3,2,1],default=0).astype(int)


class AbsorbingHealthChain:
    def __init__(self,smoothing=.5): self.smoothing=smoothing

    def fit(self,frame):
        if self.smoothing<0: raise ValueError('Negative smoothing')
        self.counts_=np.zeros((4,4))
        for _,g in frame.sort_values(['unit','cycle']).groupby('unit'):
            s=health_states(g.RUL_uncapped if 'RUL_uncapped' in g else g.RUL)
            # Count only consecutive observed cycles, never engine boundaries.
            consecutive=np.diff(g.cycle.to_numpy())==1
            np.add.at(self.counts_,(s[:-1][consecutive],s[1:][consecutive]),1)
        # Ordered states allow self/next transitions only; failure is absorbing.
        # This structural assumption is stronger than unconstrained smoothing.
        self.transition_=np.zeros((4,4))
        for k in range(3):
            row=self.counts_[k,k:k+2]+self.smoothing
            if not row.sum(): raise ValueError('Unobserved transient state; use positive smoothing')
            self.transition_[k,k:k+2]=row/row.sum()
        self.transition_[3,3]=1.
        self.fundamental_=np.linalg.solve(np.eye(3)-self.transition_[:3,:3],np.eye(3))
        self.expected_time_=self.fundamental_@np.ones(3)
        return self

    def multistep(self,horizon):
        if int(horizon)!=horizon or horizon<0: raise ValueError('Integer nonnegative horizon required')
        return np.linalg.matrix_power(self.transition_,int(horizon))

    def failure_probability(self,state_probabilities,horizon):
        p=np.asarray(state_probabilities,float)
        if p.shape[-1]!=4 or np.any(p<0) or not np.allclose(p.sum(axis=-1),1):
            raise ValueError('Invalid state probabilities')
        return np.clip(p@self.multistep(horizon)[:,3],0,1)


def filter_log_emissions(log_emissions,start_probability,transition):
    """Forward filtering only. Row t uses emissions 0..t and no later rows."""
    e=np.asarray(log_emissions,float); start=np.asarray(start_probability,float)
    transition=np.asarray(transition,float)
    if (start.ndim!=1 or e.ndim!=2 or e.shape[1]!=len(start)
            or transition.shape!=(len(start),len(start))
            or np.isnan(e).any() or np.isposinf(e).any()):
        raise ValueError('Incompatible state dimensions or invalid log emissions')
    if not np.isclose(start.sum(),1) or not np.allclose(transition.sum(axis=1),1):
        raise ValueError('Probabilities must normalize')
    if np.any(start<0) or np.any(transition<0): raise ValueError('Negative probabilities')
    with np.errstate(divide='ignore'):
        logstart=np.log(start); logtrans=np.log(transition)
    posterior=[]; loglik=0.; previous=None
    for row in e:
        prior=logstart if previous is None else logsumexp(previous[:,None]+logtrans,axis=0)
        current=prior+row; normalizer=logsumexp(current)
        if not np.isfinite(normalizer): raise ValueError('Zero emission likelihood')
        previous=current-normalizer; posterior.append(np.exp(previous)); loglik+=normalizer
    return np.asarray(posterior),float(loglik)


def gaussian_log_emissions(model,X):
    """Public-parameter Gaussian log densities for each observation and state."""
    x=np.asarray(X,float); means=model.means_; covars=model.covars_
    emissions=[]
    for mu,cov in zip(means,covars):
        # hmmlearn exposes diagonal covariance as full diagonal matrices.
        if np.ndim(cov)==1: cov=np.diag(cov)
        sign,logdet=np.linalg.slogdet(cov)
        if sign<=0: raise ValueError('Invalid Gaussian emission covariance')
        d=x-mu
        quad=np.einsum('ni,in->n',d,np.linalg.solve(cov,d.T))
        emissions.append(-.5*(x.shape[1]*np.log(2*np.pi)+logdet+quad))
    return np.column_stack(emissions)


def gaussian_hmm_filter(model,X):
    """Public-parameter Gaussian emissions; supports fitted diagonal GaussianHMM."""
    return filter_log_emissions(gaussian_log_emissions(model,X),model.startprob_,model.transmat_)
