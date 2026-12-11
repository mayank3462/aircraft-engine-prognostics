"""Stable least squares, batch/proximal descent, and binary logistic descent."""
import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin


def linear_objective_gradient(w, X, y, l2=0.):
    """Half MSE plus half l2*||slopes||^2; intercept is column zero."""
    x=np.asarray(X,float); y=np.asarray(y,float); w=np.asarray(w,float)
    penalty=w.copy(); penalty[0]=0
    error=x@w-y
    return (.5*np.mean(error**2)+.5*l2*(penalty@penalty),
            x.T@error/len(y)+l2*penalty)


def logistic_objective_gradient(w, X, y, l2=0.):
    x=np.asarray(X,float); y=np.asarray(y,float); w=np.asarray(w,float)
    penalty=w.copy(); penalty[0]=0
    eta=x@w
    return (np.mean(np.logaddexp(0,eta)-y*eta)+.5*l2*(penalty@penalty),
            x.T@(expit(eta)-y)/len(y)+l2*penalty)


class LinearRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, solver='analytic', l2=0., l1=0., learning_rate=None, max_iter=10000, tol=1e-7):
        self.solver=solver; self.l2=l2; self.l1=l1; self.learning_rate=learning_rate
        self.max_iter=max_iter; self.tol=tol

    def fit(self, X, y):
        x=np.asarray(X,float); y=np.asarray(y,float)
        z=np.column_stack([np.ones(len(x)),x]); n,p=z.shape
        if self.l1 < 0 or self.l2 < 0: raise ValueError('Penalties must be nonnegative')
        penalty=np.r_[0.,np.ones(p-1)]
        self.history_=[]
        if self.solver=='analytic':
            if self.l1: raise ValueError('L1 requires proximal optimization')
            if self.l2:
                za=np.vstack([z,np.diag(np.sqrt(n*self.l2*penalty))])
                ya=np.r_[y,np.zeros(p)]
            else: za,ya=z,y
            w=np.linalg.lstsq(za,ya,rcond=None)[0]
            self.n_iter_=1; self.converged_=True
        elif self.solver in ['gd','proximal']:
            if self.l1 and self.solver!='proximal': raise ValueError('Use proximal solver for L1')
            gram=z.T@z/n; cross=z.T@y/n
            h=gram+self.l2*np.diag(penalty)
            lipschitz=max(np.linalg.eigvalsh(h)[-1],1e-12)
            step=1/lipschitz if self.learning_rate is None else self.learning_rate
            if step<=0 or step>=2/lipschitz: raise ValueError('Step must be in (0, 2/L)')
            w=np.zeros(p); self.converged_=False
            for i in range(self.max_iter):
                grad=h@w-cross
                new=w-step*grad
                if self.l1:
                    new[1:]=np.sign(new[1:])*np.maximum(np.abs(new[1:])-step*self.l1,0.)
                if i%20==0 or i==self.max_iter-1:
                    loss=.5*(w@gram@w-2*w@cross+np.mean(y*y))+.5*self.l2*np.sum(w[1:]**2)+self.l1*np.sum(np.abs(w[1:]))
                    self.history_.append(dict(iteration=i,objective=float(loss),weights=w.tolist()))
                if np.max(np.abs(new-w))/step < self.tol:
                    self.converged_=True; w=new; break
                w=new
            self.n_iter_=i+1
        else: raise ValueError('Unknown solver')
        self.intercept_=float(w[0]); self.coef_=w[1:]; self.weights_=w
        self.objective_=linear_objective_gradient(w,z,y,self.l2)[0]+self.l1*np.abs(w[1:]).sum()
        return self

    def predict(self, X): return np.asarray(X,float)@self.coef_+self.intercept_


class LogisticGD(ClassifierMixin, BaseEstimator):
    def __init__(self, l2=.001, max_iter=5000, tol=1e-6, learning_rate=None):
        self.l2=l2; self.max_iter=max_iter; self.tol=tol; self.learning_rate=learning_rate

    def fit(self, X, y):
        x=np.asarray(X,float); y=np.asarray(y)
        self.classes_, yi=np.unique(y,return_inverse=True)
        if len(self.classes_)!=2: raise ValueError('Binary classifier needs two classes')
        if self.l2<0: raise ValueError('Penalty must be nonnegative')
        z=np.column_stack([np.ones(len(x)),x]); penalty=np.r_[0.,np.ones(x.shape[1])]
        L=.25*np.linalg.eigvalsh(z.T@z/len(z))[-1]+self.l2
        step=1/L if self.learning_rate is None else self.learning_rate
        if not 0 < step < 2/L: raise ValueError('Unstable learning rate')
        w=np.zeros(z.shape[1]); self.history_=[]; self.converged_=False
        for i in range(self.max_iter):
            value,grad=logistic_objective_gradient(w,z,yi,self.l2)
            if i%25==0: self.history_.append(dict(iteration=i,objective=float(value)))
            if np.max(np.abs(grad))<self.tol: self.converged_=True; break
            w-=step*grad
        self.weights_=w; self.intercept_=w[0]; self.coef_=w[1:]; self.n_iter_=i+1
        return self

    def predict_proba(self, X):
        p=expit(np.asarray(X,float)@self.coef_+self.intercept_)
        return np.column_stack([1-p,p])

    def predict(self, X): return self.classes_[(self.predict_proba(X)[:,1]>=.5).astype(int)]
