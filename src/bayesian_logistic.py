"""Consistent Laplace approximation for the original binary logistic baseline.

Unweighted Bernoulli likelihood, N(0, prior_variance I) slope prior; flat intercept.
Cycle independence is a working likelihood, so intervals are not fleet uncertainty.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class LaplaceLogistic:
    def __init__(self, prior_variance=1., seed=42):
        if prior_variance <= 0:
            raise ValueError('Prior variance must be positive')
        self.prior_variance = prior_variance
        self.seed = seed

    def fit(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        z = np.column_stack([np.ones(len(x)), x])
        penalty = np.r_[0., np.full(x.shape[1], 1/self.prior_variance)]
        def objective(w):
            eta = z@w
            return np.sum(np.logaddexp(0,eta)-y*eta)+.5*np.sum(penalty*w*w)
        def gradient(w):
            return z.T@(expit(z@w)-y)+penalty*w
        fit = minimize(objective,np.zeros(z.shape[1]),jac=gradient,method='L-BFGS-B',
                       options={'maxiter':2000,'ftol':1e-12,'gtol':1e-7})
        if not fit.success:
            raise RuntimeError(f'MAP optimization failed: {fit.message}')
        self.weights_ = fit.x
        p = expit(z@fit.x)
        self.hessian_ = z.T@(z*(p*(1-p))[:,None])+np.diag(penalty)
        self.covariance_ = np.linalg.solve(self.hessian_,np.eye(len(penalty)))
        self.gradient_norm_ = float(np.max(np.abs(gradient(fit.x))))
        return self

    def predict_distribution(self, x, samples=1000):
        x = np.asarray(x,float)
        z = np.column_stack([np.ones(len(x)),x])
        rng = np.random.default_rng(self.seed)
        w = rng.multivariate_normal(self.weights_,self.covariance_,size=samples)
        prob = expit(z@w.T)
        return prob.mean(axis=1), np.quantile(prob,[.025,.975],axis=1)
