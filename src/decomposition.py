"""Explicit covariance PCA and regularized Fisher discriminant projection."""
import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin


class NumpyPCA(TransformerMixin, BaseEstimator):
    def __init__(self, n_components=.95, standardize=False):
        self.n_components = n_components
        self.standardize = standardize

    def fit(self, X, y=None):
        x = np.asarray(X, float)
        if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError('PCA requires at least two finite observations')
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0) if self.standardize else np.ones(x.shape[1])
        self.scale_ = np.where(self.scale_ > 1e-12, self.scale_, 1.)
        z = (x-self.mean_)/self.scale_
        self.covariance_ = z.T@z/(len(x)-1)
        values, vectors = np.linalg.eigh(self.covariance_)
        order = np.argsort(values)[::-1]
        self.eigenvalues_ = np.maximum(values[order], 0.)
        self.explained_variance_ratio_full_ = self.eigenvalues_/max(self.eigenvalues_.sum(), 1e-30)
        self.cumulative_explained_variance_ = np.cumsum(self.explained_variance_ratio_full_)
        if isinstance(self.n_components, (float, np.floating)):
            if not 0 < self.n_components <= 1: raise ValueError('Variance threshold must be in (0,1]')
            k = min(x.shape[1], np.searchsorted(self.cumulative_explained_variance_, self.n_components)+1)
        else:
            k = int(self.n_components)
            if not 1 <= k <= x.shape[1]: raise ValueError('Invalid component count')
        self.n_components_ = k
        self.components_ = vectors[:, order[:k]].T
        self.explained_variance_ = self.eigenvalues_[:k]
        self.explained_variance_ratio_ = self.explained_variance_ratio_full_[:k]
        return self

    def transform(self, X):
        return ((np.asarray(X, float)-self.mean_)/self.scale_)@self.components_.T

    def inverse_transform(self, Z):
        return (np.asarray(Z)@self.components_)*self.scale_+self.mean_

    def reconstruction_error(self, X):
        return float(np.mean((np.asarray(X)-self.inverse_transform(self.transform(X)))**2))


class FisherLDA(TransformerMixin, BaseEstimator):
    def __init__(self, n_components=None, regularization=1e-5):
        self.n_components = n_components
        self.regularization = regularization

    def fit(self, X, y):
        x = np.asarray(X, float); y = np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        limit = min(x.shape[1], len(counts)-1)
        k = limit if self.n_components is None else self.n_components
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= limit:
            raise ValueError('LDA components must not exceed classes minus one or features')
        if self.regularization < 0: raise ValueError('Regularization must be nonnegative')
        self.mean_ = x.mean(axis=0)
        self.class_means_ = np.array([x[y==c].mean(axis=0) for c in self.classes_])
        self.within_scatter_ = np.zeros((x.shape[1],x.shape[1]))
        self.between_scatter_ = np.zeros_like(self.within_scatter_)
        for c, n, mu in zip(self.classes_,counts,self.class_means_):
            z = x[y==c]-mu
            self.within_scatter_ += z.T@z
            d = mu-self.mean_
            self.between_scatter_ += n*np.outer(d,d)
        scale = max(np.trace(self.within_scatter_)/x.shape[1], 1e-12)
        sw = self.within_scatter_+self.regularization*scale*np.eye(x.shape[1])
        values, vectors = eigh(self.between_scatter_,sw)
        order = np.argsort(values)[::-1][:k]
        self.eigenvalues_ = values[order]
        self.components_ = vectors[:,order].T
        return self

    def transform(self, X):
        return (np.asarray(X,float)-self.mean_)@self.components_.T
