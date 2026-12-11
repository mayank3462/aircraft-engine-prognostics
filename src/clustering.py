"""Compact multi-start NumPy K-means with distance-weighted initialization."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator


class NumpyKMeans(BaseEstimator):
    def __init__(self,n_clusters=6,n_init=5,max_iter=200,tol=1e-6,seed=42):
        self.n_clusters=n_clusters; self.n_init=n_init; self.max_iter=max_iter; self.tol=tol; self.seed=seed

    def fit(self,X,y=None):
        x=np.asarray(X,float)
        if not 1<=self.n_clusters<=len(x): raise ValueError('Invalid cluster count')
        if len(np.unique(x,axis=0))<self.n_clusters: raise ValueError('Too few distinct points')
        rng=np.random.default_rng(self.seed); best=np.inf
        for _ in range(self.n_init):
            centers=[x[rng.integers(len(x))]]
            for _ in range(1,self.n_clusters):
                d=cdist(x,np.array(centers),'sqeuclidean').min(axis=1)
                centers.append(x[rng.choice(len(x),p=d/d.sum())])
            centers=np.array(centers)
            for iteration in range(self.max_iter):
                d=cdist(x,centers,'sqeuclidean'); labels=d.argmin(axis=1)
                updated=[]
                for k in range(self.n_clusters):
                    if np.any(labels==k): updated.append(x[labels==k].mean(axis=0))
                    else:
                        # Re-seed an empty center to the worst represented point.
                        worst=np.argmax(d.min(axis=1)); updated.append(x[worst]); d[worst,:]=0
                updated=np.array(updated)
                movement=np.linalg.norm(updated-centers); centers=updated
                if movement<=self.tol: break
            d=cdist(x,centers,'sqeuclidean'); labels=d.argmin(axis=1)
            inertia=float(d[np.arange(len(x)),labels].sum())
            if inertia<best:
                best=inertia; self.cluster_centers_=centers.copy(); self.labels_=labels.copy(); self.n_iter_=iteration+1
        self.inertia_=best
        return self

    def predict(self,X): return cdist(np.asarray(X,float),self.cluster_centers_,'sqeuclidean').argmin(axis=1)
