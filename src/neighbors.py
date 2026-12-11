"""Chunked exact KNN with train-only regularized Mahalanobis geometry."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator


class WeightedKNN(BaseEstimator):
    def __init__(self, n_neighbors=15, metric='euclidean', weights='distance',
                 task='regression', covariance_ridge=.01, chunk_size=128):
        self.n_neighbors=n_neighbors; self.metric=metric; self.weights=weights
        self.task=task; self.covariance_ridge=covariance_ridge; self.chunk_size=chunk_size

    def fit(self, X, y):
        self.X_=np.asarray(X,float).copy(); self.y_=np.asarray(y).copy()
        if len(self.X_)!=len(self.y_) or not 1<=self.n_neighbors<=len(self.X_):
            raise ValueError('Invalid neighbor count or target size')
        if self.metric not in ['euclidean','manhattan','mahalanobis']: raise ValueError('Unknown metric')
        if self.weights not in ['uniform','distance']: raise ValueError('Unknown weighting')
        if self.metric=='mahalanobis':
            cov=np.atleast_2d(np.cov(self.X_,rowvar=False))
            scale=max(np.trace(cov)/len(cov),1e-12)
            self.covariance_=cov+self.covariance_ridge*scale*np.eye(len(cov))
            self.precision_=np.linalg.pinv(self.covariance_)
        if self.task=='classification': self.classes_,self.encoded_=np.unique(self.y_,return_inverse=True)
        elif self.task!='regression': raise ValueError('Unknown task')
        return self

    def kneighbors(self, X):
        x=np.asarray(X,float); idxs=[]; distances=[]
        for start in range(0,len(x),self.chunk_size):
            kwargs={'VI':self.precision_} if self.metric=='mahalanobis' else {}
            d=cdist(x[start:start+self.chunk_size],self.X_,metric='cityblock' if self.metric=='manhattan' else self.metric,**kwargs)
            # Stable tie-breaking by training row index; bounded evaluation batches.
            ix=np.argsort(d,axis=1,kind='stable')[:,:self.n_neighbors]
            idxs.append(ix); distances.append(np.take_along_axis(d,ix,axis=1))
        return np.concatenate(distances),np.concatenate(idxs)

    def _neighbors_weights(self, X):
        d,ix=self.kneighbors(X)
        if self.weights=='uniform': w=np.ones_like(d)
        else:
            zero=d<=1e-12
            w=1/np.maximum(d,1e-12)
            # Exact matches alone determine predictions when present.
            w=np.where(zero.any(axis=1)[:,None],zero.astype(float),w)
        return ix,w/w.sum(axis=1,keepdims=True)

    def predict_proba(self, X):
        if self.task!='classification': raise ValueError('Probabilities require classification')
        ix,w=self._neighbors_weights(X)
        p=np.column_stack([np.sum(w*(self.encoded_[ix]==c),axis=1) for c in range(len(self.classes_))])
        # Re-normalize accumulated votes: floating sums can otherwise exceed 1
        # by one ulp and be rejected by strict probability metric validation.
        p=np.clip(p,0.,1.)
        return p/p.sum(axis=1,keepdims=True)

    def predict(self, X):
        if self.task=='classification': return self.classes_[self.predict_proba(X).argmax(axis=1)]
        ix,w=self._neighbors_weights(X)
        return np.sum(w*self.y_[ix],axis=1)
