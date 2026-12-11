"""Train-only operating-regime discovery and within-regime sensor normalization."""
import numpy as np
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class RegimeNormalizer(TransformerMixin,BaseEstimator):
    """Input order: three settings, selected sensors, final cycle column."""
    def __init__(self,n_regimes=6,seed=42): self.n_regimes=n_regimes;self.seed=seed

    def fit(self,X,y=None):
        x=np.asarray(X,float)
        self.operating_scaler_=StandardScaler().fit(x[:,:3])
        self.clusterer_=KMeans(n_clusters=self.n_regimes,n_init=5,random_state=self.seed).fit(self.operating_scaler_.transform(x[:,:3]))
        labels=self.clusterer_.labels_;means=[];scales=[]
        for k in range(self.n_regimes):
            measurements=x[labels==k,3:-1]
            means.append(measurements.mean(axis=0));sd=measurements.std(axis=0)
            scales.append(np.where(sd>1e-8,sd,1.))
        self.means_=np.asarray(means);self.scales_=np.asarray(scales)
        return self

    def predict_regime(self,X):
        return self.clusterer_.predict(self.operating_scaler_.transform(np.asarray(X,float)[:,:3]))

    def transform(self,X):
        x=np.asarray(X,float);labels=self.predict_regime(x)
        return np.column_stack([(x[:,3:-1]-self.means_[labels])/self.scales_[labels],x[:,-1]])
