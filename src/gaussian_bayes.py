"""Log-space Gaussian generative classifiers: diagonal, shared and full covariance."""
import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin


class GaussianBayes(ClassifierMixin, BaseEstimator):
    def __init__(self, covariance='diagonal', regularization=.01, var_smoothing=1e-9):
        self.covariance=covariance; self.regularization=regularization; self.var_smoothing=var_smoothing

    def fit(self, X, y):
        x=np.asarray(X,float); y=np.asarray(y)
        self.classes_, counts=np.unique(y,return_counts=True)
        if self.covariance not in ['diagonal','shared','full']: raise ValueError('Unknown covariance')
        if self.regularization<0 or self.var_smoothing<=0: raise ValueError('Invalid smoothing')
        self.class_prior_=counts/len(y)
        self.means_=np.array([x[y==c].mean(axis=0) for c in self.classes_])
        self.covariances_=[]; self.precisions_=[]; self.log_determinants_=[]
        eps=max(float(np.var(x,axis=0).max())*self.var_smoothing,1e-15)
        if self.covariance=='diagonal':
            self.variances_=np.array([x[y==c].var(axis=0)+eps for c in self.classes_])
        else:
            covs=[]
            for c,mu,n in zip(self.classes_,self.means_,counts):
                z=x[y==c]-mu; covs.append(z.T@z/n)
            if self.covariance=='shared':
                shared=sum(cov*n for cov,n in zip(covs,counts))/len(y)
                covs=[shared]*len(counts)
            for cov in covs:
                scale=max(np.trace(cov)/x.shape[1],eps)
                cov=cov+(self.regularization*scale+eps)*np.eye(x.shape[1])
                sign,logdet=np.linalg.slogdet(cov)
                if sign<=0: raise ValueError('Covariance is not positive definite')
                self.covariances_.append(cov)
                self.precisions_.append(np.linalg.solve(cov,np.eye(len(cov))))
                self.log_determinants_.append(logdet)
        return self

    def joint_log_likelihood(self, X):
        x=np.asarray(X,float); out=[]
        for i,(mu,prior) in enumerate(zip(self.means_,self.class_prior_)):
            d=x-mu
            if self.covariance=='diagonal':
                logdet=np.log(self.variances_[i]).sum()
                mahal=np.sum(d*d/self.variances_[i],axis=1)
            else:
                logdet=self.log_determinants_[i]
                mahal=np.einsum('ni,ij,nj->n',d,self.precisions_[i],d)
            out.append(np.log(prior)-.5*(x.shape[1]*np.log(2*np.pi)+logdet+mahal))
        return np.column_stack(out)

    def predict_log_proba(self, X):
        joint=self.joint_log_likelihood(X)
        return joint-logsumexp(joint,axis=1,keepdims=True)

    def predict_proba(self, X): return np.exp(self.predict_log_proba(X))
    def predict(self, X): return self.classes_[np.argmax(self.joint_log_likelihood(X),axis=1)]
