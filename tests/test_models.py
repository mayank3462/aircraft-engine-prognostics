import itertools
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles
from scipy.optimize._numdiff import approx_derivative
from scipy.special import expit
from scipy.stats import multivariate_normal
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression,Ridge,Lasso,LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor,KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from decomposition import NumpyPCA,FisherLDA
from linear_models import LinearRegressor,LogisticGD,linear_objective_gradient,logistic_objective_gradient
from neighbors import WeightedKNN
from gaussian_bayes import GaussianBayes
from clustering import NumpyKMeans
from stochastic_models import AbsorbingHealthChain,health_states,filter_log_emissions,gaussian_hmm_filter
from uncertainty import SplitConformal,SigmoidCalibration
from cv_framework import partition,fold_data,inspection_rows,matrix_at,balanced_rows


def sample():
    rng=np.random.default_rng(9);x=rng.normal(size=(300,5));x[:,1]=x[:,0]+rng.normal(0,.2,300)
    y=x@np.array([2.,0.,-1.,.5,0.])+2+rng.normal(0,.1,300)
    return x,y


def test_pca_sklearn_subspace_and_reconstruction():
    x,_=sample();a=NumpyPCA(3).fit(x);b=PCA(3,svd_solver='full').fit(x)
    np.testing.assert_allclose(a.explained_variance_,b.explained_variance_,rtol=1e-10)
    np.testing.assert_allclose(a.components_.T@a.components_,b.components_.T@b.components_,atol=1e-10)
    np.testing.assert_allclose(a.inverse_transform(a.transform(x)),b.inverse_transform(b.transform(x)),atol=1e-10)
    assert NumpyPCA(1).fit(x).reconstruction_error(x)>=a.reconstruction_error(x)
    np.testing.assert_allclose(NumpyPCA(5).fit(x).inverse_transform(NumpyPCA(5).fit(x).transform(x)),x,atol=1e-10)
    assert NumpyPCA(.9).fit(x).cumulative_explained_variance_[NumpyPCA(.9).fit(x).n_components_-1]>=.9


def test_pca_degenerate_eigenspace():
    x=np.vstack([np.eye(4),-np.eye(4)])
    a=NumpyPCA(4).fit(x);b=PCA(4).fit(x)
    # Individual eigenvectors need not match for repeated eigenvalues.
    np.testing.assert_allclose(a.components_.T@a.components_,b.components_.T@b.components_,atol=1e-12)
    assert a.reconstruction_error(x)<1e-20


def test_lda_reference_and_limits():
    rng=np.random.default_rng(2);y=np.repeat([0,1,2],80)
    x=rng.normal(size=(240,6))+y[:,None]*np.array([1,-1,0,0,.5,0])
    a=FisherLDA(regularization=0).fit(x,y)
    b=LinearDiscriminantAnalysis(solver='eigen').fit(x,y)
    assert np.max(subspace_angles(a.components_.T,b.scalings_[:,:2]))<1e-7
    assert a.transform(x).shape==(240,2)
    with pytest.raises(ValueError): FisherLDA(3).fit(x,y)
    assert FisherLDA().fit(x,y>0).transform(x).shape[1]==1
    duplicated=np.column_stack([x,x[:,0]])
    assert np.isfinite(FisherLDA().fit_transform(duplicated,y)).all()


@pytest.mark.parametrize('kind',['linear','logistic'])
def test_finite_difference_gradients(kind):
    x,y=sample();z=np.column_stack([np.ones(len(x)),x]);w=np.linspace(-.3,.7,z.shape[1])
    objective=linear_objective_gradient if kind=='linear' else logistic_objective_gradient
    if kind=='logistic':y=(y>2).astype(int)
    value,g=objective(w,z,y,.2)
    numerical=approx_derivative(lambda v:objective(v,z,y,.2)[0],w,method='3-point').ravel()
    np.testing.assert_allclose(g,numerical,atol=1e-8,rtol=1e-6)


@pytest.mark.parametrize('penalty',[0.,.1])
def test_analytic_and_gd_regression(penalty):
    x,y=sample();a=LinearRegressor(l2=penalty).fit(x,y)
    b=LinearRegression().fit(x,y) if penalty==0 else Ridge(alpha=len(y)*penalty).fit(x,y)
    np.testing.assert_allclose(a.predict(x),b.predict(x),atol=1e-10)
    gd=LinearRegressor(solver='gd',l2=penalty,max_iter=30000,tol=1e-8).fit(x,y)
    np.testing.assert_allclose(a.predict(x),gd.predict(x),atol=2e-6)
    assert gd.history_[-1]['objective']<=gd.history_[0]['objective']


def test_lasso_proximal_reference():
    x,y=sample();a=LinearRegressor(solver='proximal',l1=.1,max_iter=50000,tol=1e-8).fit(x,y)
    b=Lasso(alpha=.1,tol=1e-10,max_iter=50000).fit(x,y)
    np.testing.assert_allclose(a.predict(x),b.predict(x),atol=1e-5)
    assert np.sum(a.coef_==0)>=1
    with pytest.raises(ValueError):LinearRegressor(solver='gd',l1=.1).fit(x,y)


@pytest.mark.parametrize('metric',['euclidean','manhattan','mahalanobis'])
@pytest.mark.parametrize('weights',['uniform','distance'])
def test_knn_reference(metric,weights):
    x,y=sample();a=WeightedKNN(7,metric,weights).fit(x[:200],y[:200])
    kwargs={'metric_params':{'VI':a.precision_}} if metric=='mahalanobis' else {}
    b=KNeighborsRegressor(7,metric=metric,weights=weights,algorithm='brute',**kwargs).fit(x[:200],y[:200])
    np.testing.assert_allclose(a.predict(x[200:]),b.predict(x[200:]),atol=1e-10)
    # Classification has the same geometric neighborhood and normalized vote rule.
    c=WeightedKNN(7,metric,weights,task='classification').fit(x[:200],y[:200]>2)
    if metric=='mahalanobis':kwargs={'metric_params':{'VI':c.precision_}}
    d=KNeighborsClassifier(7,metric=metric,weights=weights,algorithm='brute',**kwargs).fit(x[:200],y[:200]>2)
    np.testing.assert_allclose(c.predict_proba(x[200:]),d.predict_proba(x[200:]),atol=1e-10)


def test_knn_exact_matches():
    x=np.array([[0.],[0.],[1.]])
    m=WeightedKNN(3).fit(x,[2.,4.,100.])
    assert m.predict([[0.]])[0]==pytest.approx(3.)


def test_gaussian_naive_bayes_reference_and_extremes():
    x,y=sample();y=y>2
    a=GaussianBayes().fit(x,y);b=GaussianNB().fit(x,y)
    np.testing.assert_allclose(a.predict_proba(x),b.predict_proba(x),atol=1e-10)
    assert np.isfinite(a.predict_log_proba(np.full((2,5),1e6))).all()
    np.testing.assert_allclose(a.predict_proba(np.full((2,5),1e6)).sum(axis=1),1.,atol=1e-8)


@pytest.mark.parametrize('covariance',['shared','full'])
def test_full_gaussian_density(covariance):
    x,y=sample();y=y>2;m=GaussianBayes(covariance=covariance).fit(x,y)
    expected=np.column_stack([multivariate_normal.logpdf(x[:5],mean=mu,cov=cov)+np.log(prior)
        for mu,cov,prior in zip(m.means_,m.covariances_,m.class_prior_)])
    np.testing.assert_allclose(m.joint_log_likelihood(x[:5]),expected,atol=1e-10)
    np.testing.assert_allclose(m.predict_proba(x[:5]).sum(axis=1),1.)


def test_logistic_gd_reference_and_stability():
    rng=np.random.default_rng(3);x=rng.normal(size=(500,4));y=rng.binomial(1,expit(x[:,0]-x[:,1]))
    a=LogisticGD(l2=.01,max_iter=20000,tol=1e-9).fit(x,y)
    b=LogisticRegression(C=1/(len(y)*.01),max_iter=5000,tol=1e-10).fit(x,y)
    np.testing.assert_allclose(a.predict_proba(x),b.predict_proba(x),atol=1e-6)
    assert np.isfinite(a.predict_proba(np.full((3,4),1e100))).all()
    value,g=logistic_objective_gradient(np.array([1000.,-1000.]),np.array([[1.,1.],[1.,-1.]]),np.array([0,1]))
    assert np.isfinite(value) and np.isfinite(g).all()


def test_kmeans_convergence_and_reference():
    rng=np.random.default_rng(4)
    x=np.vstack([rng.normal(loc=loc,scale=.1,size=(30,2)) for loc in [0,5,10]])
    a=NumpyKMeans(3).fit(x);b=KMeans(3,n_init=5,random_state=42).fit(x)
    assert adjusted_rand_score(a.labels_,b.labels_)==1
    assert a.inertia_==pytest.approx(b.inertia_)
    assert a.n_iter_<a.max_iter
    with pytest.raises(ValueError):NumpyKMeans(3).fit(np.zeros((5,2)))


def test_markov_absorption_and_no_engine_boundary_counts():
    f=pd.DataFrame(dict(unit=[1]*5+[2]*5,cycle=list(range(1,6))*2,RUL=[100,60,30,1,0]*2))
    m=AbsorbingHealthChain(0).fit(f)
    np.testing.assert_allclose(m.transition_.sum(axis=1),1.)
    np.testing.assert_array_equal(m.transition_[3],[0,0,0,1])
    assert m.counts_.sum()==8 and m.counts_[3,0]==0
    np.testing.assert_allclose((np.eye(3)-m.transition_[:3,:3])@m.expected_time_,1.)
    np.testing.assert_allclose(m.expected_time_,[4,3,2])
    probs=m.failure_probability([[1,0,0,0]],[3][0]);assert 0<=probs[0]<=1
    assert m.multistep(0)[0,3]==0


def test_forward_filter_brute_force_and_prefix():
    start=np.array([.7,.3]);trans=np.array([[.8,.2],[.1,.9]])
    emission=np.array([[.6,.4],[.2,.7],[.8,.1]])
    filt,ll=filter_log_emissions(np.log(emission),start,trans)
    np.testing.assert_allclose(filt.sum(axis=1),1.)
    for t in range(3):
        posterior=np.zeros(2)
        for states in itertools.product([0,1],repeat=t+1):
            prob=start[states[0]]*emission[0,states[0]]
            for j in range(1,t+1):prob*=trans[states[j-1],states[j]]*emission[j,states[j]]
            posterior[states[-1]]+=prob
        np.testing.assert_allclose(filt[t],posterior/posterior.sum())
    prefix,_=filter_log_emissions(np.log(emission[:2]),start,trans)
    np.testing.assert_allclose(filt[:2],prefix)


def test_gaussian_hmm_filter_matches_hmmlearn_forward():
    from hmmlearn.hmm import GaussianHMM
    rng=np.random.default_rng(7);x=rng.normal(size=(120,2))
    m=GaussianHMM(2,covariance_type='diag',n_iter=15,random_state=42).fit(x)
    p,ll=gaussian_hmm_filter(m,x)
    assert ll==pytest.approx(m.score(x),abs=1e-8)
    # Terminal smoothing posterior equals terminal filtering posterior.
    np.testing.assert_allclose(p[-1],m.predict_proba(x)[-1],atol=1e-9)
    np.testing.assert_allclose(p[:20],gaussian_hmm_filter(m,x[:20])[0],atol=1e-12)


def test_conformal_finite_sample_quantile_and_engine_constraint():
    y=np.arange(1,21);pred=np.zeros(20);m=SplitConformal(.1).fit(y,pred,np.arange(20))
    assert m.quantile_==19
    np.testing.assert_array_equal(m.predict_interval([30]),[[11,49]])
    with pytest.raises(ValueError):m.fit(y,pred,np.zeros(20))
    assert np.isinf(SplitConformal(.01).fit(y,pred,np.arange(20)).quantile_)


def test_engine_partitions_folds_and_causal_feature_sampling():
    fit,cal,audit=partition()
    assert [f.unit.nunique() for f in [fit,cal,audit]]==[60,20,20]
    assert set(fit.unit).isdisjoint(cal.unit) and set(cal.unit).isdisjoint(audit.unit)
    for _,train,valid in fold_data(fit):
        assert set(train.unit).isdisjoint(valid.unit)
        assert set(inspection_rows(valid).health_band)=={'healthy','warn','critical'}
        assert balanced_rows(train).groupby('unit').size().nunique()==1
    engine=fit[fit.unit==fit.unit.iloc[0]]
    rows=inspection_rows(engine)
    complete=matrix_at(engine,rows,'temporal')
    for i,row in enumerate(rows.itertuples()):
        prefix=engine[engine.cycle<=row.cycle]
        one=matrix_at(prefix,rows.iloc[[i]],'temporal')
        np.testing.assert_allclose(complete.iloc[i],one.iloc[0],equal_nan=True)


def test_regime_normalizer_train_only_and_finite():
    from regime_normalization import RegimeNormalizer
    rng=np.random.default_rng(5)
    x=np.column_stack([np.repeat([0,10,20],30),rng.normal(0,.01,(90,2)),rng.normal(size=(90,2)),np.arange(90)])
    normalizer=RegimeNormalizer(3).fit(x)
    before=normalizer.transform(x)
    held=x[:5].copy();held[:,3:5]+=10000
    normalizer.transform(held)
    np.testing.assert_allclose(before,normalizer.transform(x))
    assert np.isfinite(before).all()


def test_engine_bootstrap_preserves_inspection_blocks():
    from uncertainty import engine_bootstrap_interval
    groups=np.repeat(np.arange(5),4)
    def stat(indices):
        for unit in np.unique(groups[indices]):
            assert np.sum(groups[indices]==unit)%4==0
        return float(np.mean(groups[indices]))
    interval=engine_bootstrap_interval(groups,stat,replicates=40)
    assert interval['n_engines']==5 and interval['ci95'][0]<=2<=interval['ci95'][1]


