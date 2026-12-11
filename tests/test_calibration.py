import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.impute import SimpleImputer

from data import (add_train_rul, add_test_rul, add_health_labels, nasa_score,
                  load_split, load_rul, last_cycle_rows)
from research_data import engine_split, validation_prefixes, validate_trajectory
from temporal_features import temporal_features
from statistical_analysis import (mle, conditional_failure, paired_sensor_tests,
                                  benjamini_hochberg, fit_lifetimes)
from feature_selection import select_sensors
from bayesian_logistic import LaplaceLogistic


def trajectory():
    return pd.DataFrame(dict(unit=[1]*4+[2]*4,cycle=[1,2,3,4]*2,
                             s2=[1.,2.,4.,8.,100.,100.,100.,100.]))


def test_train_labels():
    f=pd.DataFrame(dict(unit=[1,1,2,2],cycle=[1,201,1,4]))
    assert add_train_rul(f).RUL.tolist()==[125,0,3,0]
    assert add_train_rul(f,cap=None).RUL.tolist()==[200,0,3,0]


def test_test_labels_shuffled_indices():
    f=pd.DataFrame(dict(unit=[2,1,2,1],cycle=[3,1,1,4]),index=[8,7,2,6])
    r=pd.DataFrame(dict(unit=[1,2],rul_at_end=[10,20]))
    x=add_test_rul(f,r,cap=None)
    assert x.index.tolist()==[8,7,2,6]
    assert x.RUL.tolist()==[20,13,22,10]
    with pytest.raises(ValueError): add_test_rul(f,r.iloc[:1])
    with pytest.raises(ValueError): add_test_rul(f,pd.concat([r,r]))


def test_health_boundaries():
    f=add_health_labels(pd.DataFrame({'RUL':[0,30,31,60,61,125]}))
    assert f.health_band.tolist()==['critical','critical','warn','warn','healthy','healthy']
    assert f.fail_soon.tolist()==[1,1,1,1,0,0]


def test_split_engine_independence_and_reproducibility():
    f=pd.DataFrame({'unit':np.repeat(np.arange(10),5),'cycle':list(range(1,6))*10})
    a,b=engine_split(f)
    assert set(a.unit).isdisjoint(b.unit)
    assert len(a)+len(b)==len(f)
    pd.testing.assert_frame_equal(a,engine_split(f)[0])


@pytest.mark.parametrize('extended',[False,True])
def test_temporal_causality_and_engine_isolation(extended):
    f=trajectory()
    out=temporal_features(f,['s2'],3,extended)
    prefix=temporal_features(f.iloc[:3],['s2'],3,extended)
    pd.testing.assert_frame_equal(out.iloc[:3],prefix)
    changed=f.copy();changed.loc[3,'s2']=10000
    pd.testing.assert_frame_equal(out.iloc[:3],temporal_features(changed,['s2'],3,extended).iloc[:3])
    assert out.loc[4,'s2_mean3']==100
    assert out.loc[4,'s2_delta']==0
    assert out.loc[4,'s2_from_first']==0
    assert out.loc[2,'s2_mean3']==pytest.approx(7/3)
    assert out.loc[2,'s2_slope3']==pytest.approx(1.5)


def test_missing_constant_sensors_are_imputable():
    f=trajectory(); f['s2']=5.;f.loc[2,'s2']=np.nan
    x=temporal_features(f,['s2'],3,True)
    assert not np.isinf(x.to_numpy()).any()
    clean=SimpleImputer(strategy='median',keep_empty_features=True).fit_transform(x)
    assert np.isfinite(clean).all()


def test_exponential_memoryless_risk():
    for age in [0,100,10000]:
        assert float(conditional_failure(age,20,'exponential',(0,200)))==pytest.approx(1-np.exp(-.1))
    assert float(conditional_failure(100,0,'weibull',(3,0,200)))==0
    assert np.all(np.diff(conditional_failure(100,[10,20,30,60],'weibull',(3,0,200)))>0)
    with pytest.raises(ValueError): conditional_failure(-1,10,'exponential',(0,200))


@pytest.mark.parametrize('family',['gaussian','exponential','gamma','weibull','lognormal'])
def test_mle_against_scipy(family):
    rng=np.random.default_rng(4); x=rng.gamma(4,20,500)
    dist={'gaussian':stats.norm,'exponential':stats.expon,'gamma':stats.gamma,
          'weibull':stats.weibull_min,'lognormal':stats.lognorm}[family]
    p=mle(x,family)
    expected=dist.fit(x) if family=='gaussian' else dist.fit(x,floc=0)
    assert dist.logpdf(x,*p).sum()==pytest.approx(dist.logpdf(x,*expected).sum(),abs=1e-5)
    with pytest.raises(ValueError): mle([1,1,1],family)


def test_paired_inference_constant_and_known_shift():
    f=pd.DataFrame(dict(unit=np.repeat(np.arange(20),4),RUL=[100,80,20,0]*20,
                        s1=np.ones(80),s2=np.tile([0,0,2,3],20)+np.repeat(np.arange(20)*.01,4)))
    tab=paired_sensor_tests(f,['s1','s2']).set_index('sensor')
    assert tab.loc['s1','p_value']==1
    assert tab.loc['s2','mean_shift']==pytest.approx(2.5)
    assert tab.loc['s2','n_engines']==20
    np.testing.assert_allclose(benjamini_hochberg([.01,.04,.03]),[.03,.04,.04])


def test_raw_file_loading_endpoint_labels_and_integrity(tmp_path, synthetic_training_engines):
    from research_data import research_train
    from data import COLUMNS
    train = research_train()[COLUMNS]
    test = train[train.cycle <= 100].copy()
    truth = train.groupby('unit').cycle.max().to_numpy() - 100
    train.to_csv(tmp_path/'train_FD001.txt', sep=' ', header=False, index=False)
    test.to_csv(tmp_path/'test_FD001.txt', sep=' ', header=False, index=False)
    pd.DataFrame(truth).to_csv(tmp_path/'RUL_FD001.txt', header=False, index=False)
    train = load_split(data_dir=tmp_path)
    validate_trajectory(train)
    test = load_split(split='test', data_dir=tmp_path)
    rul = load_rul(data_dir=tmp_path)
    labelled = add_test_rul(test, rul, cap=None)
    np.testing.assert_array_equal(last_cycle_rows(labelled).RUL, rul.rul_at_end)
    np.testing.assert_array_equal(last_cycle_rows(add_train_rul(train)).RUL, 0)
    invalid = train.copy(); invalid.loc[0, 'cycle'] = 2
    with pytest.raises(ValueError): validate_trajectory(invalid)


def test_prefixes_keep_full_trajectory_labels():
    f=add_train_rul(trajectory())
    v=validation_prefixes(f)
    assert (v.RUL>0).all()
    for row in v.itertuples(): assert row.RUL==4-row.cycle


def test_laplace_hessian_matches_objective():
    from scipy.special import expit
    rng=np.random.default_rng(1)
    x=rng.normal(size=(400,2));y=rng.binomial(1,expit(x[:,0]-.4*x[:,1]))
    m=LaplaceLogistic(prior_variance=2).fit(x,y)
    z=np.column_stack([np.ones(len(x)),x]);p=expit(z@m.weights_)
    expected=z.T@(z*(p*(1-p))[:,None])+np.diag([0,.5,.5])
    np.testing.assert_allclose(m.hessian_,expected)
    np.testing.assert_allclose(m.hessian_@m.covariance_,np.eye(3),atol=1e-10)
    prob,ci=m.predict_distribution(x[:4]);assert np.all(ci[0]<=prob) and np.all(prob<=ci[1])


def test_distribution_bootstrap_refits_and_counts_parameters():
    x=np.random.default_rng(3).gamma(10,20,35)
    fits=fit_lifetimes(x,bootstrap=19)
    assert len(fits)==5
    assert fits.bootstrap_ks_p.between(1/20,1).all()
    exp=fits.set_index('family').loc['exponential']
    assert exp.aic==pytest.approx(2-2*exp.log_likelihood)


def test_statistical_selection_uses_training_engines_only():
    from research_data import research_train
    train,valid=engine_split(research_train())
    selected=select_sensors(train,'statistical')
    valid.loc[:, 's2']=1e9
    assert select_sensors(train,'statistical')==selected
    assert len(selected)<=8 and set(selected).issubset(set(train.columns))


def test_single_class_risk_evaluation():
    from evaluation import classification_metrics
    m=classification_metrics(np.zeros(4,dtype=int),np.zeros(4,dtype=int),np.full(4,.1))
    assert m['confusion_matrix']==[[4,0],[0,0]]
    assert 'roc_auc' not in m and 'recall' not in m and 'f1' not in m
    assert m['brier']==pytest.approx(.01)
