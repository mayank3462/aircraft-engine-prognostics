import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from inference import (engine_indices,bootstrap_metrics,paired_engine_comparison,
    coherent_horizons,monotonicity_report,binomial_coverage_interval,adjust_comparisons)
from prognostics import feature_design,PrognosticRegressor
from cv_framework import SENSORS,partition,inspection_rows
from data import nasa_score


def test_engine_resampling_complete_blocks_reproducible():
    groups=np.repeat(np.arange(6),4)
    a=list(engine_indices(groups,10,9));b=list(engine_indices(groups,10,9))
    for x,y in zip(a,b):
        np.testing.assert_array_equal(x,y)
        assert len(x)==len(groups)
        for unit in np.unique(groups[x]):assert np.sum(groups[x]==unit)%4==0


def test_bootstrap_undefined_metric_accounting():
    groups=np.array([1,2])
    r=bootstrap_metrics(groups,lambda idx:dict(mean=float(np.mean(idx)),two_classes=1. if len(np.unique(idx))==2 else np.nan),replicates=100)
    m=r['metrics']['two_classes']
    assert m['valid_replicates']+m['undefined_replicates']==100
    assert 0<m['undefined_replicates']<100
    assert m['ci95']==[1.,1.]


def test_paired_comparison_unit_of_analysis_and_direction():
    groups=np.repeat(np.arange(20),4);a=np.ones(80)*3;b=np.ones(80)
    result=paired_engine_comparison(groups,a,b,replicates=1000)
    assert result['n_engines']==20 and result['statistic']==-2
    assert result['ci95']==[-2.,-2.] and result['p_value']<.01
    null=paired_engine_comparison(groups,a,a,replicates=100)
    assert null['p_value']==1
    rows=adjust_comparisons([result,null]);assert rows[0]['bh_q_value']<.05


def test_horizon_projection_bounds_and_optimal_simple_case():
    p=np.array([[.4,.2,.7,.6],[.1,.2,.3,.4]])
    q=coherent_horizons(p)
    np.testing.assert_allclose(q[0],[.3,.3,.65,.65])
    np.testing.assert_array_equal(q[1],p[1])
    assert monotonicity_report(q)['violating_observations']==0
    with pytest.raises(ValueError):coherent_horizons([[-1,0,0,1]])


def test_exact_binomial_coverage_small_sample():
    x=binomial_coverage_interval(18,20)
    assert x['coverage']==.9 and x['ci95'][0]<.9<x['ci95'][1]
    assert binomial_coverage_interval(0,10)['ci95'][0]==0
    assert binomial_coverage_interval(10,10)['ci95'][1]==1


def test_nasa_shapes_asymmetry_and_small_errors():
    assert nasa_score([0],[13])>nasa_score([13],[0])
    assert nasa_score([1],[1])==0
    assert nasa_score([0],[1e-10])==pytest.approx(1e-11,rel=1e-8)
    with pytest.raises(ValueError):nasa_score(np.ones((3,1)),np.ones(3))
    with pytest.raises(ValueError):nasa_score([1],[np.nan])


def synthetic_frame():
    frame=pd.DataFrame({'unit':np.repeat([1,2],10),'cycle':list(range(1,11))*2})
    for j,s in enumerate(SENSORS):frame[s]=np.arange(20,dtype=float)+j
    frame['s17']=frame.s17.astype(int)
    frame['RUL']=np.tile(np.arange(9,-1,-1),2)
    frame['RUL_uncapped']=frame.RUL
    for i in range(1,4):frame[f'op{i}']=np.repeat([0.,10.],10)
    return frame


def test_family_ablation_is_causal_and_distinct():
    f=synthetic_frame()
    full=feature_design(f,configuration='temporal');removed=feature_design(f,configuration='without_mean')
    assert len(removed.columns)==len(full.columns)-len(SENSORS)
    assert not any(c.endswith('_mean5') for c in removed)
    assert feature_design(f,configuration='plus_lag').shape[1]==full.shape[1]+len(SENSORS)
    assert feature_design(f,configuration='plus_higher').shape[1]==full.shape[1]+2*len(SENSORS)
    assert 'cycle' not in feature_design(f,configuration='without_age')
    for name in ['temporal','plus_lag','plus_higher','variance_std','without_mean']:
        a=feature_design(f,configuration=name).iloc[:7]
        b=feature_design(f.iloc[:7],configuration=name)
        pd.testing.assert_frame_equal(a,b)


def test_normalized_temporal_integer_sensor_and_prefix():
    fit,_,audit=partition('FD002');fit=fit[fit.unit.isin(fit.unit.unique()[:7])]
    m=PrognosticRegressor('Ridge','temporal',regime=True).fit(fit,12)
    g=audit[audit.unit==audit.unit.iloc[0]].iloc[:20];rows=g.iloc[[9]]
    a=m.predict(g,rows);b=m.predict(g[g.cycle<=rows.cycle.iloc[0]],rows)
    np.testing.assert_allclose(a,b,atol=1e-10)
    assert np.isfinite(a).all()






def test_endpoint_rul_rejects_infinity():
    from data import add_test_rul
    frame=pd.DataFrame({'unit':[1],'cycle':[1]})
    with pytest.raises(ValueError):add_test_rul(frame,pd.DataFrame({'unit':[1],'rul_at_end':[np.inf]}))




def test_missing_sensor_differences_are_not_false_zero_changes():
    f=synthetic_frame();f.loc[3,'s2']=np.nan
    x=feature_design(f,configuration='temporal')
    assert x.loc[0,'s2_delta']==0 and x.loc[10,'s2_delta']==0
    assert np.isnan(x.loc[3,'s2_delta']) and np.isnan(x.loc[4,'s2_delta'])


def test_hmm_filter_rejects_silent_state_broadcast():
    from stochastic_models import filter_log_emissions
    with pytest.raises(ValueError):filter_log_emissions(np.zeros((5,1)),[.5,.5],[[.8,.2],[.2,.8]])


def test_selected_stage_wrapper_returns_only_observable_predictions():
    from prognostics import PrognosticStageClassifier
    fit,_,audit=partition();fit=fit[fit.unit.isin(fit.unit.unique()[:4])]
    model=PrognosticStageClassifier().fit(fit,12)
    engine=audit[audit.unit==audit.unit.iloc[0]].iloc[:20];rows=engine.iloc[[9]]
    a=model.predict(engine,rows);b=model.predict(engine.iloc[:10],rows)
    np.testing.assert_array_equal(a,b)
    assert a[0] in ['critical','healthy','warn']


