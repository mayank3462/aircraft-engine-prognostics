"""Shared engine partitions, observation sampling, folds and metrics."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score, recall_score, log_loss

from research_data import research_train, engine_split
from data import CONSTANT_SENSORS, SENSOR_COLS
from temporal_features import temporal_features
from evaluation import classification_metrics, regression_metrics
from decomposition import NumpyPCA, FisherLDA

SEED=42
SENSORS=[s for s in SENSOR_COLS if s not in CONSTANT_SENSORS and s!='s6']
INSPECTIONS=(.3,.6,.85,.97)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'


def save_json(path,value):
    def convert(x):
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,np.ndarray): return x.tolist()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,indent=2,default=convert,allow_nan=False))


def partition(dataset='FD001'):
    full=research_train(dataset)
    development,audit=engine_split(full,42,.2)
    fit,calibration=engine_split(development,43,.25)
    assert set(fit.unit).isdisjoint(calibration.unit) and set(fit.unit).isdisjoint(audit.unit)
    return fit,calibration,audit


def balanced_rows(frame,per_engine=40):
    """Equal budget per engine, including complete-trajectory endpoints during training."""
    return pd.concat([g.sort_values('cycle').iloc[np.unique(np.linspace(0,len(g)-1,min(per_engine,len(g))).astype(int))]
                      for _,g in frame.groupby('unit')])


def inspection_rows(frame,one_per_engine=False,seed=42):
    """Synthetic fixed-life-fraction inspections. Targets never enter the features.

    Fractions are retrospective sampling metadata, not observable model inputs.
    Full-frame causal features at these rows equal features recomputed on prefixes.
    """
    rng=np.random.default_rng(seed); rows=[]
    for _,g in frame.sort_values(['unit','cycle']).groupby('unit'):
        fractions=[rng.choice(INSPECTIONS)] if one_per_engine else INSPECTIONS
        for frac in fractions:
            row=g.iloc[max(0,min(len(g)-1,int(np.floor(len(g)*frac))-1))].copy()
            row['inspection_fraction']=float(frac); rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def features(frame,representation='raw'):
    if representation=='age': return frame[['cycle']].copy()
    if representation=='temporal': return temporal_features(frame,SENSORS,5)
    return frame[SENSORS+['cycle']].copy()


def pipeline(estimator,representation='raw'):
    steps=[('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]
    if representation.startswith('pca'):
        steps.append(('projection',NumpyPCA(float(representation[3:]))))
    if representation=='lda': steps.append(('projection',FisherLDA(regularization=1e-4)))
    if representation.startswith('pca') or representation=='lda':
        steps.append(('projected_scale',StandardScaler()))
    return Pipeline(steps+[('model',estimator)])


def matrix_at(frame,rows,representation):
    design=features(frame,representation)
    keys=pd.MultiIndex.from_frame(frame[['unit','cycle']])
    requested=pd.MultiIndex.from_frame(rows[['unit','cycle']])
    positions=keys.get_indexer(requested)
    if np.any(positions<0): raise ValueError('Unknown observation key')
    return design.iloc[positions].reset_index(drop=True)


def stage_metrics(y,pred,prob=None,classes=None):
    result=classification_metrics(y,pred,labels=['critical','healthy','warn'])
    result['balanced_accuracy']=float(balanced_accuracy_score(y,pred))
    result['class_recall']=dict(zip(['critical','healthy','warn'],recall_score(y,pred,
        labels=['critical','healthy','warn'],average=None,zero_division=0).tolist()))
    if prob is not None:
        result['log_loss']=float(log_loss(y,prob,labels=classes))
        # Sum-of-class squared errors, distinct from the binary Brier convention.
        onehot=np.column_stack([np.asarray(y)==c for c in classes]).astype(float)
        result['multiclass_brier']=float(np.mean(np.sum((prob-onehot)**2,axis=1)))
    return result


def risk_metrics(y,prob):
    p=np.asarray(prob,float)
    result=classification_metrics(y,(p>=.5).astype(int),p)
    result['log_loss']=float(log_loss(y,np.column_stack([1-p,p]),labels=[0,1]))
    return result


def fold_data(frame,n_splits=5):
    """Fold membership on engines; deterministic equal-engine training sampling."""
    units=np.sort(frame.unit.unique())
    for fold,(a,b) in enumerate(GroupKFold(n_splits=n_splits,shuffle=True,random_state=SEED).split(units,groups=units)):
        train=frame[frame.unit.isin(units[a])].copy()
        valid=frame[frame.unit.isin(units[b])].copy()
        assert set(train.unit).isdisjoint(valid.unit)
        yield fold,train,valid


def run_candidate(frame,task,name,factory,representation='raw',parameters=None):
    records=[]; predictions=[]
    for fold,train,valid in fold_data(frame):
        sampled=balanced_rows(train)
        if (parameters or {}).get('sampling')=='cycle_uniform':
            sampled=train.sample(n=min(len(train),40*train.unit.nunique()),random_state=SEED).sort_values(['unit','cycle'])
        endpoint=inspection_rows(valid)
        xt=matrix_at(train,sampled,representation); xv=matrix_at(valid,endpoint,representation)
        estimator=pipeline(factory(),representation)
        target='RUL' if task=='regression' else 'health_band'
        start=time.perf_counter(); estimator.fit(xt,sampled[target]); fit_seconds=time.perf_counter()-start
        pred=estimator.predict(xv)
        if task=='regression': metrics=regression_metrics(endpoint.RUL,pred)
        else:
            prob=estimator.predict_proba(xv) if hasattr(estimator,'predict_proba') else None
            classes=estimator.classes_ if hasattr(estimator,'classes_') else estimator.steps[-1][1].classes_
            metrics=stage_metrics(endpoint.health_band,pred,prob,classes)
        extra={}
        last=estimator.steps[-1][1]
        for key in ['n_iter_','converged_']:
            if hasattr(last,key): extra[key]=getattr(last,key)
        if hasattr(last,'coef_'): extra['nonzero_coefficients']=int(np.sum(np.abs(last.coef_)>1e-6))
        if hasattr(last,'n_support_'): extra['support_vectors']=int(np.sum(last.n_support_))
        records.append(dict(dataset='FD001',task=task,model=name,features=representation,
            hyperparameters=parameters or {},validation='5-fold grouped CV; 4 inspections per engine',
            seed=SEED,fold=fold,n_train=len(sampled),n_engines_train=train.unit.nunique(),
            n_validation_engines=valid.unit.nunique(),train_seconds=fit_seconds,
            train_engine_ids=sorted(train.unit.unique()),validation_engine_ids=sorted(valid.unit.unique()),
            train_class_counts=sampled.health_band.value_counts().to_dict(),
            validation_class_counts=endpoint.health_band.value_counts().to_dict(),
            limitations='Synthetic inspections; equal cycle budget; selection CV is not final unbiased performance',
            optimization=extra,**metrics))
        for i,row in enumerate(endpoint.itertuples()):
            rec=dict(fold=fold,unit=int(row.unit),cycle=int(row.cycle),truth=float(row.RUL) if task=='regression' else str(row.health_band),
                     prediction=float(pred[i]) if task=='regression' else str(pred[i]),
                     model=name,features=representation,task=task)
            if task!='regression' and prob is not None:
                rec.update(probabilities=prob[i].tolist(),class_order=list(classes))
            predictions.append(rec)
    return records,predictions
