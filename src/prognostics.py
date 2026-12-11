"""Frozen research pipelines and causal feature-family ablations for final evaluation."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor,RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from cv_framework import SENSORS,pipeline,balanced_rows
from temporal_features import temporal_features
from feature_selection import select_sensors
from regime_normalization import RegimeNormalizer
from data import OP_COLS
from linear_models import LinearRegressor
from neighbors import WeightedKNN

FAMILIES={'mean':'_mean5','dispersion':'_std5','difference':'_delta','ewm':'_ewm5',
          'slope':'_slope5','anchor':'_from_first','lag':'_lag1','higher':('_skew5','_kurt5')}


def feature_design(frame,sensors=SENSORS,configuration='raw'):
    if configuration=='age_only':return frame[['cycle']].copy()
    raw=frame[list(sensors)+['cycle']].copy()
    if configuration in ['raw','original','variance','correlation','statistical','regime_raw']:return raw
    if configuration=='sensors_only':return raw.drop(columns='cycle')
    extended=configuration in ['temporal_extended','plus_lag','plus_higher','variance_std','only_lag','only_higher']
    allfeatures=temporal_features(frame,sensors,5,extended=extended)
    compact=[c for c in allfeatures if not any(token in c for token in ['_var5','_min5','_max5','_lag1','_skew5','_kurt5'])]
    columns=compact.copy()
    if configuration=='temporal_extended':columns=list(allfeatures.columns)
    elif configuration=='plus_lag':columns+=[c for c in allfeatures if c.endswith('_lag1')]
    elif configuration=='plus_higher':columns+=[c for c in allfeatures if c.endswith(('_skew5','_kurt5'))]
    elif configuration=='variance_std':columns+=[c for c in allfeatures if c.endswith('_var5')]
    elif configuration.startswith('only_'):
        family=configuration[5:];suffix=FAMILIES[family]
        columns=list(raw.columns)+[c for c in allfeatures if c.endswith(suffix)]
    elif configuration.startswith('without_'):
        family=configuration[8:]
        if family=='age':columns=[c for c in columns if c!='cycle']
        elif family=='raw':columns=[c for c in columns if c not in sensors]
        else:columns=[c for c in columns if not c.endswith(FAMILIES[family])]
    return allfeatures[columns]


def take_rows(frame,rows,design):
    keys=pd.MultiIndex.from_frame(frame[['unit','cycle']]);requested=pd.MultiIndex.from_frame(rows[['unit','cycle']])
    pos=keys.get_indexer(requested)
    if np.any(pos<0):raise ValueError('Unknown inspection row')
    return design.iloc[pos].reset_index(drop=True)


class PrognosticRegressor:
    """Pipeline fitting respects engine partition; full histories only supply causal features."""
    def __init__(self,model='GBR',features='temporal',regime=False,trees=100,depth=3,seed=42):
        self.model=model;self.features=features;self.regime=regime;self.trees=trees;self.depth=depth;self.seed=seed

    def _normalize(self,frame):
        if not self.regime:return frame
        f=frame.copy();arr=self.normalizer_.transform(f[OP_COLS+SENSORS+['cycle']])
        # Replace sensor columns so integer source columns can become floats
        # under pandas' strict dtype-preserving .loc assignment rules.
        f[SENSORS]=arr[:,:-1];return f

    def _training_design(self,frame,rows_per_engine):
        sampled=balanced_rows(frame,rows_per_engine)
        self.sensors_=select_sensors(sampled,self.features) if self.features in ['original','variance','correlation','statistical'] else SENSORS
        if self.regime:self.normalizer_=RegimeNormalizer().fit(sampled[OP_COLS+SENSORS+['cycle']])
        normalized=self._normalize(frame)
        design=feature_design(normalized,self.sensors_,self.features)
        x=take_rows(frame,sampled,design)
        self.columns_=list(x.columns)
        return x,sampled

    def fit(self,frame,rows_per_engine=40):
        x,sampled=self._training_design(frame,rows_per_engine)
        models={'OLS':lambda:LinearRegressor(), 'Ridge':lambda:LinearRegressor(l2=.1),
            'Lasso':lambda:LinearRegressor(solver='proximal',l1=.1,max_iter=15000,tol=1e-5),
            'KNN':lambda:WeightedKNN(n_neighbors=15),
            'CART':lambda:DecisionTreeRegressor(max_depth=6,min_samples_leaf=10,random_state=self.seed),
            'RF':lambda:RandomForestRegressor(n_estimators=80,min_samples_leaf=5,n_jobs=2,random_state=self.seed),
            'GBR':lambda:GradientBoostingRegressor(n_estimators=self.trees,learning_rate=.05,max_depth=self.depth,random_state=self.seed)}
        self.estimator_=pipeline(models[self.model]());self.estimator_.fit(x,sampled.RUL)
        self.columns_=list(x.columns);return self

    def matrix(self,frame,rows):
        return take_rows(frame,rows,feature_design(self._normalize(frame),self.sensors_,self.features))

    def predict(self,frame,rows):return self.estimator_.predict(self.matrix(frame,rows))


class PrognosticStageClassifier(PrognosticRegressor):
    """Grouped-CV-selected linear SVM with the same causal condition-aware design."""
    def __init__(self,features='temporal',regime=False,seed=42):
        super().__init__('SVM_linear',features,regime,seed=seed)

    def fit(self,frame,rows_per_engine=40):
        from sklearn.svm import SVC
        x,sampled=self._training_design(frame,rows_per_engine)
        self.estimator_=pipeline(SVC(kernel='linear',C=1,random_state=self.seed))
        self.estimator_.fit(x,sampled.health_band)
        return self
