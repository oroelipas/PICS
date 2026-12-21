"""Parallel independent lambda fits, preserving sklearn 1.9.0 transformation math.

The fitting sequence follows sklearn.preprocessing.PowerTransformer._fit
(BSD-3-Clause, scikit-learn developers); only independent column optimizers
are distributed. Scaling and actual transformations retain original row order.
"""
from importlib.metadata import version
from numbers import Integral
import numpy as np
from scipy import stats
from scipy.special import boxcox
from joblib import Parallel, delayed, parallel_config
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.preprocessing._data import _is_constant_feature
from sklearn.utils._param_validation import Interval


def optimize_column(column,method):
    transformer=PowerTransformer(method=method)
    return (transformer._yeo_johnson_optimize(column) if method=='yeo-johnson'
            else transformer._box_cox_optimize(column))


class ParallelPowerTransformer(PowerTransformer):
    _parameter_constraints={**PowerTransformer._parameter_constraints,
        'n_jobs':[Interval(Integral,1,None,closed='left')]}

    def __init__(self,method='yeo-johnson',*,standardize=True,copy=True,n_jobs=4):
        super().__init__(method=method,standardize=standardize,copy=copy)
        self.n_jobs=n_jobs

    def _fit(self,X,y=None,force_transform=False):
        if self.n_jobs==1 or X.shape[1]<64:
            return super()._fit(X,y,force_transform=force_transform)
        if version('scikit-learn')!='1.9.0':
            raise ValueError('Parallel power adapter requires pinned scikit-learn 1.9.0')
        X=self._check_input(X,in_fit=True,check_positive=True)
        if not self.copy and not force_transform: X=X.copy()
        n_samples=len(X)
        mean=np.mean(X,axis=0,dtype=np.float64); var=np.var(X,axis=0,dtype=np.float64)
        constant=[self.method=='yeo-johnson' and _is_constant_feature(var[i],mean[i],n_samples)
                  for i in range(X.shape[1])]
        active=[i for i in range(X.shape[1]) if not constant[i]]
        with parallel_config(backend='loky',inner_max_num_threads=1):
            fitted=Parallel(n_jobs=self.n_jobs)(delayed(optimize_column)(X[:,i],self.method) for i in active)
        with np.errstate(invalid='ignore'):
            self.lambdas_=np.ones(X.shape[1],dtype=X.dtype)
            self.lambdas_[active]=fitted
            transform=stats.yeojohnson if self.method=='yeo-johnson' else boxcox
            for i in active:
                if self.standardize or force_transform:
                    X[:,i]=transform(X[:,i],self.lambdas_[i])
        if self.standardize:
            self._scaler=StandardScaler(copy=False).set_output(transform='default')
            if force_transform: X=self._scaler.fit_transform(X)
            else: self._scaler.fit(X)
        return X
