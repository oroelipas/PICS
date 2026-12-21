"""Experimental TabPFN v3 first-query-and-KV fusion. Not for production."""
import dataclasses
from functools import lru_cache, partial
from importlib.metadata import version
from unittest.mock import patch
import torch
import tabpfn.base
import tabpfn.inference as upstream
from .tabpfn_model_reuse import reusing_tabpfn_classifier

class FusedFirstBatchEngine(upstream.InferenceEngineExplicitKVCache):
    def _build_cache(self, **kwargs):
        # Keep per-estimator fitted preprocessing, but defer context model pass.
        return None

    def _call_model(self, *, device, cache_index, X_test, y_train, feature_schema,
                    autocast, only_return_standard_out, model_index, save_peak_mem,
                    gpu_preprocessor, task_type):
        if self.kv_caches[cache_index] is not None:
            return super()._call_model(device=device, cache_index=cache_index, X_test=X_test,
                y_train=y_train, feature_schema=feature_schema, autocast=autocast,
                only_return_standard_out=only_return_standard_out, model_index=model_index,
                save_peak_mem=save_peak_mem, gpu_preprocessor=gpu_preprocessor, task_type=task_type)
        member=self.ensemble_members[cache_index]
        model=self.model_caches[model_index].get(device)
        if self.force_inference_dtype is not None:
            model.type(self.force_inference_dtype)
        dtype=self.force_inference_dtype or torch.float32
        train=torch.as_tensor(member.X_train,dtype=dtype,device=device)
        test=torch.as_tensor(X_test,dtype=dtype,device=device)
        targets=torch.as_tensor(y_train,dtype=dtype,device=device)
        X=torch.cat((train,test),dim=0).unsqueeze(1)
        X, feature_schema=upstream._maybe_run_gpu_preprocessing(X,gpu_preprocessor,feature_schema,num_train_rows=len(train))
        if self.force_inference_dtype is not None:
            X=X.type(self.force_inference_dtype);targets=targets.type(self.force_inference_dtype)
        options=dataclasses.replace(model.get_default_performance_options(),
            save_peak_memory_factor=upstream.DEFAULT_SAVE_PEAK_MEMORY_FACTOR if save_peak_mem else None)
        categories=[feature_schema.indices_for(upstream.FeatureModality.CATEGORICAL)]
        with upstream.get_autocast_context(device,enabled=autocast),torch.inference_mode():
            output,cache=model(X,targets,only_return_standard_out=only_return_standard_out,
                categorical_inds=categories,performance_options=options,return_kv_cache=True)
        if cache is None:raise RuntimeError('No KV cache produced')
        self.kv_caches[cache_index]=cache if self.keep_cache_on_device else cache.to('cpu')
        self.fused_builds = getattr(self, "fused_builds", 0) + 1
        return output

class FusedFirstBatchMixin:
    def fit(self,X,y):
        with patch.object(tabpfn.base,'InferenceEngineExplicitKVCache',partial(FusedFirstBatchEngine,maybe_quantize_kv_cache=False)):
            return super().fit(X,y)

@lru_cache(maxsize=1)
def fused_tabpfn_classifier(reuse_model=True):
    if version('tabpfn')!='8.0.7':raise RuntimeError('Prototype pinned to tabpfn 8.0.7')
    from tabpfn import TabPFNClassifier
    base = reusing_tabpfn_classifier() if reuse_model else TabPFNClassifier
    return type('FusedFirstBatchTabPFN',(FusedFirstBatchMixin,base),{'__module__':__name__})
