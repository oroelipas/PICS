"""Independent evaluation of any saved context, with persistent inference reuse."""
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,log_loss,roc_auc_score
from .preprocessing import FeaturePreparation
from .api import portable_labels
from .reporting import evaluate_context
from .artifacts import ContextSource,array_fingerprint,input_fingerprint,save_context,load_context,_name
from .generation import create_contexts
from .prediction_cache import cached_predictions,evaluator_identity
from tfm_cc.supervised_context_selection.campaign import atomic_json,file_sha256


def _metrics(y,p,classes):
    return dict(auc=float(roc_auc_score(y,p[:,1]) if len(classes)==2 else
        roc_auc_score(y,p,multi_class='ovr',labels=classes)),
        accuracy=float(accuracy_score(y,classes[p.argmax(1)])),log_loss=float(log_loss(y,p,labels=classes)))


def evaluate_contexts(sources,targets,*,X_test=None,y_test=None,output=None,provenance=None):
    """Evaluate each context/target pair; a matching cache avoids model construction.

    Named EvaluationTarget objects carry model identity; custom legacy factories
    retain their previous behavior unless supplied with an explicit cache identity.
    Query labels affect metrics, never cached inference. No context is truncated.
    """
    if (X_test is None)!=(y_test is None):raise ValueError('Supply both raw test features and labels')
    sources=list(sources)
    if not sources or not targets:raise ValueError('Select at least one source and target')
    if len({source.name for source in sources})!=len(sources):raise ValueError('Duplicate source identities')
    for name,factory in targets.items():
        _name(name)
        if not callable(factory):raise TypeError('Target must be an evaluator factory')
    directory=Path(output) if output is not None else None
    if directory is not None:
        directory.mkdir(parents=True,exist_ok=False)
        atomic_json(directory/'protocol.json',provenance or {})
    rows=[];heldout_hash=None
    for source in sources:
        for target,factory in targets.items():
            evaluator=None
            if X_test is None:
                evaluator=factory();raw_X=evaluator.X_eval;y=portable_labels(evaluator.y_eval)
            else:raw_X=X_test;y=portable_labels(y_test)
            fingerprint=input_fingerprint(X_test=raw_X,y_test=y)
            state=source.context.metadata.get('query_transform')
            X=FeaturePreparation.from_state(state).transform(raw_X) if state else np.asarray(raw_X,dtype=float)
            if X.ndim!=2 or X.shape[1]!=source.context.X_context.shape[1] or y.shape!=(len(X),) or not len(y):
                raise ValueError('Invalid held-out shapes or incompatible feature space')
            if not np.array_equal(np.unique(y),source.classes):raise ValueError('Held-out classes differ from source training classes')
            if heldout_hash is not None and fingerprint!=heldout_hash:raise ValueError('Targets/sources must use the same held-out split')
            heldout_hash=fingerprint
            def compute():
                nonlocal evaluator
                if X_test is None:evaluator.X_eval=X
                else:
                    build=getattr(factory,'build',None)
                    evaluator=build(X,y,representation=state) if callable(build) else factory(X,y)
                measured,p=evaluate_context(source.context,source.classes,evaluator)
                execution=dict(prediction_batch_size=evaluator.prediction_batch_size)
                settings=getattr(evaluator.classifier,'execution_settings',None)
                if callable(settings):execution['inference']=settings()
                if 'stage_timing' in measured:execution['stage_timing']=measured['stage_timing']
                return p,execution
            descriptor=evaluator_identity(factory,state) if hasattr(factory,'cache_identity') else None
            if descriptor is None:
                probabilities,execution=compute()
                cache=dict(persistent=False,reused=False,reason='Custom evaluator requires explicit cache identity',execution=execution)
            else:
                probabilities,cache=cached_predictions(source.context.X_context,source.context.y_context,X,source.classes,
                    descriptor,compute,directory=factory.cache_directory,require_cached=factory.require_cached,
                    provenance=dict(source=source.name,target=target,source_provenance=source.provenance,protocol=provenance or {}))
                execution=cache['execution']
            metrics=_metrics(y,probabilities,source.classes)
            if 'stage_timing' in execution:metrics['stage_timing']=execution['stage_timing']
            row=dict(source=source.name,method=source.context.method,target=target,
                requested_rows=source.context.requested_rows,actual_rows=len(source.context.y_context),
                source_provenance=source.provenance,query_transform=state,context_sha256=array_fingerprint(
                    X_context=source.context.X_context,y_context=source.context.y_context),
                test_sha256=fingerprint,prediction_batch_size=execution['prediction_batch_size'],
                prediction_cache=cache,test_metrics=metrics)
            rows.append(row)
            if directory is not None:
                pair=directory/source.name/target;pair.mkdir(parents=True)
                np.savez_compressed(pair/'probabilities.npz',probabilities=probabilities,y_test=y,classes=source.classes,test_indices=np.arange(len(y)))
                row['probabilities_sha256']=file_sha256(pair/'probabilities.npz')
                atomic_json(pair/'result.json',row)
    if directory is not None:atomic_json(directory/'transfer.json',rows)
    return rows
