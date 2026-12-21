"""Persistent predictions keyed by exact fitted context, queries and evaluator."""
from contextlib import contextmanager
import hashlib
from importlib.metadata import version, PackageNotFoundError
import inspect
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from .artifacts import array_fingerprint, atomic_npz
from tfm_cc.supervised_context_selection.campaign import atomic_json, file_sha256


def default_cache_root():
    if os.environ.get('LUCOS_EVALUATION_CACHE_DIR'):
        return Path(os.environ['LUCOS_EVALUATION_CACHE_DIR']).expanduser().resolve()
    base=Path(__file__).resolve().parent
    try:
        common=Path(subprocess.check_output(['git','-C',str(base),'rev-parse','--git-common-dir'],text=True,stderr=subprocess.DEVNULL).strip())
        return (common if common.is_absolute() else base/common).resolve().parent/'artifacts/cache/evaluation/predictions'
    except (OSError,subprocess.CalledProcessError):
        return Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'lucos/evaluation/predictions'


@contextmanager
def locked(directory):
    import fcntl
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'prediction.lock').open('a+') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


def evaluator_identity(target, representation=None):
    """Resolve identity before creating a model or reading API credentials."""
    from .models import make_evaluator
    if target.factory is not make_evaluator and target.cache_identity is None:
        return None  # Arbitrary legacy test/user factories need an explicit identity.
    model=dict(target.model)
    backend=target.backend
    if backend.startswith('tabpfn-api-'):
        from .prior_labs import teacher_settings
        model=teacher_settings(backend,model)
        model.pop('token_file',None)
    packages={}
    for package in ('numpy','pandas','scikit-learn','torch','tabpfn-client' if backend.startswith('tabpfn-api-') else backend):
        try:packages[package]=version(package)
        except PackageNotFoundError:pass
    checkpoints=[]
    if backend=='tabpfn' and target.factory is make_evaluator:
        from tabpfn.model_loading import resolve_model_path
        paths,_,_,_=resolve_model_path(None,'classifier',version='v'+str(model.get('model_version','3')))
        for path in paths:
            if not Path(path).is_file():
                raise FileNotFoundError('Retain the local evaluator checkpoint to verify cached prediction identity')
            checkpoints.append(dict(name=Path(path).name,sha256=file_sha256(path)))
    for key in ('checkpoint_path','model_weight_path'):
        if model.get(key):
            path=Path(model[key]).expanduser().resolve()
            if not path.is_file():raise FileNotFoundError(path)
            checkpoints.append(dict(name=path.name,sha256=file_sha256(path)))
    # Fingerprint inference implementation, not a moving Git commit or method code.
    files=[Path(__file__),Path(__file__).with_name('models.py'),Path(__file__).with_name('reporting.py')]
    if backend.startswith('tabpfn-api-'):files.append(Path(__file__).with_name('prior_labs.py'))
    else:
        from tfm_cc.supervised_context_selection import evaluators
        files.append(Path(evaluators.__file__))
        if backend=='tabpfn':
            files.extend(Path(evaluators.__file__).parent/name for name in ('tabpfn_native_kv.py','tabpfn_first_batch_policy.py'))
    return dict(schema_version=1,backend=backend,model=model,packages=packages,checkpoints=checkpoints,
        representation=representation,data_metadata=target.metadata,explicit_identity=target.cache_identity,
        implementation={path.name:file_sha256(path) for path in files})


def cached_predictions(X_train,y_train,X_query,classes,descriptor,compute,*,directory=None,provenance=None,require_cached=False):
    """A hit never invokes compute; labels of queries are not inference inputs."""
    train_hash=array_fingerprint(X_train=X_train,y_train=y_train)
    query_hash=array_fingerprint(X_query=X_query)
    identity=dict(protocol='context_prediction_v1',train_sha256=train_hash,query_sha256=query_hash,evaluator=descriptor)
    key=hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()
    root=Path(directory).expanduser().resolve() if directory else default_cache_root()
    unit=root/key
    with locked(unit):
        manifest=unit/'manifest.json';state=unit/'complete.json'
        if manifest.exists():
            if json.loads(manifest.read_text())['identity']!=identity:raise ValueError('Evaluation cache identity collision')
        else:atomic_json(manifest,dict(identity=identity))
        reused=state.exists()
        if reused:
            receipt=json.loads(state.read_text());path=unit/receipt['file']
            if file_sha256(path)!=receipt['sha256']:raise ValueError('Corrupt evaluation prediction cache')
            with np.load(path,allow_pickle=False) as arrays:
                p=arrays['probabilities'].copy()
                if not np.array_equal(arrays['classes'],classes):raise ValueError('Cached class order mismatch')
        else:
            if require_cached:raise RuntimeError("Required evaluator predictions are absent; model calls are disabled")
            p,execution=compute()
            p=np.asarray(p,dtype=float)
            if p.shape!=(len(X_query),len(classes)) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1):
                raise ValueError('Invalid evaluator probabilities')
            path=unit/'probabilities.npz'
            atomic_npz(path,probabilities=p,classes=classes,query_indices=np.arange(len(X_query)))
            receipt=dict(file=path.name,sha256=file_sha256(path),execution=execution)
            atomic_json(state,receipt)
        if p.shape!=(len(X_query),len(classes)) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1):
            raise ValueError('Invalid cached evaluator probabilities')
        references=unit/'provenance';references.mkdir(exist_ok=True)
        reference=provenance or {}
        reference_key=hashlib.sha256(json.dumps(reference,sort_keys=True,allow_nan=False).encode()).hexdigest()
        atomic_json(references/f'{reference_key}.json',reference)
    return p,dict(persistent=True,reused=reused,key=key,directory=str(unit),
        train_sha256=train_hash,query_sha256=query_hash,probabilities_sha256=receipt['sha256'],execution=receipt['execution'])
