"""Verify and reuse completed TabICLv2 OOF targets across execution-only upgrades."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from .campaign import file_sha256


def load_verified_teacher(source, raw, data, model, environment):
    started=time.perf_counter()
    task=data.metadata['task_id']
    paths=list(Path(source).glob(f'data/group_*/task_{task}/*/teacher/*/state.json'))
    completed=[p for p in paths if json.loads(p.read_text()).get('status')=='complete']
    if not completed:return None
    if len(completed)!=1:raise ValueError('Ambiguous completed source teacher')
    state_path=completed[0];cache=state_path.parent
    identity=json.loads((cache/'manifest.json').read_text());state=json.loads(state_path.read_text())
    raw=pd.DataFrame(raw).reset_index(drop=True)
    y=data.y[data.train_indices]
    expected=dict(protocol='stratified five-fold TabICLv2 OOF v1',seed=0,
        raw_sha256=hashlib.sha256(pd.util.hash_pandas_object(raw,index=True).values.tobytes()).hexdigest(),
        columns=list(map(str,raw.columns)),dtypes=list(map(str,raw.dtypes)),
        labels=y.tolist(),train_indices=data.train_indices.tolist(),model=model,
        checkpoint={'path':model['checkpoint_path'],'sha256':model['checkpoint_sha256']},
        preprocessing='legacy',categorical_indices=data.metadata['categorical_indices'])
    for key,value in expected.items():
        if identity.get(key)!=value:raise ValueError(f'Teacher recovery mismatch: {key}')
    if identity['environment']['packages']!=environment['packages']:
        raise ValueError('Teacher numerical environment changed')
    if file_sha256(model['checkpoint_path'])!=model['checkpoint_sha256']:
        raise ValueError('Teacher checkpoint changed')
    path=cache/state['file']
    if state['completed_folds']!=5 or file_sha256(path)!=state['sha256']:
        raise ValueError('Incomplete/corrupt source teacher')
    with np.load(path,allow_pickle=False) as a:
        q=a['probabilities'].copy()
        if not np.array_equal(a['train_indices'],data.train_indices) or not np.array_equal(a['classes'],np.unique(y)):
            raise ValueError('Teacher row/class alignment changed')
        for fold,(_,query) in enumerate(StratifiedKFold(5,shuffle=True,random_state=0).split(raw,y)):
            if not np.all(a['fold_assignments'][query]==fold):raise ValueError('OOF assignments changed')
    if q.shape!=(len(y),len(np.unique(y))) or not np.isfinite(q).all() or (q<0).any() or not np.allclose(q.sum(1),1):
        raise ValueError('Invalid cached teacher probabilities')
    evidence=dict(directory=str(cache),identity=identity,probabilities_file=state['file'],
        probabilities_sha256=state['sha256'],reuse_source=str(Path(source).resolve()),
        source_manifest_sha256=file_sha256(cache/'manifest.json'),source_state_sha256=file_sha256(state_path),
        timing=dict(teacher_seconds=state['compute_seconds'],teacher_compute_seconds=0.0,
            teacher_invocation_seconds=time.perf_counter()-started,teacher_reused=True,
            teacher_new_fits=0,teacher_timed_rows=len(y),teacher_total_rows=len(y),
            teacher_completed_rows_before=len(y),teacher_protocol='stratified_5fold_oof_tabicl'))
    return q,evidence
