import os
from pathlib import Path

project_folder = Path(__file__).parents[3]
results_folder = project_folder / 'results'
artifacts_folder = project_folder / 'artifacts'

def lucos_experiment_data_folder(experiment_id):
    """Canonical data folder for one LUCoS experiment ID."""
    identifier = str(experiment_id).strip().lower()
    if not identifier or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for char in identifier):
        raise ValueError(f"Invalid LUCoS experiment ID: {experiment_id!r}")
    return artifacts_folder / 'experiments' / f'lucos_{identifier}' / 'data'

outputs_folder = project_folder / 'outputs'

log_folder = outputs_folder / 'logs'
datasets_folder = project_folder / 'datasets'
legacy_ckpt_folder = project_folder / 'checkpoints'
ckpt_folder = artifacts_folder / 'experiments' / 'unsupervised_context_selection' / 'data' / 'checkpoints'
config_path = project_folder / 'config'
tabpfn_ckpt_folder = legacy_ckpt_folder / 'tabpfn_checkpoints'

undersampling_ckpt_folder = ckpt_folder / 'Undersampling'
ssma_results_folder = artifacts_folder / 'experiments' / 'ssma_undersampling' / 'data' / 'OriginalSpace' / 'SSMAUnderSampler'


def change_permissions_rw(path):
    try:
        os.chmod(str(path), 0o777)
    except PermissionError:
        pass
