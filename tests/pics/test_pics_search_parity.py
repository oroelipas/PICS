from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB

from tfm_cc.context_compression import GenerationRequest
from tfm_cc.pics import PICSCompressor
from tfm_cc.pics.teacher import prepare_teacher_probabilities
from tfm_cc.supervised_context_selection.benchmark_data import prepare_benchmark
from tfm_cc.supervised_context_selection.evaluators import ClassifierEvaluator
from tfm_cc.supervised_context_selection.synthetic_campaign import (
    SyntheticCampaignConfig,
    run_synthetic_campaign_split,
)


def test_public_pics_and_benchmark_match_with_aligned_protocol(tmp_path):
    X, y = load_iris(return_X_y=True)
    train, test = next(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    request = GenerationRequest(X[train], y[train], 12, seed=4)
    model = {"n_estimators": 8}
    compressor = PICSCompressor(
        teacher_model=model,
        cache_directory=tmp_path / "teacher",
        classifier_factory=GaussianNB,
        teacher_factory=GaussianNB,
        population_size=6,
        max_iterations=1,
    )
    api = compressor.compress(request)
    targets, receipt = prepare_teacher_probabilities(
        request.X_train,
        request.y_train,
        backend="tabpfn",
        model=api.metadata["teacher_model"],
        seed=request.seed,
        cache_directory=tmp_path / "teacher",
        classifier_factory=GaussianNB,
    )
    assert receipt["timing"]["teacher_reused"]
    data = prepare_benchmark(
        X, y, train, test, validation_size=0, preprocessing="legacy",
        preprocessing_fit="outer_train", metadata={"dataset_name": "iris"},
    )
    config = SyntheticCampaignConfig(
        percentages=(10,), seed=request.seed, population_size=6, max_iterations=1,
        initialization="balanced", search_objective="kd_kl", search_backend="tabpfn",
        teacher_backend="tabpfn", search_model=api.metadata["student_model"],
        teacher_model=api.metadata["teacher_model"], lambda_ce=0.1, evaluators=(),
    )

    def student(backend, inputs, labels, settings, metadata):
        return ClassifierEvaluator(inputs, labels, GaussianNB, metric="logloss", strict=True)

    run = run_synthetic_campaign_split(
        data, config, tmp_path / "benchmark", environment={"cpu_parity": True},
        full_train_teacher_probabilities=targets, search_evaluator_factory=student,
    )
    with np.load(Path(run["directory"]) / "contexts/pct_10.npz") as artifact:
        np.testing.assert_array_equal(artifact["initial_train_indices"], train[api.metadata["initial_indices"]])
        np.testing.assert_array_equal(artifact["X_context"], api.X_context)
        np.testing.assert_array_equal(artifact["y_context"], api.y_context)
        np.testing.assert_array_equal(artifact["history_score"], [row["score"] for row in api.metadata["history"]])
        query = data.X[test]
        api_probs = GaussianNB().fit(api.X_context, api.y_context).predict_proba(query)
        campaign_probs = GaussianNB().fit(artifact["X_context"], artifact["y_context"]).predict_proba(query)
        np.testing.assert_array_equal(api_probs, campaign_probs)
