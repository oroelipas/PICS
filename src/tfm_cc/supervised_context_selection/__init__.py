"""Supervised context selection, generation, baselines, and evaluation."""

from tfm_cc.supervised_context_selection.baselines import (
    kmeans_context,
    stratified_random_context,
)
from tfm_cc.supervised_context_selection.attention_selection import (
    aggregate_attention_scores,
    attention_context,
)
from tfm_cc.supervised_context_selection.benchmark import (
    SeedEvaluationSplit,
    SupervisedFold,
    evaluate_fold,
    iter_stratified_folds,
    prepare_supervised_fold,
    split_seed_evaluation_pool,
)
from tfm_cc.supervised_context_selection.evaluators import (
    ClassifierEvaluator,
    KLDivergenceEvaluator,
    OneNNEvaluator,
    TabFMEvaluator,
    TabPFNEvaluator,
    TabDPTEvaluator,
    classification_auc,
    context_classification_metrics,
    eval_cap_from_cost,
)
from tfm_cc.supervised_context_selection.synthetic_campaign import (
    DEFAULT_PERCENTAGES,
    SUPPORTED_EVALUATORS,
    PercentageBudget,
    SyntheticCampaignConfig,
    resolve_percentage_budgets,
    run_synthetic_campaign_split,
    synthetic_feature_constraints,
)
from tfm_cc.supervised_context_selection.icd_campaign import (
    ICDBudget,
    ICDCampaignConfig,
    SUPPORTED_GRADIENT_BACKENDS,
    resolve_icd_budgets,
    run_icd_campaign_split,
)
from tfm_cc.supervised_context_selection.retrieval import (
    query_knn_retrieval_metrics,
)
from tfm_cc.supervised_context_selection.ensembles import (
    ensemble_mean_probabilities,
    ensemble_storage_size,
    select_diverse_members,
)
from tfm_cc.supervised_context_selection.pipeline import (
    SupervisedContextResult,
    generate_from_selected,
    run_sflsde,
    run_ssma_sflsde,
    run_supervised_pipeline,
)
from tfm_cc.supervised_context_selection.heuristics import (
    allocate_class_budget,
    balanced_random_context,
    density_margin_context,
    embedding_coreset_context,
    marginal_utility_scores,
    ratio_stratified_context,
    utility_context,
)
from tfm_cc.supervised_context_selection.meta_selection import (
    INSTANCE_META_FEATURE_NAMES,
    instance_meta_features,
    select_by_meta_scores,
    selection_targets,
)
from tfm_cc.supervised_context_selection.tree_distillation import (
    TreeDistillationResult,
    distill_classifier_to_trees,
    make_transfer_set,
)
from tfm_cc.supervised_context_selection.dataset_meta_features import (
    DEFAULT_META_FEATURE_GROUPS,
    balanced_dataset_partitions,
    dataset_summary,
    extract_dataset_meta_features,
    stratified_meta_subsample,
)

__all__ = [
    "ClassifierEvaluator",
    "KLDivergenceEvaluator",
    "DEFAULT_PERCENTAGES",
    "DEFAULT_META_FEATURE_GROUPS",
    "INSTANCE_META_FEATURE_NAMES",
    "OneNNEvaluator",
    "PercentageBudget",
    "SUPPORTED_EVALUATORS",
    "SupervisedContextResult",
    "SupervisedFold",
    "SeedEvaluationSplit",
    "TabPFNEvaluator",
    "TabFMEvaluator",
    "TabDPTEvaluator",
    "SyntheticCampaignConfig",
    "TreeDistillationResult",
    "allocate_class_budget",
    "aggregate_attention_scores",
    "attention_context",
    "balanced_random_context",
    "balanced_dataset_partitions",
    "classification_auc",
    "context_classification_metrics",
    "density_margin_context",
    "dataset_summary",
    "distill_classifier_to_trees",
    "embedding_coreset_context",
    "ensemble_mean_probabilities",
    "ensemble_storage_size",
    "eval_cap_from_cost",
    "evaluate_fold",
    "extract_dataset_meta_features",
    "generate_from_selected",
    "iter_stratified_folds",
    "instance_meta_features",
    "kmeans_context",
    "marginal_utility_scores",
    "make_transfer_set",
    "prepare_supervised_fold",
    "query_knn_retrieval_metrics",
    "ratio_stratified_context",
    "resolve_percentage_budgets",
    "run_sflsde",
    "run_ssma_sflsde",
    "run_supervised_pipeline",
    "run_synthetic_campaign_split",
    "select_by_meta_scores",
    "select_diverse_members",
    "selection_targets",
    "split_seed_evaluation_pool",
    "stratified_random_context",
    "stratified_meta_subsample",
    "synthetic_feature_constraints",
    "utility_context",
    "ICDBudget",
    "ICDCampaignConfig",
    "SUPPORTED_GRADIENT_BACKENDS",
    "resolve_icd_budgets",
    "run_icd_campaign_split",
]
