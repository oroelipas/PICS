"""Model-agnostic contracts and algorithms for synthetic tabular contexts."""

from tfm_cc.synthetic_context_generation.contracts import (
    ContextObjective,
    SyntheticContextGenerator,
    SyntheticContextResult,
)
from tfm_cc.synthetic_context_generation.objectives import (
    OneNNObjective,
    ResampledDistillationObjective,
    TabPFNDistillationObjective,
    taco_classifier_factory,
    tabpfn_v3_factory,
)
from tfm_cc.synthetic_context_generation.sflsde import SFLSDE
from tfm_cc.synthetic_context_generation.adaptive_sflsde import AdaptiveSFLSDE
from tfm_cc.synthetic_context_generation.lsir import LSIR, LSIRContextGenerator, make_1nn_cost
from tfm_cc.synthetic_context_generation.unsupervised_objectives import (
    ClusterAgreementEvaluator,
    ClusterAgreementObjective,
    FacilityLocationEvaluator,
    MMDMatchEvaluator,
    NystromSpectralEvaluator,
    infer_gmm_clusters,
    pool_clusters,
)
from tfm_cc.synthetic_context_generation.probability_utils import (
    align_probability_columns,
    mean_kl_divergence,
    one_hot,
    temperature_scale,
)
from tfm_cc.synthetic_context_generation.gradient_distillation import (
    GradientContextDistiller,
    straight_through_snap,
    tabpfn_differentiable_factory,
)
from tfm_cc.synthetic_context_generation.differentiable_models import (
    DifferentiableContextModel,
    TabDPTDifferentiableContextModel,
    TabFMDifferentiableContextModel,
    TabPFNDifferentiableContextModel,
    build_differentiable_context_model,
)
from tfm_cc.synthetic_context_generation.icd import ICDContextOptimizer, balanced_random_initialization
from tfm_cc.synthetic_context_generation.tracking import (
    EvaluationRecord,
    ImprovementSnapshot,
    ObjectiveRecorder,
    ScoredImprovement,
    running_best,
    score_improvements,
)

__all__ = [
    "AdaptiveSFLSDE",
    "ContextObjective",
    "ClusterAgreementEvaluator",
    "ClusterAgreementObjective",
    "EvaluationRecord",
    "ImprovementSnapshot",
    "OneNNObjective",
    "ObjectiveRecorder",
    "ResampledDistillationObjective",
    "LSIR",
    "LSIRContextGenerator",
    "SFLSDE",
    "ScoredImprovement",
    "SyntheticContextGenerator",
    "SyntheticContextResult",
    "TabPFNDistillationObjective",
    "align_probability_columns",
    "FacilityLocationEvaluator",
    "GradientContextDistiller",
    "MMDMatchEvaluator",
    "NystromSpectralEvaluator",
    "make_1nn_cost",
    "mean_kl_divergence",
    "one_hot",
    "infer_gmm_clusters",
    "pool_clusters",
    "running_best",
    "score_improvements",
    "straight_through_snap",
    "tabpfn_v3_factory",
    "taco_classifier_factory",
    "tabpfn_differentiable_factory",
    "temperature_scale",
    "DifferentiableContextModel",
    "TabDPTDifferentiableContextModel",
    "TabFMDifferentiableContextModel",
    "TabPFNDifferentiableContextModel",
    "build_differentiable_context_model",
    "ICDContextOptimizer",
    "balanced_random_initialization",
]
