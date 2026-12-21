"""Label-free RBF-kernel objectives for synthetic context generation.

The objectives retain the historical ``score(X_proto, y_proto)`` interface;
labels are accepted for contract compatibility and intentionally ignored.
"""

from __future__ import annotations
import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier


def _rbf(A, B, gamma):
    """RBF kernel matrix k(a,b) = exp(-gamma * ||a-b||^2), gamma = 1/(2 sigma^2)."""
    d2 = (np.sum(A * A, 1)[:, None] + np.sum(B * B, 1)[None, :]
          - 2.0 * A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-gamma * d2)


def infer_gmm_clusters(X_embed, k_range=range(2, 11), random_state=0):
    """Infer pool pseudo-labels using BIC-selected Gaussian mixtures."""
    X_embed = np.asarray(X_embed, dtype=float)
    if X_embed.ndim != 2 or len(X_embed) < 1 or not np.all(np.isfinite(X_embed)):
        raise ValueError("X_embed must be a non-empty finite two-dimensional array")
    if len(X_embed) == 1:
        return np.zeros(1, dtype=int), 1

    candidates = sorted({int(k) for k in k_range if 1 <= int(k) <= len(X_embed)})
    if not candidates:
        raise ValueError("k_range must contain a feasible positive cluster count")
    best = None
    best_bic = np.inf
    for k in candidates:
        try:
            model = GaussianMixture(
                n_components=k, covariance_type="full", n_init=3,
                random_state=random_state,
            ).fit(X_embed)
            bic = model.bic(X_embed)
            if bic < best_bic:
                best, best_bic = model, bic
        except (ValueError, np.linalg.LinAlgError):
            continue
    if best is None:
        raise ValueError("no Gaussian mixture candidate could be fitted")
    return best.predict(X_embed), int(best.n_components)


class ClusterAgreementObjective:
    """Score how well 1-NN prototypes reproduce pool pseudo-clusters."""

    def __init__(self, X_pool, cluster_ids, alpha=0.9):
        self.X_pool = np.asarray(X_pool, dtype=float)
        self.cluster_ids = np.asarray(cluster_ids)
        if self.X_pool.ndim != 2 or len(self.X_pool) < 1:
            raise ValueError("X_pool must be a non-empty two-dimensional array")
        if not np.all(np.isfinite(self.X_pool)):
            raise ValueError("X_pool must contain only finite values")
        if self.cluster_ids.ndim != 1 or len(self.cluster_ids) != len(self.X_pool):
            raise ValueError("cluster_ids must be one-dimensional and match X_pool")
        self.alpha = float(alpha)
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.all_clusters = np.unique(self.cluster_ids)
        distances = pairwise_distances(self.X_pool)
        self.diversity_scale = max(float(np.percentile(distances, 90)), 1e-12)
        self.name = f"cluster-agree-{self.alpha:g}"

    def score(self, X_context, y_context):
        X_context = np.asarray(X_context, dtype=float)
        y_context = np.asarray(y_context)
        if X_context.ndim != 2 or y_context.ndim != 1:
            raise ValueError("context features and labels must be 2-D and 1-D")
        if len(X_context) != len(y_context):
            raise ValueError("context features and labels must have equal length")
        if len(X_context) < 1:
            return 0.0
        if X_context.shape[1] != self.X_pool.shape[1]:
            raise ValueError("context and pool must have equal feature counts")
        if not np.all(np.isfinite(X_context)):
            raise ValueError("X_context must contain only finite values")
        if not set(self.all_clusters.tolist()).issubset(set(np.unique(y_context).tolist())):
            return 0.0

        classifier = KNeighborsClassifier(n_neighbors=1).fit(X_context, y_context)
        agreement = float(np.mean(classifier.predict(self.X_pool) == self.cluster_ids))
        if len(X_context) < 2:
            diversity = 0.0
        else:
            distances = pairwise_distances(X_context)
            diversity = float(
                np.sum(np.triu(distances, 1)) / (len(X_context) * (len(X_context) - 1) / 2)
            )
            diversity = float(np.clip(diversity / self.diversity_scale, 0.0, 1.0))
        return float(np.clip(self.alpha * agreement + (1.0 - self.alpha) * diversity, 0.0, 1.0))


# Historical names retained for scripts that imported the original module.
ClusterAgreementEvaluator = ClusterAgreementObjective
pool_clusters = infer_gmm_clusters


class _KernelPoolEvaluator:
    """Shared pool-kernel precomputation for the D14 kernel objectives.

    Parameters
    ----------
    X_embed : (N, D) pool in the search embedding space
    cluster_ids : ignored (interface compatibility with the cluster-based
        evaluators); these objectives are label-free
    subsample : max pool rows used for kernel quantities (D14: 3000)
    seed : subsample RNG seed (D14 probe: RandomState(0))
    """

    def __init__(self, X_embed, cluster_ids=None, subsample=3000, seed=0):
        self.X_pool = np.asarray(X_embed, dtype=float)
        if self.X_pool.ndim != 2 or len(self.X_pool) < 1:
            raise ValueError("X_embed must be a non-empty two-dimensional array")
        if not np.all(np.isfinite(self.X_pool)):
            raise ValueError("X_embed must contain only finite values")
        if int(subsample) < 1:
            raise ValueError("subsample must be >= 1")
        N = len(self.X_pool)
        rng = np.random.RandomState(seed)
        q_idx = np.sort(rng.choice(N, size=min(int(subsample), N), replace=False))
        self.Xq = self.X_pool[q_idx]
        D = pairwise_distances(self.Xq)
        positive_distances = D[D > 0]
        med = float(np.median(positive_distances)) if positive_distances.size else 1.0
        self.sigma = max(med, 1e-12)
        self.gamma = 1.0 / (2.0 * self.sigma * self.sigma)
        self.K_QQ = _rbf(self.Xq, self.Xq, self.gamma)
        self.fro_QQ = float(np.linalg.norm(self.K_QQ))
        self.mean_K_QQ = float(self.K_QQ.mean())

    def _check(self, X_proto):
        X_proto = np.asarray(X_proto, dtype=float)
        if X_proto.ndim != 2 or len(X_proto) < 1:
            return None
        if not np.all(np.isfinite(X_proto)):
            raise ValueError("X_proto must contain only finite values")
        if X_proto.shape[1] != self.X_pool.shape[1]:
            raise ValueError(
                f"prototype dim {X_proto.shape[1]} != pool dim {self.X_pool.shape[1]}: "
                f"search space and evaluator space disagree")
        return X_proto


class FacilityLocationEvaluator(_KernelPoolEvaluator):
    """I3 FL-COVER (D14): f(S) = (1/N) sum_{x in P} max_{s in S} k(x, s).

    Facility-location kernel coverage: every pool point must have some context
    instance similar to it. Monotone submodular. Measured D14 Delta-corr
    +0.228 (best CPU candidate). Value range [0, 1], maximised.
    """

    def __init__(self, X_embed, cluster_ids=None, subsample=3000, seed=0):
        super().__init__(X_embed, cluster_ids, subsample, seed)
        self.name = "fl-cover"

    def score(self, X_proto, y_proto=None):
        X_proto = self._check(X_proto)
        if X_proto is None:
            return 0.0
        K_QS = _rbf(self.Xq, X_proto, self.gamma)
        return float(K_QS.max(axis=1).mean())


class NystromSpectralEvaluator(_KernelPoolEvaluator):
    """I1 LANDMARK-SPECTRAL (D14):
    f(S) = 1 - ||K_PP - K_PS K_SS^+ K_SP||_F / ||K_PP||_F.

    Nystrom kernel reconstruction: S is a landmark set whose span must
    reproduce the pool's similarity structure. Pseudo-inverse with 1e-8
    jitter. Implicit de-redundancy (duplicate landmarks add collinear
    columns). Measured D14 Delta-corr +0.203. Value range [0, 1] (K - approx
    is PSD for Nystrom), maximised.
    """

    def __init__(self, X_embed, cluster_ids=None, subsample=3000, seed=0):
        super().__init__(X_embed, cluster_ids, subsample, seed)
        self.name = "nystrom-spectral"

    def score(self, X_proto, y_proto=None):
        X_proto = self._check(X_proto)
        if X_proto is None:
            return 0.0
        K_QS = _rbf(self.Xq, X_proto, self.gamma)
        K_SS = _rbf(X_proto, X_proto, self.gamma)
        K_SS_jit = K_SS + 1e-8 * np.eye(len(X_proto))
        K_approx = K_QS @ np.linalg.pinv(K_SS_jit) @ K_QS.T
        err = float(np.linalg.norm(self.K_QQ - K_approx)
                    / max(self.fro_QQ, 1e-12))
        return float(np.clip(1.0 - err, 0.0, 1.0))


class MMDMatchEvaluator(_KernelPoolEvaluator):
    """I5 MMD-MATCH (D14): f(S) = -MMD^2_k(uniform_S, uniform_P)
    = -( (1/K^2) sum k(s,s') + (1/N^2) sum k(x,x') - (2/(KN)) sum k(x,s) ).

    Distributional matching in the RBF RKHS: coverage (cross term) plus
    redundancy/typicality penalty (S-S term) in one principle; the pool-pool
    term is precomputed once. Returns the NEGATIVE MMD^2 (exactly the D14
    signal), so it is maximised; value range [-2, 0]. Measured D14 Delta-corr
    +0.185.
    """

    def __init__(self, X_embed, cluster_ids=None, subsample=3000, seed=0):
        super().__init__(X_embed, cluster_ids, subsample, seed)
        self.name = "mmd-match"

    def score(self, X_proto, y_proto=None):
        X_proto = self._check(X_proto)
        if X_proto is None:
            return -2.0
        K_QS = _rbf(self.Xq, X_proto, self.gamma)
        K_SS = _rbf(X_proto, X_proto, self.gamma)
        mmd2 = max(0.0, float(K_SS.mean() + self.mean_K_QQ - 2.0 * K_QS.mean()))
        return -mmd2
