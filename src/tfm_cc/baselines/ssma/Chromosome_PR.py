"""
Chromosome_PR: prototype-reduction chromosome for SSMA-TabPFN.

Drop-in subclass of `tfm_cc.SSMA.Chromosome.Chromosome` that changes ONLY the
things responsible for the "collapse to ~1 prototype per class" behaviour of the
original code, while keeping everything else (gene encoding, class-coverage
guarantees, checkpoint (de)serialisation, TabPFN limits) intact.

What changes and why
--------------------
Original fitness:
    reduction = 0.5*linear_reduction + 0.5*log_reduction
    linear_reduction = 1 - S/500                     # 500 hardcoded
    log_reduction    : normalised between log2(n_classes) and log2(500)
                       -> saturates (reward = max) exactly at S = n_classes
    fitness          = alpha*val_auc + (1-alpha)*reduction

Two problems for *prototype reduction*:
  (1) `max_selection_size = 500` is a hardcoded denominator, so the reduction
      pressure is identical across datasets and unrelated to the real pool size.
  (2) The log term is floored at `log2(n_classes)`, i.e. the reward is maximised
      at exactly n_classes selected instances (~1 per class). This actively pulls
      every solution toward 1 prototype/class, instead of letting the number of
      prototypes *per class* emerge from the accuracy--reduction trade-off.

Prototype-reduction fitness (this class):
    reduction = (N - S) / (N - n_classes)            # anchored to real pool N
    fitness   = alpha*val_auc + (1-alpha)*reduction
  - Continuous over the whole [n_classes, N] range, no artificial saturation.
  - `reduction == 1` only in the degenerate S = n_classes case; there is a real,
    smooth gradient for every intermediate size, so a class that needs 3 or 5
    prototypes can keep them as long as they pay for themselves in val_auc.

Also: a balanced local search (`local_search`) that no longer hard-biases toward
removal, so under-represented / multi-modal classes can *grow* extra prototypes.

This file does not run TabPFN itself; it is exercised by SSMA_PR.
"""

import logging
import numpy as np

from .Chromosome import Chromosome, TABPFN_MAX_SAMPLES

logger = logging.getLogger("tfm_cc")


class Chromosome_PR(Chromosome):
    def __init__(self, n_genes, initial_selection_size, genes=None, y_train=None,
                 val_size_split=0.2, n_train_pool=None):
        super().__init__(n_genes, initial_selection_size, genes=genes,
                         y_train=y_train, val_size_split=val_size_split)
        # Size of the real candidate pool used to normalise the reduction term.
        # Defaults to n_genes (the chromosome length == candidate pool size).
        self.n_train_pool = int(n_train_pool) if n_train_pool is not None else int(n_genes)

    # -- serialisation: keep n_train_pool across save/load -------------------
    def to_dict(self):
        d = super().to_dict()
        d["n_train_pool"] = int(self.n_train_pool)
        return d

    def __setstate__(self, state):
        if "n_train_pool" not in state:
            state["n_train_pool"] = int(state.get("n_genes", 0))
        super().__setstate__(state)

    # -- prototype-reduction reduction term ----------------------------------
    def reduction_metric(self):
        """Continuous reduction in [0, 1], anchored to the real pool size N.

        reduction = (N - S) / (N - n_classes)
        S = n_classes  -> 1.0 (degenerate 1/class corner)
        S = N          -> 0.0 (no reduction)
        No saturation floor at n_classes: every size in between has a gradient,
        so per-class prototype counts are free to grow where they help.
        """
        S = self.count_active()
        N = max(self.n_train_pool, 1)
        floor = max(self.n_classes, 1)
        denom = max(N - floor, 1)
        red = (N - S) / denom
        return float(np.clip(red, 0.0, 1.0))

    def evaluate(self, classifier, X_train, y_train, X_val=None, y_val=None,
                 X_test=None, y_test=None, alpha=0.5, trained=False):
        """Same TabPFN evaluation as the parent, but with the PR reduction term.

        We reuse the parent to run TabPFN and populate val/test metrics, then
        overwrite `reduction` and `fitness` with the prototype-reduction version.
        Infeasible chromosomes (parent set fitness to 0) stay infeasible.
        """
        selected_indices = np.where(self.genes == 1)[0]
        n_selected = len(selected_indices)

        # Reproduce the parent feasibility gate so we never claim a fitness for
        # an unevaluable subset.
        if n_selected > TABPFN_MAX_SAMPLES or n_selected < 2:
            self.reset_clf_metrics()
            return 0
        y_sub = y_train[selected_indices]
        if len(np.unique(y_sub)) < len(np.unique(y_train)):
            self.reset_clf_metrics()
            return 0

        # Let the parent do the actual TabPFN fit/predict + metric bookkeeping.
        super().evaluate(classifier, X_train, y_train, X_val, y_val,
                         X_test, y_test, alpha=alpha, trained=trained)

        # If the parent flagged infeasibility (fitness==0 and val_auc==0), respect it.
        if self.val_auc == 0.0 and self.fitness == 0.0:
            return self.fitness

        # Override reduction + fitness with the PR definition.
        self.linear_reduction = 1.0 - (n_selected / max(self.n_train_pool, 1))
        self.log_reduction = 0.0  # unused in PR; kept for schema compatibility
        self.reduction = self.reduction_metric()
        self.alpha = alpha
        self.fitness = (alpha * self.val_auc) + ((1.0 - alpha) * self.reduction)
        return self.fitness

    # -- balanced local search ----------------------------------------------
    def local_search(self, X_train, y_train, X_val, y_val, X_test, y_test,
                     classifier, alpha, attempts=10, p_remove=0.5):
        """First-improvement local search with a *balanced* add/remove policy.

        The original SSMA local search removes with 70% probability, which makes
        it hard for a hard/multi-modal class to accumulate a 2nd/3rd prototype.
        Here `p_remove` defaults to 0.5 so the search can freely grow classes
        that need more prototypes; the reduction term in the fitness still
        provides the shrinking pressure. Class coverage (>=1 per class) is always
        preserved via `get_protected_instances`.
        """
        initial_fitness = self.fitness
        current = {k: getattr(self, k) for k in
                   ("fitness", "val_acc", "val_auc", "test_acc", "test_auc",
                    "reduction", "ir")}

        actions = []
        for _ in range(attempts):
            protected = self.get_protected_instances(y_train)
            active = np.where(self.genes == 1)[0]
            removable = np.array([i for i in active if i not in protected])
            inactive = np.where(self.genes == 0)[0]

            if len(removable) > 0 and np.random.rand() < p_remove:
                idx = np.random.choice(removable)
                action = "remove"
            elif len(inactive) > 0:
                idx = np.random.choice(inactive)
                action = "add"
            else:
                continue

            self.genes[idx] = 1 - self.genes[idx]
            self.evaluate(classifier, X_train, y_train, X_val, y_val, None, None, alpha)

            if self.fitness > current["fitness"]:
                # keep; refresh test metrics without re-fitting
                self.evaluate(classifier, X_train, y_train, None, None,
                              X_test, y_test, alpha, trained=True)
                for k in current:
                    current[k] = getattr(self, k)
                self.compute_ir(y_train)
                actions.append(action)
            else:
                self.genes[idx] = 1 - self.genes[idx]
                for k, v in current.items():
                    setattr(self, k, v)
                self.compute_ir(y_train)

        adds = actions.count("add")
        removes = actions.count("remove")
        delta = current["fitness"] - initial_fitness
        return [adds, removes], delta

    # -- per-class diagnostics (for the paper's analysis) --------------------
    def prototypes_per_class(self, y_train):
        """Return {class_label: n_selected_prototypes} for this chromosome."""
        sel = np.where(self.genes == 1)[0]
        y_sub = y_train[sel]
        classes, counts = np.unique(y_sub, return_counts=True)
        return {int(c): int(n) for c, n in zip(classes, counts)}
