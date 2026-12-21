"""
SSMA-PR selection (self-contained, evaluator-driven).

A dependency-light re-implementation of Oroel's SSMA selection with the
prototype-reduction changes, so it runs on ANY classifier via an `evaluator`
(1-NN here, TabPFN on the GPU box) WITHOUT importing the `tfm_cc`/torch stack.
It is the runnable twin of the drop-in `Chromosome_PR.py` + `SSMA_PR.py`.

What it does differently from the original SSMA (the "smallest-per-class" ask):
  * Fitness reduction term = (N - S) / (N - C): continuous, anchored to the real
    pool size N, NOT floored at n_classes -> per-class counts are free to differ
    (1 from class 0, 2 from class 1, ... as performance demands).
  * No fixed iC budget scaffold: a single memetic loop; size emerges from the
    accuracy-reduction trade-off (alpha).
  * Balanced local search so hard/multi-modal classes can grow extra prototypes.
  * `pick_smallest_within(eps)`: returns the SMALLEST archived set whose eval
    score is within `eps` of the best score found -> "smallest possible unless
    the performance drop is too much".

Class coverage (>=1 instance per class) is always preserved.
"""

from __future__ import annotations
import copy
import logging
import numpy as np

logger = logging.getLogger("tfm_cc")


def budget_select(X, y, evaluator, budget, pop_size=20, steps=200, patience=60,
                  ls_attempts=8, random_state=0):
    """Fixed-budget memetic instance selection (matches Oroel's iC setting).

    Select EXACTLY `budget` instances (>=1 per class, otherwise free per-class
    allocation) that maximise the evaluator score (1-NN val AUC). Size is held
    fixed via size-preserving SWAP operators, so there is no reduction term.
    Returns (X_sel, y_sel, indices).
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, float); y = np.asarray(y)
    N = len(y); classes = np.unique(y); C = len(classes)
    by_class = {c: np.where(y == c)[0] for c in classes}
    if X.ndim != 2 or y.ndim != 1 or len(X) != N or not np.isfinite(X).all():
        raise ValueError("Invalid selection pool.")
    if int(budget) != budget or not C <= budget <= N:
        raise ValueError("budget must lie between class count and pool size.")
    if pop_size < 2 or steps < 0 or ls_attempts < 0 or patience < 1:
        raise ValueError("Invalid memetic search settings.")
    budget = int(budget)
    if budget == N:
        return X.copy(), y.copy(), np.arange(N)

    def make():
        g = np.zeros(N, int)
        for c in classes:
            g[rng.choice(by_class[c])] = 1
        need = budget - int(g.sum())
        if need > 0:
            inact = np.where(g == 0)[0]
            g[rng.choice(inact, size=min(need, len(inact)), replace=False)] = 1
        return g

    def score(g):
        idx = np.where(g == 1)[0]
        if len(np.unique(y[idx])) < C:
            return 0.0
        return evaluator.score(X[idx], y[idx])

    def protected(g):
        prot = set(); act = np.where(g == 1)[0]
        for c in classes:
            ca = act[y[act] == c]
            if len(ca) == 1:
                prot.add(int(ca[0]))
        return prot

    def repair(g):
        act = np.where(g == 1)[0]; present = set(y[act].tolist())
        for c in classes:
            if c not in present:
                g[rng.choice(by_class[c])] = 1
        while g.sum() > budget:
            rem = [i for i in np.where(g == 1)[0] if i not in protected(g)]
            if not rem:
                break
            g[rng.choice(rem)] = 0
        while g.sum() < budget:
            inact = np.where(g == 0)[0]
            if not len(inact):
                break
            g[rng.choice(inact)] = 1
        return g

    def swap(g):
        # A singleton may be replaced by another row of its own class. This
        # keeps the search active even at the minimum one-row-per-class budget.
        inactive = np.flatnonzero(g == 0)
        if not len(inactive):
            return
        incoming = int(rng.choice(inactive))
        prot = protected(g)
        removable = [i for i in np.flatnonzero(g == 1)
                     if i not in prot or y[i] == y[incoming]]
        if removable:
            g[int(rng.choice(removable))] = 0
            g[incoming] = 1

    pop = [make() for _ in range(pop_size)]
    fit = [score(g) for g in pop]
    bi = int(np.argmax(fit)); best = (pop[bi].copy(), fit[bi]); no_imp = 0
    for _ in range(steps):
        if no_imp >= patience:
            break
        def tour():
            a, b = rng.choice(pop_size, 2, replace=False)
            return a if fit[a] > fit[b] else b
        p1, p2 = tour(), tour()
        child = pop[p1].copy(); mask = rng.random(N) < 0.5
        child[mask] = pop[p2][mask]; child = repair(child)
        for _ in range(int(rng.integers(1, 4))):
            swap(child)
        child = repair(child)
        f = score(child)
        for _ in range(ls_attempts):                 # first-improvement swaps
            cand = child.copy(); swap(cand); fc = score(cand)
            if fc > f:
                child, f = cand, fc
        w = int(np.argmin(fit))
        if f > fit[w]:
            pop[w] = child; fit[w] = f
        cb = int(np.argmax(fit))
        if fit[cb] > best[1]:
            best = (pop[cb].copy(), fit[cb]); no_imp = 0
        else:
            no_imp += 1
    idx = np.where(best[0] == 1)[0]
    return X[idx], y[idx], idx


class _Ind:
    __slots__ = ("genes", "score", "reduction", "fitness")

    def __init__(self, genes):
        self.genes = genes
        self.score = 0.0
        self.reduction = 0.0
        self.fitness = -1.0

    def size(self):
        return int(self.genes.sum())


class SSMA_PR_Selector:
    def __init__(self, evaluator, alpha=0.5, pop_size=20, p_cross=0.7, p_mut=0.05,
                 steps=300, patience=80, ls_attempts=8, ls_p_remove=0.5,
                 init_rate=0.5, init_cap=200, init_size=None, max_size=None,
                 random_state=0):
        self.ev = evaluator
        self.alpha = alpha
        self.pop_size = pop_size
        self.p_cross = p_cross
        self.p_mut = p_mut
        self.steps = steps
        self.patience = patience
        self.ls_attempts = ls_attempts
        self.ls_p_remove = ls_p_remove
        self.init_rate = init_rate
        self.init_cap = init_cap
        # init_size (if set) overrides the init_rate/init_cap formula: e.g. C for
        # "1 per class" starts, or 2*C for "2 per class". None = legacy behaviour.
        self.init_size = init_size
        # max_size (if set) hard-caps every individual to <= max_size instances.
        # Bounds the search to the few-shot regime (e.g. max_size=8*C = "<=8 per
        # class on average"), because the (N-S)/(N-C) reduction term makes each
        # add only cost ~(1-alpha)/(N-C) fitness -- ~0.001 on 800-row pools --
        # so without a cap the search drifts to hundreds of instances even with
        # a small alpha. None = no cap (legacy behaviour).
        self.max_size = max_size
        self.rng = np.random.default_rng(random_state)
        self.archive = {}          # size -> _Ind (non-dominated over size)
        self.best_solution = None  # max-fitness _Ind

    # ---- fitness ----------------------------------------------------------
    def _reduction(self, S):
        denom = max(self.N - self.C, 1)
        return float(np.clip((self.N - S) / denom, 0.0, 1.0))

    def _evaluate(self, ind):
        idx = np.where(ind.genes == 1)[0]
        y_sub = self.y[idx]
        if len(np.unique(y_sub)) < self.C or len(idx) < 1:
            ind.score = ind.reduction = 0.0
            ind.fitness = 0.0
            return
        ind.score = self.ev.score(self.X[idx], y_sub)
        ind.reduction = self._reduction(len(idx))
        ind.fitness = self.alpha * ind.score + (1 - self.alpha) * ind.reduction

    # ---- class-coverage helpers ------------------------------------------
    def _protected(self, genes):
        """Indices that are the ONLY selected instance of their class."""
        prot = set()
        active = np.where(genes == 1)[0]
        for c in self.classes:
            cls_active = active[self.y[active] == c]
            if len(cls_active) == 1:
                prot.add(int(cls_active[0]))
        return prot

    def _repair_coverage(self, genes):
        active = np.where(genes == 1)[0]
        present = set(self.y[active].tolist())
        for c in self.classes:
            if c not in present:
                rows = self.by_class[c]
                inactive = rows[genes[rows] == 0]
                pick = inactive if len(inactive) else rows
                genes[self.rng.choice(pick)] = 1
        # Enforce the size cap AFTER coverage: only remove removable (non-
        # protected, i.e. non-singleton-class) instances so we can't drop
        # coverage while shrinking. Excess above max_size is trimmed at random.
        if self.max_size is not None:
            while int(genes.sum()) > int(self.max_size):
                prot = self._protected(genes)
                removable = [g for g in np.where(genes == 1)[0] if g not in prot]
                if not removable:
                    break            # everything is protected -> can't shrink further
                genes[self.rng.choice(removable)] = 0
        return genes

    def _random_ind(self, init_size):
        genes = np.zeros(self.N, dtype=int)
        # one per class
        for c in self.classes:
            genes[self.rng.choice(self.by_class[c])] = 1
        # fill up
        need = init_size - int(genes.sum())
        if need > 0:
            inactive = np.where(genes == 0)[0]
            if len(inactive):
                genes[self.rng.choice(inactive, size=min(need, len(inactive)), replace=False)] = 1
        return _Ind(genes)

    # ---- genetic operators ------------------------------------------------
    def _mutate(self, genes):
        n_mut = int((self.rng.random(self.N) < self.p_mut).sum())
        n_mut = min(n_mut, 10, max(1, int(genes.sum() * 0.5)))
        for _ in range(n_mut):
            can_add = (self.max_size is None) or (int(genes.sum()) < self.max_size)
            # If we can't add (at cap), force remove; else 50/50.
            if can_add and self.rng.random() < 0.5:          # add
                inactive = np.where(genes == 0)[0]
                if len(inactive):
                    genes[self.rng.choice(inactive)] = 1
            else:                                            # remove (coverage-safe)
                prot = self._protected(genes)
                removable = [g for g in np.where(genes == 1)[0] if g not in prot]
                if removable:
                    genes[self.rng.choice(removable)] = 0
        return self._repair_coverage(genes)

    def _local_search(self, ind):
        cur = ind.fitness
        for _ in range(self.ls_attempts):
            prot = self._protected(ind.genes)
            active = np.where(ind.genes == 1)[0]
            removable = np.array([g for g in active if g not in prot])
            inactive = np.where(ind.genes == 0)[0]
            # If at the size cap, only remove; never add.
            at_cap = (self.max_size is not None
                      and int(ind.genes.sum()) >= int(self.max_size))
            if len(removable) and (at_cap or self.rng.random() < self.ls_p_remove):
                idx = self.rng.choice(removable)
            elif (not at_cap) and len(inactive):
                idx = self.rng.choice(inactive)
            else:
                continue
            ind.genes[idx] ^= 1
            old = (ind.score, ind.reduction, ind.fitness)
            self._evaluate(ind)
            if ind.fitness > cur:
                cur = ind.fitness
            else:
                ind.genes[idx] ^= 1
                ind.score, ind.reduction, ind.fitness = old

    # ---- archive ----------------------------------------------------------
    def _update_archive(self, inds):
        for ind in inds:
            if ind.fitness <= 0:
                continue
            s = ind.size()
            bigger_worse = [z for z, c in self.archive.items() if z >= s and c.score < ind.score]
            smaller_better = [z for z, c in self.archive.items() if z <= s and c.score > ind.score]
            if bigger_worse or not smaller_better:
                for z in bigger_worse:
                    del self.archive[z]
                self.archive[s] = copy.deepcopy(ind)
        if self.best_solution is None or (inds and max(i.fitness for i in inds) > self.best_solution.fitness):
            cand = max(inds, key=lambda i: i.fitness)
            if self.best_solution is None or cand.fitness > self.best_solution.fitness:
                self.best_solution = copy.deepcopy(cand)

    # ---- public -----------------------------------------------------------
    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        self.N = len(y)
        self.classes = np.unique(self.y)
        self.C = len(self.classes)
        self.by_class = {c: np.where(self.y == c)[0] for c in self.classes}
        if self.init_size is not None:
            init_size = min(max(int(self.init_size), self.C), self.N)
        else:
            init_size = min(max(int(self.init_rate * self.N), 2 * self.C),
                            self.init_cap, self.N)
        # A max_size cap always bounds the init as well.
        if self.max_size is not None:
            init_size = min(init_size, int(self.max_size))

        pop = [self._random_ind(init_size) for _ in range(self.pop_size)]
        for ind in pop:
            self._evaluate(ind)
        pop.sort(key=lambda i: i.fitness, reverse=True)
        self._update_archive(pop)

        best_fit = pop[0].fitness
        no_improve = 0
        for _ in range(self.steps):
            if no_improve >= self.patience:
                break

            def tourn():
                a, b = self.rng.choice(self.pop_size, 2, replace=False)
                return pop[a] if pop[a].fitness > pop[b].fitness else pop[b]

            p1, p2 = tourn(), tourn()
            g1, g2 = p1.genes.copy(), p2.genes.copy()
            if self.rng.random() < self.p_cross:
                mask = self.rng.random(self.N) < 0.5
                g1[mask], g2[mask] = p2.genes[mask], p1.genes[mask]
            c1 = _Ind(self._repair_coverage(self._mutate(g1)))
            c2 = _Ind(self._repair_coverage(self._mutate(g2)))
            self._evaluate(c1); self._evaluate(c2)
            for child in (c1, c2):
                if child.fitness > pop[-1].fitness or self.rng.random() < 0.0625:
                    self._local_search(child)

            pop += [c1, c2]
            pop.sort(key=lambda i: i.fitness, reverse=True)
            pop = pop[:self.pop_size]
            self._update_archive([c1, c2])

            if pop[0].fitness > best_fit:
                best_fit = pop[0].fitness
                no_improve = 0
            else:
                no_improve += 1
        return self

    def prototypes(self, ind=None):
        ind = ind or self.best_solution
        idx = np.where(ind.genes == 1)[0]
        return self.X[idx], self.y[idx]

    def per_class_counts(self, ind=None):
        _, yp = self.prototypes(ind)
        cs, ns = np.unique(yp, return_counts=True)
        return {int(c): int(n) for c, n in zip(cs, ns)}

    def pick_smallest_within(self, eps=0.01):
        """Smallest archived set whose score >= best_score - eps.

        Directly implements: 'choose the smallest possible; reduction won't be as
        high, but sometimes the performance drop is too much'.
        """
        if not self.archive:
            return self.best_solution
        best_score = max(c.score for c in self.archive.values())
        ok = [(z, c) for z, c in self.archive.items() if c.score >= best_score - eps]
        z, ind = min(ok, key=lambda t: t[0])
        return ind
