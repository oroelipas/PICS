"""
SSMA_PR: Steady-State Memetic Algorithm for automatic *prototype reduction*
with TabPFN-2.5, for the "Evolutionary Dataset Distillation" paper.

Difference vs. the original `SSMA_TabPFN`
-----------------------------------------
The original search is organised around a DESCENDING list of fixed *total*
target sizes (`sizes_we_want_to_reduce_to_in_dataset` = max, 250, 180, ... ,
C*2^i), force-reducing the population to each next total size, and the results
are consumed per fixed budget K = i*C. Combined with the n_classes-floored
reduction reward, this pins solutions to ~1 prototype/class.

SSMA_PR removes the size scaffold entirely:
  * a SINGLE evolutionary loop, no external target sizes, no force-reduce;
  * the continuous PR reduction term (see Chromosome_PR) is the only size
    pressure, so the algorithm discovers how many prototypes EACH class needs
    from the accuracy--reduction trade-off (alpha);
  * `best_solution` = the single max-fitness chromosome found = THE reduced
    prototype set (variable, auto per-class counts);
  * `best_chromosomes_curve` (non-dominated archive over size) is still kept,
    so you can still plot the accuracy-vs-reduction curve for the paper.

Everything expensive (TabPFN eval, mutation, class-coverage repair, local
search, checkpoint schema) is inherited from the parent / Chromosome_PR.

NOTE: not executed in this environment (needs CUDA + TabPFN + OpenML data).
Validate on the GPU box before running the full benchmark.
"""

import copy
import logging
import numpy as np

from .SSMA import SSMA_TabPFN
from .Chromosome_PR import Chromosome_PR

logger = logging.getLogger("tfm_cc")


class SSMA_PR(SSMA_TabPFN):
    def __init__(self, dataset_name,
                 pop_size=20, p_cross=0.7, p_mut=0.01,
                 local_search_attempts=10, patience=70,
                 alpha=0.5,
                 steps=1000,
                 init_selection_rate=0.5,
                 init_selection_cap=200,
                 ls_p_remove=0.5,
                 val_size_split=0.2,
                 load_until_step=None):
        # Reuse the parent constructor; the size-scaffold fields are set but unused.
        super().__init__(
            dataset_name=dataset_name,
            pop_size=pop_size, p_cross=p_cross, p_mut=p_mut,
            local_search_attempts=local_search_attempts, patience=patience,
            sizes_we_want_to_reduce_to=[],           # not used by SSMA_PR
            alphas=[alpha],
            val_size_split=val_size_split,
            steps_per_alpha=steps,
            reset_steps_without_improvement=False,
            load_until_step=load_until_step,
        )
        self.alpha = alpha
        self.total_steps = steps
        self.init_selection_rate = init_selection_rate
        self.init_selection_cap = init_selection_cap
        self.ls_p_remove = ls_p_remove
        self.best_solution = None  # single best-fitness chromosome (THE reduced set)

    # ------------------------------------------------------------------ helpers
    def _make_chromosome(self, n_genes, size, genes, y_train):
        return Chromosome_PR(
            n_genes, initial_selection_size=size, genes=genes,
            y_train=y_train, val_size_split=self.val_size_split,
            n_train_pool=n_genes,
        )

    def _update_best_solution(self, candidates):
        for c in candidates:
            if c.fitness <= 0.0:
                continue
            if self.best_solution is None or c.fitness > self.best_solution.fitness:
                self.best_solution = copy.deepcopy(c)

    # ------------------------------------------------------------------ fit
    def fit(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """Single-loop memetic prototype reduction (no size scaffold)."""
        n_genes = X_train.shape[0]
        n_classes = len(np.unique(y_train))
        # Fresh run: SSMA_PR does not resume, so start the archive/histories empty
        # (avoids inheriting a stale base-SSMA checkpoint loaded in __init__).
        self.pareto_front_chromosomes = {}
        # Compatibility name for the variable-size archive described by SSMA_PR.
        self.best_chromosomes_curve = self.pareto_front_chromosomes
        self.fit_histories = {}
        self.best_solution = None
        self.min_size_reached_in_population = np.inf
        self.current_initial_selection_size = min(
            max(int(self.init_selection_rate * n_genes), 2 * n_classes),
            self.init_selection_cap, n_genes,
        )
        alpha = self.alpha
        steps = self.total_steps

        logger.debug(f"[SSMA_PR] {self.dataset_name}: pool={n_genes}, classes={n_classes}, "
                     f"init_size={self.current_initial_selection_size}, alpha={alpha}, steps={steps}")

        # --- init population ---
        population = [
            self._make_chromosome(n_genes, self.current_initial_selection_size, None, y_train)
            for _ in range(self.pop_size)
        ]
        for chrom in population:
            chrom.evaluate(self.classifier, X_train, y_train, X_val, y_val, X_test, y_test, alpha)
        population.sort(key=lambda c: c.fitness, reverse=True)
        self.step = 0
        self.check_new_chromosomes_improve_pareto_front(population)
        self.best_chromosomes_curve = self.pareto_front_chromosomes
        self._update_best_solution(population)

        self.fit_histories[self.current_initial_selection_size] = {
            'step': 0, 'steps_without_improvement': 0, 'population': []}
        current_best_fitness = population[0].fitness
        steps_without_improvement = 0

        # --- main steady-state loop ---
        while self.step < steps and steps_without_improvement < self.patience:
            self.step += 1

            # binary tournament x2
            def tournament():
                a, b = np.random.choice(self.pop_size, 2, replace=False)
                return population[a] if population[a].fitness > population[b].fitness else population[b]
            parent1, parent2 = tournament(), tournament()

            # uniform crossover
            child1_genes = np.copy(parent1.genes)
            child2_genes = np.copy(parent2.genes)
            if np.random.rand() < self.p_cross:
                mask = np.random.rand(n_genes) < 0.5
                child1_genes[mask] = parent2.genes[mask]
                child2_genes[mask] = parent1.genes[mask]
            child1 = self._make_chromosome(n_genes, self.current_initial_selection_size, child1_genes, y_train)
            child2 = self._make_chromosome(n_genes, self.current_initial_selection_size, child2_genes, y_train)

            # mutation (class-coverage repair lives in Chromosome.mutate)
            child1.mutate(self.p_mut, y_train)
            child2.mutate(self.p_mut, y_train)

            child1.evaluate(self.classifier, X_train, y_train, X_val, y_val, X_test, y_test, alpha)
            child2.evaluate(self.classifier, X_train, y_train, X_val, y_val, X_test, y_test, alpha)

            # memetic local search (balanced add/remove)
            for child in (child1, child2):
                if child.fitness > population[-1].fitness or np.random.rand() < 0.0625:
                    child.local_search(X_train, y_train, X_val, y_val, X_test, y_test,
                                       self.classifier, alpha,
                                       attempts=self.local_search_attempts,
                                       p_remove=self.ls_p_remove)

            # steady-state elitist replacement
            population += [child1, child2]
            population.sort(key=lambda c: c.fitness, reverse=True)
            population = population[:self.pop_size]

            self.check_new_chromosomes_improve_pareto_front([child1, child2])
            self.best_chromosomes_curve = self.pareto_front_chromosomes
            self._update_best_solution([child1, child2])

            if population[0].fitness > current_best_fitness:
                current_best_fitness = population[0].fitness
                steps_without_improvement = 0
            else:
                steps_without_improvement += 1

            self.append_step_to_history(population, steps_without_improvement)
            self.save_checkpoint()

            if self.step % self.steps_per_chromosomes_log == 0:
                bs = self.best_solution
                logger.debug(f"[SSMA_PR] step {self.step} | best_fit={bs.fitness:.3f} "
                             f"val_auc={bs.val_auc:.3f} test_auc={bs.test_auc:.3f} "
                             f"size={bs.count_active()} per_class={bs.prototypes_per_class(y_train)}")

        bs = self.best_solution
        logger.debug(f"[SSMA_PR] DONE {self.dataset_name} | best size={bs.count_active()} "
                     f"val_auc={bs.val_auc:.3f} test_auc={bs.test_auc:.3f} "
                     f"per_class={bs.prototypes_per_class(y_train)}")
        self.save_checkpoint()
        return self.fit_histories
