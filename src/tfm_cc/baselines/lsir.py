"""
LSIR — baseline Local Search for Instance Reduction.

Faithful Python port of the author's reference Java **`LSPGGenerator.reduceSet()`**
(I. Triguero & F. Neri, KEEL, Oct 2019) — the baseline local search of the paper
"A Local Search with a Surrogate Assisted Option for Instance Reduction". This
module implements ONLY that local search (LSPG's `reduceSet` loop), NOT the
surrogate / least-squares option.

Design (mirrors reference_sflsde.py from the same project): the search is
**evaluator-driven** — an objective callable is injected, so the identical code
runs with a 1-NN proxy locally and a foundation-model scorer on the cluster.

Objective convention
--------------------
The Java **maximises accuracy** and accepts a move on `newFitness >= fitness`
(ties accepted). This port defaults to the exact dual: `f(x)` is a **COST to
MINIMISE** and a move is accepted on `f(x_t) <= f(x)` (ties accepted). Pass a cost
such as the misclassification rate `1 - accuracy` (see `make_1nn_cost`). Set
`maximize=True` to pass an accuracy-style fitness directly (negated internally);
`best_f` is always returned in the caller's original convention.

Faithfulness to `LSPGGenerator.reduceSet()`
-------------------------------------------
  * 1-D vector: the reduced set RS (i x m) is flattened to x of length n = i*m
    and swept coordinate by coordinate in fixed order (Java "version 1").
  * Move operator: first try `x_i - rho`; on rejection retry `x_i + rho/2`
    (or `x_i - rho/2` in `reflection` mode, matching the Java `Reflection` flag);
    accept on `<=` (ties), move x immediately (greedy); restore x_i if both fail.
  * rho decay (THE key faithfulness point): halve rho when
    `good_moves == 0` OR `same_fitness > plateau_patience` (Java default 10),
    resetting `same_fitness` on decay. `same_fitness` counts consecutive sweeps
    whose start-fitness equals end-fitness — a plateau tolerance that lets the
    search drift across a flat region for ~11 sweeps before shrinking the step,
    instead of stalling immediately or never shrinking at all.
  * Boundary handling has three modes (`CheckBoundaries`): `cap` (clamp),
    `toroidal` (single wrap into the box), `reflection` (bounce off the wall,
    which also flips the retry to `x_i - rho/2`). rho is assumed < box width
    (paper: rho in [0, 0.4] on a [0,1] box), so a single wrap suffices.
  * Eval accounting: the base fitness is recomputed (and counted) at the top of
    every sweep; the budget `max_evals` is checked only at sweep granularity, so
    a run may overshoot by up to one sweep — exactly as the Java `totalEval` loop.
  * Early stop at the optimum: Java breaks on `fitness == 100`; pass `optimal`
    (in the caller's convention) to reproduce it (e.g. `optimal=0.0` for a
    misclassification cost, or `optimal=100` with `maximize=True` for accuracy%).

NOT ported (out of the baseline-search scope, the caller's responsibility):
random initialisation + per-class coverage of x0; `formatear` nominal/integer
snapping before scoring/return (a no-op on continuous [0,1] data). x0 is assumed
to already lie in the box, as the Java assumes a valid initial solution.
"""

from __future__ import annotations
import logging
import numpy as np

from tfm_cc.optimizers.contracts import SyntheticContextResult

logger = logging.getLogger("tfm_cc")

_MODES = ("cap", "toroidal", "reflection")


class LSIR:
    """Baseline Local Search for Instance Reduction (Java `LSPGGenerator`).

    Parameters
    ----------
    rho : float
        Exploratory radius / initial step size (paper range [0, 0.4]).
    rho_min : float
        Stop when rho <= rho_min (Java loops while `rho > 0.0001`).
    max_evals : int
        Objective-evaluation budget, checked at sweep granularity (Java
        `totalEval < MaxEval`; the KEEL recipe is `MaxEval = 5000 * i * m`).
        The counter includes the per-sweep base re-evaluation.
    bounds : (low, high) or (lo_vec, hi_vec)
        The box the coordinates live in (paper default [0.0, 1.0]).
    mode : {'toroidal', 'cap', 'reflection'}
        Out-of-box handling, matching Java `CheckBoundaries`. `cap` clamps;
        `toroidal` wraps once into the box; `reflection` bounces (x_i-rho below
        low -> current+rho; above high -> current-rho/2) and flips the retry
        step to `-rho/2`. Default 'toroidal' (the paper's Algorithm 1 handling).
    maximize : bool
        If True, `f` is an accuracy-style fitness (higher better), negated
        internally so the `<=` acceptance reproduces the Java `>=` on accuracy.
        Default False (f is a cost to minimise).
    optimal : float or None
        Caller-convention objective value at which to stop early (Java
        `fitness == 100`). None disables the early stop.
    plateau_patience : int
        Halve rho once `same_fitness` exceeds this many consecutive flat sweeps
        (Java literal: `sameFitness > 10`). Default 10.
    random_state : int or None
        Kept for API symmetry; the baseline search is deterministic given x0.
    """

    def __init__(self,
                 rho=0.1,
                 rho_min=1e-4,
                 max_evals=10000,
                 bounds=(0.0, 1.0),
                 mode="toroidal",
                 maximize=False,
                 optimal=None,
                 plateau_patience=10,
                 random_state=None):
        self.rho = float(rho)
        self.rho_min = float(rho_min)
        if not np.isfinite(self.rho) or self.rho <= 0:
            raise ValueError("rho must be finite and positive")
        if not np.isfinite(self.rho_min) or self.rho_min < 0:
            raise ValueError("rho_min must be finite and non-negative")
        self.max_evals = int(max_evals)
        if self.max_evals < 1:
            raise ValueError("max_evals must be >= 1")
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        self.mode = mode
        lo, hi = bounds
        self.lo = np.asarray(lo, dtype=float)
        self.hi = np.asarray(hi, dtype=float)
        if not (np.all(np.isfinite(self.lo)) and np.all(np.isfinite(self.hi))
                and np.all(self.lo < self.hi)):
            raise ValueError("bounds must be finite with low < high elementwise")
        self.maximize = bool(maximize)
        self.optimal = None if optimal is None else float(optimal)
        self.plateau_patience = int(plateau_patience)
        self.rng = np.random.default_rng(random_state)

    # ---- boundary handling (Java CheckBoundaries) --------------------------
    def _boundary(self, new, cur, lo, hi, rho):
        """Return `new` brought back into [lo, hi] for one coordinate, per mode.

        Mirrors Java `CheckBoundaries(newValue, currentValue)`:
          * cap:        clamp to [lo, hi].
          * toroidal:   single wrap (new-range if > hi, new+range if < lo);
                        rho < range guarantees one wrap lands inside the box.
          * reflection: new < lo -> cur + rho ; new > hi -> cur - rho/2
                        (may leave the box; Java does not re-clamp).
        """
        rng = hi - lo
        if self.mode == "cap":
            if new > hi:
                new = hi
            elif new < lo:
                new = lo
        elif self.mode == "toroidal":
            if new > hi:
                new = new - rng
            elif new < lo:
                new = new + rng
        else:  # reflection
            if new < lo:
                new = cur + rho
            elif new > hi:
                new = cur - rho / 2.0
        return new

    # ---- main (Java reduceSet) ---------------------------------------------
    def run(self, x0, f, *, on_sweep=None):
        """Run the baseline local search on the flattened RS vector.

        Parameters
        ----------
        x0 : (n,) initial flattened reduced set (i*m); assumed within the box.
        f  : callable(x_flat (n,)) -> float. A COST to minimise by default;
             an accuracy-style fitness to maximise when maximize=True.

        Returns
        -------
        best_x (n,), best_f (float, caller's ORIGINAL convention), n_evals (int)
        """
        x = np.asarray(x0, dtype=float).copy()
        if x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a non-empty finite one-dimensional array")
        n = x.shape[0]
        try:
            lo = np.broadcast_to(self.lo, (n,)).astype(float)
            hi = np.broadcast_to(self.hi, (n,)).astype(float)
        except ValueError as error:
            raise ValueError("bounds must be scalar or match the flattened vector") from error

        def cost(v):
            val = float(f(v))
            if not np.isfinite(val):
                raise ValueError("objective must return a finite scalar")
            return -val if self.maximize else val

        n_evals = 0

        def eval_cost(v):
            nonlocal n_evals
            n_evals += 1
            return cost(v)

        def hit_optimum(c):
            # c is internal cost; self.optimal is caller-convention
            if self.optimal is None:
                return False
            caller = -c if self.maximize else c
            return caller >= self.optimal if self.maximize else caller <= self.optimal

        rho = self.rho
        same_fitness = 0
        fx = None
        n_sweeps = 0

        # Budget checked only at sweep top (Java `while totalEval < MaxEval`).
        while n_evals < self.max_evals and rho > self.rho_min:
            if on_sweep is not None:
                on_sweep(n_sweeps)
            n_sweeps += 1
            fx = eval_cost(x)            # base recompute each sweep (counted)
            start_fx = fx
            if hit_optimum(fx):          # Java: fitness == 100 -> break
                break

            good_moves = 0
            for i in range(n):
                # Strict budget: break mid-sweep once max_evals is hit. The Java
                # checks only at sweep top, but a sweep costs n = K*D evals, which
                # at high dimensionality (e.g. Bioresponse D=1776 -> ~3.5k evals/
                # sweep) blows past max_evals by many x and, with a TabPFN-in-loop
                # evaluator, effectively hangs. This bound never triggers at low D
                # (a whole sweep stays under budget), so low-D behaviour is unchanged.
                if n_evals >= self.max_evals:
                    break
                cur = x[i]
                # first try: x_i - rho
                x[i] = self._boundary(cur - rho, cur, lo[i], hi[i], rho)
                ft = eval_cost(x)
                if ft <= fx:             # accept on <= (Java >= on accuracy); ties ok
                    fx = ft              # greedy: keep the move, x already updated
                    good_moves += 1
                else:
                    if n_evals >= self.max_evals:
                        x[i] = cur
                        break
                    # retry: -rho/2 in reflection mode, else +rho/2
                    retry = cur - rho / 2.0 if self.mode == "reflection" else cur + rho / 2.0
                    x[i] = self._boundary(retry, cur, lo[i], hi[i], rho)
                    ft = eval_cost(x)
                    if ft <= fx:
                        fx = ft
                        good_moves += 1
                    else:
                        x[i] = cur       # restore (Java setInput(currentValue))

            if fx == start_fx:           # whole sweep made no net change
                same_fitness += 1
            # rho decay: no accepted move at all, OR a long flat plateau.
            if good_moves == 0 or same_fitness > self.plateau_patience:
                same_fitness = 0
                rho = rho / 2.0

        if fx is None:                   # loop never ran (rho <= rho_min at start)
            fx = eval_cost(x)

        best_f = -fx if self.maximize else fx
        self.n_sweeps_ = n_sweeps
        self.final_rho_ = rho
        return x, float(best_f), n_evals


def make_1nn_cost(X_train, y_train, labels, shape):
    """Build a cost `f(x_flat) -> float` = 1-NN misclassification rate on TR.

    Reshapes x_flat -> RS of `shape` (i, m), labels the i rows with the FIXED
    `labels` (i,), classifies every (X_train, y_train) instance by its nearest
    neighbour in RS (euclidean), and returns the misclassification rate — a COST
    (lower is better), matching Algorithm 1 / the Java `1 - accuracy` dual. For
    the Java's `maximize` accuracy convention, pass `1 - cost` (or your own
    accuracy evaluator) with `LSIR(maximize=True)` instead.

    Pure-numpy by default; sklearn's NearestNeighbors is used ONLY if available,
    with the import guarded so `lsir.py` imports without sklearn.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    labels = np.asarray(labels)
    shape = tuple(shape)
    assert labels.ndim == 1, "labels must be 1-D (i,); a (i,1) array broadcasts wrongly"
    assert shape[0] == labels.shape[0], "labels must match RS rows (i,)"
    # NOTE: X_train / RS are assumed to live in the scaled [low, high] box (the
    # paper's setting). With extreme unscaled magnitudes the squared-distance
    # accumulation below can overflow to inf and mis-pick the nearest neighbour.

    try:
        from sklearn.neighbors import NearestNeighbors  # guarded: optional
    except ImportError:
        NearestNeighbors = None

    def cost(x_flat):
        RS = np.asarray(x_flat, dtype=float).reshape(shape)
        if NearestNeighbors is not None:
            nn = NearestNeighbors(n_neighbors=1).fit(RS)
            idx = nn.kneighbors(X_train, return_distance=False).ravel()
        else:
            d2 = ((X_train[:, None, :] - RS[None, :, :]) ** 2).sum(axis=2)
            idx = np.argmin(d2, axis=1)
        return float(np.mean(labels[idx] != y_train))

    return cost


class LSIRContextGenerator:
    """Expose LSIR through the canonical synthetic-context generator contract."""

    def __init__(
        self,
        *,
        rho=0.1,
        rho_min=1e-4,
        max_evaluations=10_000,
        bounds=(0.0, 1.0),
        mode="cap",
        plateau_patience=10,
        random_state=None,
    ):
        self.rho = rho
        self.rho_min = rho_min
        self.max_evaluations = max_evaluations
        self.bounds = bounds
        self.mode = mode
        self.plateau_patience = plateau_patience
        self.random_state = random_state

    def generate(
        self,
        X_initial,
        y_context,
        X_pool,
        y_pool,
        objective,
        *,
        on_generation=None,
    ):
        X_initial = np.asarray(X_initial, dtype=float)
        y_context = np.asarray(y_context)
        X_pool = np.asarray(X_pool, dtype=float)
        y_pool = np.asarray(y_pool)
        if X_initial.ndim != 2 or X_pool.ndim != 2:
            raise ValueError("X_initial and X_pool must be two-dimensional")
        if y_context.ndim != 1 or y_pool.ndim != 1:
            raise ValueError("labels must be one-dimensional")
        if len(X_initial) != len(y_context) or len(X_pool) != len(y_pool):
            raise ValueError("feature matrices must match their labels")
        if X_initial.shape[1] != X_pool.shape[1]:
            raise ValueError("initial context and pool must have equal feature counts")

        low = np.broadcast_to(np.asarray(self.bounds[0], dtype=float), (X_initial.shape[1],))
        high = np.broadcast_to(np.asarray(self.bounds[1], dtype=float), (X_initial.shape[1],))
        optimizer = LSIR(
            rho=self.rho,
            rho_min=self.rho_min,
            max_evals=self.max_evaluations,
            bounds=(np.tile(low, len(X_initial)), np.tile(high, len(X_initial))),
            mode=self.mode,
            maximize=True,
            plateau_patience=self.plateau_patience,
            random_state=self.random_state,
        )
        def score(flattened):
            return objective.score(flattened.reshape(X_initial.shape), y_context.copy())

        best, fitness, n_evaluations = optimizer.run(
            X_initial.ravel(), score, on_sweep=on_generation
        )
        return SyntheticContextResult(
            X_context=best.reshape(X_initial.shape),
            y_context=y_context,
            fitness=fitness,
            n_evaluations=n_evaluations,
            n_generations=getattr(optimizer, "n_sweeps_", 0),
            metadata={
                "algorithm": self.__class__.__name__,
                "rho": self.rho,
                "final_rho": getattr(optimizer, "final_rho_", None),
                "random_state": self.random_state,
            },
        )
