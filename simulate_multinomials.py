"""Monte Carlo sampling from the per-(year, month) Baseline multinomials.

For each (year, month) there is a vector `nu_year_month` (number of trials
per multinomial, one per user/row) and a matrix `pi_Baseline_year_month`
(row = a multinomial's category probabilities). Sampling is fully vectorized
via numpy's Generator.multinomial, which broadcasts an array of `n` against
a matrix of `pvals` and draws every row for every replicate in one C call
(no Python-level loop over rows or replicates).
"""

import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import igraph as ig
import leidenalg as la
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity
BASE = Path("results/Multinomial Parameters")
PROB = BASE / "Probabilities"

VIEWING_DIR = BASE / "Viewing Activities"
ACCURACY_PROMPT_DIR = PROB / "Accuracy_Prompts"
BASELINE_DIR = PROB / "Baseline"
CHRONOLOGICAL_DIR = PROB / "Chronological"
COMBINED_DIR = PROB / "Combined_a2_g2"
PREBUNKING_DIR = PROB / "Prebunking"
ALPHA_DIV5_DIR = PROB / "alpha_div5"
ALPHA_DIV2_DIR = PROB / "alpha_div2"
ALPHA_MUL5_DIR = PROB / "alpha_mul5"
ALPHA_MUL2_DIR = PROB / "alpha_mul2"
BETA_DIV5_DIR = PROB / "beta_div5"
BETA_DIV2_DIR = PROB / "beta_div2"
BETA_MUL5_DIR = PROB / "beta_mul5"
BETA_MUL2_DIR = PROB / "beta_mul2"
GAMMA_DIV5_DIR = PROB / "gamma_div5"
GAMMA_DIV2_DIR = PROB / "gamma_div2"
GAMMA_MUL5_DIR = PROB / "gamma_mul5"
GAMMA_MUL2_DIR = PROB / "gamma_mul2"
DELTA_DIV5_DIR = PROB / "delta_div5"
DELTA_DIV2_DIR = PROB / "delta_div2"
DELTA_MUL5_DIR = PROB / "delta_mul5"
DELTA_MUL2_DIR = PROB / "delta_mul2"
N = 10  # Monte Carlo replicates per (year, month)

_NU_RE = re.compile(r"nu_(\d+)_(\d+)\.npy")


def year_months(nu_dir=VIEWING_DIR): 
    """(year, month) pairs available in the Viewing Activities folder, sorted."""
    pairs = (tuple(map(int, _NU_RE.match(f.name).groups())) for f in nu_dir.glob("nu_*.npy"))
    return sorted(pairs)


def simulate_condition(N=N, seed=None, rng=None, nu_dir=VIEWING_DIR, pi_dir=BASELINE_DIR):
    """Yield (year, month, samples) for every (year, month) pair.

    samples has shape (N, R, K + 1): R = len(nu_year_month) multinomials,
    K = pi_year_month.shape[1] tracked categories plus one appended
    "leftover" category (see note below). Each nu[r] trials are split
    across the K + 1 categories according to pi_full[r].

    `seed` controls the stochasticity of the sampling (ignored if an
    explicit `rng` is passed in).
    """
    rng = rng or np.random.default_rng(seed)
    condition = pi_dir.name

    for year, month in year_months():
        nu = np.load(nu_dir / f"nu_{year}_{month}.npy")
        pi = np.load(pi_dir / f"pi_{condition}_{year}_{month}.npy")

        print(f"{year}-{month:02d}: nu.shape = {nu.shape}, pi.shape = {pi.shape}")

        # pi rows do not sum to 1 (config.json: "pi stored at c=1 only; mix rows
        # at sampling time") — each row only covers a fraction of probability
        # mass. numpy's multinomial would otherwise silently inflate the last
        # column to absorb the missing mass, so we append it as an explicit
        # extra "leftover" category instead.
        remainder = np.clip(1.0 - pi.sum(axis=1, keepdims=True), 0.0, None)
        pi_full = np.concatenate([pi, remainder], axis=1)

        samples = rng.multinomial(nu, pi_full, size=(N, nu.shape[0])).astype(np.int32)

        yield year, month, samples


def mean_row_sum(R, threshold=None, seed=None):#, seed=None):
    """Average, over rows u, of the row sum sum_l R[u, l].

    R must already have the remainder column removed. `threshold` and `seed` are accepted
    for interface uniformity with the other statistics but unused: this
    statistic has no stochastic step of its own.
    """
    return float(R.sum(axis=1).mean())


def mean_normalized_ipr(R, threshold=None, seed=None):
    """Average, over rows u, of a normalized inverse participation ratio.

    For each row u, x_{u,l} = R[u, l] / sum_l R[u, l] is that row's own
    distribution over the K categories, and
        1 / (K * sum_l x_{u,l}**2)
    is its normalized inverse participation ratio (1 when the row is spread
    evenly over all K categories, 1/K when concentrated on a single one).
    Rows with an all-zero row sum (0/0) contribute 0 to the average.

    R must already have the remainder column removed.
    """
    n_rows, n_cols = R.shape
    row_sums = R.sum(axis=1)
    nonzero = row_sums > 0

    shares = np.zeros_like(R, dtype=float)
    shares[nonzero] = R[nonzero] / row_sums[nonzero, None]

    ipr = (shares**2).sum(axis=1)
    normalized = np.zeros(n_rows, dtype=float)
    has_ipr = ipr > 0
    normalized[has_ipr] = 1.0 / (n_cols * ipr[has_ipr])

    return float(normalized.mean())


def compute_modularity_final(matrix, threshold=None, seed=None, triu_indices=None):
    """
    Compute modularity from a user × leader matrix.
    Used for both single and batch analyses.

    `triu_indices`, if given, is the (rows, cols) pair from
    np.triu_indices(num_leaders, k=1) computed by the caller -- num_leaders
    only depends on matrix.shape[1], so callers that run this many times
    for the same shape (e.g. per Monte Carlo replicate) can compute it once
    and skip the (cheap but repeated) recomputation.

    Returns: modularity (float), or nan if the graph has no edges.
    """
    leader_matrix = matrix.T
    similarity_matrix = cosine_similarity(leader_matrix)
    np.fill_diagonal(similarity_matrix, 0)

    num_leaders = similarity_matrix.shape[0]
    rows, cols = np.triu_indices(num_leaders, k=1) if triu_indices is None else triu_indices
    similarities = similarity_matrix[rows, cols]
    
    # Threshold handling
    if threshold is None:
        threshold = 0.0
    else:
        threshold = np.percentile(similarities, threshold)
               
    
    # Build the graph
    mask = similarities > threshold
    edges_list = list(zip(rows[mask].astype(int), cols[mask].astype(int)))
    weights = similarities[mask]

    G = ig.Graph(n=num_leaders)
    G.add_edges(edges_list)
    G.es['weight'] = weights.tolist()

    if G.vcount() > 0 and G.ecount() > 0:
        random.seed(seed)
        ig.set_random_number_generator(random)
        partition = G.community_leiden(
            weights='weight',
            objective_function='modularity',
            n_iterations=-1
        )
        return float(partition.modularity)#, G.ecount(), len(partition)
    
    return float(np.nan)#, 0, 0


def bipartite_modularity(R, seed=None):
    """Modularity of the weighted bipartite graph underlying R.

    Rows u and columns l are the two node classes, with an edge of weight
    R[u, l] wherever R[u, l] > 0. Communities are detected with the Leiden
    algorithm (leidenalg.ModularityVertexPartition) and the resulting
    modularity score Q is returned.

    R must already have the remainder column removed.
    """
    n_rows, n_cols = R.shape
    rows, cols = np.nonzero(R)
    if rows.size == 0:
        return 0.0

    weights = R[rows, cols].astype(float).tolist()
    edges = list(zip(rows.tolist(), (cols + n_rows).tolist()))

    graph = ig.Graph(n=n_rows + n_cols, edges=edges)
    graph.es["weight"] = weights

    partition = la.find_partition(
        graph, la.ModularityVertexPartition, weights="weight", seed=seed
    )
    return float(partition.modularity)



STATISTICS = {
    "mean_row_sum": mean_row_sum,
    "mean_normalized_ipr": mean_normalized_ipr,
    #"bipartite_modularity": bipartite_modularity,
    "modularity": compute_modularity_final,
}


def compute_condition_statistics(
    N=N, seed=None, leiden_seed=None, nu_dir=VIEWING_DIR, pi_dir=BASELINE_DIR, statistics=None
):
    """Yield (year, month, stats) for every (year, month) pair.

    stats maps each statistic name to a length-N array, one value per Monte
    Carlo replicate. Replicates are drawn and reduced to their statistics
    one at a time, so at most a single (R, K) sample matrix is ever held in
    memory regardless of N — this is what lets N be pushed to 1000+ without
    materializing an (N, R, K) tensor.
    """
    statistics = STATISTICS if statistics is None else statistics
    rng = np.random.default_rng(seed)
    condition = pi_dir.name

    for year, month in year_months():
        nu = np.load(nu_dir / f"nu_{year}_{month}.npy")
        pi = np.load(pi_dir / f"pi_{condition}_{year}_{month}.npy")

        print(f"{year}-{month:02d}: nu.shape = {nu.shape}, pi.shape = {pi.shape}")

        remainder = np.clip(1.0 - pi.sum(axis=1, keepdims=True), 0.0, None)
        pi_full = np.concatenate([pi, remainder], axis=1)

        results = {name: np.empty(N, dtype=float) for name in statistics}
        for i in range(N):
            sample = rng.multinomial(nu, pi_full)  # one (R, K + 1) replicate
            R_mat = sample[:, :-1]  # drop the remainder column
            # Leiden's own community-detection randomness is seeded here too,
            # so the whole run (sampling + statistics) is reproducible from `seed`.
            stat_seed = leiden_seed if leiden_seed is not None else int(rng.integers(0, 2**32 - 1))
            for name, fn in statistics.items():
                results[name][i] = fn(R_mat, seed=stat_seed)

        yield year, month, results


def compute_condition_statistics_coverage(
    N=N, seed=None, leiden_seed=None, c=1.0, nu_dir=VIEWING_DIR, pi_dir=BASELINE_DIR, statistics=None
):
    """Like compute_condition_statistics, but with a coverage parameter `c`.

    `c` mixes, row by row and independently for every replicate, between
    pi_dir's own pi and the Baseline pi:
      - c = 0: every row is sampled with the Baseline pi, as if pi_dir were
        BASELINE_DIR (pi_dir's own probabilities are ignored).
      - c = 1: every row is sampled with pi_dir's own pi — identical to
        compute_condition_statistics.
      - 0 < c < 1: for each replicate, an independently drawn c-fraction of
        rows (users) is sampled with pi_dir's pi, and the remaining 1 - c
        with the Baseline pi — modeling partial rollout/coverage of the
        condition across the user population.

    Has no effect (behaves like c = 1) when pi_dir == BASELINE_DIR, since
    there is then no separate baseline to mix in.
    """
    statistics = STATISTICS if statistics is None else statistics
    rng = np.random.default_rng(seed)
    condition = pi_dir.name
    mixing = pi_dir != BASELINE_DIR

    for year, month in year_months():
        nu = np.load(nu_dir / f"nu_{year}_{month}.npy")
        pi_condition = np.load(pi_dir / f"pi_{condition}_{year}_{month}.npy")

        print(f"{c} | {year}-{month:02d}: nu.shape = {nu.shape}, pi.shape = {pi_condition.shape}")

        remainder = np.clip(1.0 - pi_condition.sum(axis=1, keepdims=True), 0.0, None)
        pi_full_condition = np.concatenate([pi_condition, remainder], axis=1)

        if mixing:
            pi_baseline = np.load(BASELINE_DIR / f"pi_Baseline_{year}_{month}.npy")
            remainder_baseline = np.clip(1.0 - pi_baseline.sum(axis=1, keepdims=True), 0.0, None)
            pi_full_baseline = np.concatenate([pi_baseline, remainder_baseline], axis=1)
            n_rows = nu.shape[0]
            n_condition_rows = int(round(c * n_rows))

        results = {name: np.empty(N, dtype=float) for name in statistics}
        for i in range(N):
            if mixing:
                condition_rows = rng.choice(n_rows, size=n_condition_rows, replace=False)
                mask = np.zeros(n_rows, dtype=bool)
                mask[condition_rows] = True
                pi_full = np.where(mask[:, None], pi_full_condition, pi_full_baseline)
            else:
                pi_full = pi_full_condition

            sample = rng.multinomial(nu, pi_full)  # one (R, K + 1) replicate
            R_mat = sample[:, :-1]  # drop the remainder column
            stat_seed = leiden_seed if leiden_seed is not None else int(rng.integers(0, 2**32 - 1))
            for name, fn in statistics.items():
                results[name][i] = fn(R_mat, seed=stat_seed)

        yield year, month, results


# --- Parallel version of compute_condition_statistics_coverage -------------
#
# Per-replicate work (multinomial draw + statistics, including the
# expensive Leiden modularity clustering) is independent across
# replicates, so it is farmed out to a process pool instead of run one
# replicate at a time. The per-(year, month) arrays (nu, the two pi_full
# matrices, the precomputed triu indices) are sent to each worker once via
# the pool initializer, not once per replicate -- otherwise the IPC cost of
# re-pickling multi-MB arrays for every one of N replicates would swamp any
# gain from parallelizing.
_coverage_worker_state = {}


def _init_coverage_worker(nu, pi_full_condition, pi_full_baseline, mixing, n_condition_rows, statistics, triu_indices, leiden_seed):
    _coverage_worker_state.update(
        nu=nu,
        pi_full_condition=pi_full_condition,
        pi_full_baseline=pi_full_baseline,
        mixing=mixing,
        n_condition_rows=n_condition_rows,
        statistics=statistics,
        triu_indices=triu_indices,
        leiden_seed=leiden_seed,
    )


def _run_coverage_replicate(seed):
    state = _coverage_worker_state
    rng = np.random.default_rng(seed)
    nu = state["nu"]

    if state["mixing"]:
        n_rows = nu.shape[0]
        condition_rows = rng.choice(n_rows, size=state["n_condition_rows"], replace=False)
        mask = np.zeros(n_rows, dtype=bool)
        mask[condition_rows] = True
        pi_full = np.where(mask[:, None], state["pi_full_condition"], state["pi_full_baseline"])
    else:
        pi_full = state["pi_full_condition"]

    sample = rng.multinomial(nu, pi_full)  # one (R, K + 1) replicate
    R_mat = sample[:, :-1]  # drop the remainder column
    leiden_seed = state["leiden_seed"]
    stat_seed = leiden_seed if leiden_seed is not None else int(rng.integers(0, 2**32 - 1))

    out = {}
    for name, fn in state["statistics"].items():
        if fn is compute_modularity_final:
            out[name] = fn(R_mat, seed=stat_seed, triu_indices=state["triu_indices"])
        else:
            out[name] = fn(R_mat, seed=stat_seed)
    return out


def compute_condition_statistics_coverage_parallel(
    N=N, seed=None, leiden_seed=None, c=1.0, nu_dir=VIEWING_DIR, pi_dir=BASELINE_DIR,
    statistics=None, n_workers=None,
):
    """Parallel version of compute_condition_statistics_coverage.

    Same semantics and arguments as compute_condition_statistics_coverage
    (see its docstring for what `c` does). The N replicates for each
    (year, month) are computed by a ProcessPoolExecutor instead of a
    sequential Python loop, since each replicate's sampling + statistics
    are independent of every other replicate. `n_workers` defaults to
    os.cpu_count().

    Reproducibility from `seed` is preserved despite the parallelism: the
    per-replicate seeds are drawn from a single np.random.SeedSequence
    spawned in the main process before submission, and
    ProcessPoolExecutor.map returns results in submission order.
    """
    statistics = STATISTICS if statistics is None else statistics
    n_workers = n_workers or os.cpu_count() or 1
    condition = pi_dir.name
    mixing = pi_dir != BASELINE_DIR
    seed_seq = np.random.SeedSequence(seed)

    for year, month in year_months():
        nu = np.load(nu_dir / f"nu_{year}_{month}.npy")
        pi_condition = np.load(pi_dir / f"pi_{condition}_{year}_{month}.npy")

        print(f"{c} | {year}-{month:02d}: nu.shape = {nu.shape}, pi.shape = {pi_condition.shape}")

        remainder = np.clip(1.0 - pi_condition.sum(axis=1, keepdims=True), 0.0, None)
        pi_full_condition = np.concatenate([pi_condition, remainder], axis=1)
        triu_indices = np.triu_indices(pi_condition.shape[1], k=1)

        pi_full_baseline = None
        n_condition_rows = None
        if mixing:
            pi_baseline = np.load(BASELINE_DIR / f"pi_Baseline_{year}_{month}.npy")
            remainder_baseline = np.clip(1.0 - pi_baseline.sum(axis=1, keepdims=True), 0.0, None)
            pi_full_baseline = np.concatenate([pi_baseline, remainder_baseline], axis=1)
            n_condition_rows = int(round(c * nu.shape[0]))

        replicate_seeds = seed_seq.spawn(N)
        chunksize = max(1, N // (n_workers * 4))

        results = {name: np.empty(N, dtype=float) for name in statistics}
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_coverage_worker,
            initargs=(nu, pi_full_condition, pi_full_baseline, mixing, n_condition_rows, statistics, triu_indices, leiden_seed),
        ) as pool:
            for i, stats in enumerate(pool.map(_run_coverage_replicate, replicate_seeds, chunksize=chunksize)):
                for name, value in stats.items():
                    results[name][i] = value

        yield year, month, results



if __name__ == "__main__":
    for year, month, samples in simulate_condition(N=N):
        print(f"          -> samples.shape = {samples.shape}")
