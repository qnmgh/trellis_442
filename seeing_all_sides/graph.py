"""Potts labelling by alpha-expansion with max-flow binary moves."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order


def energy(labels, unary, edges, weight):
    return float(unary[np.arange(len(labels)), labels].sum() +
                 (weight * (labels[edges[:, 0]] != labels[edges[:, 1]])).sum())


def binary_cut(d0, d1, edges, pair_weight):
    n = len(d0)
    shift = np.minimum(d0, d1)
    d0, d1 = np.maximum(d0 - shift, 0), np.maximum(d1 - shift, 0)
    scale = 10000
    source, sink = n, n + 1
    index = np.arange(n)
    row = np.r_[np.full(n, source), index, edges[:, 0], edges[:, 1]]
    col = np.r_[index, np.full(n, sink), edges[:, 1], edges[:, 0]]
    cap = np.r_[d1, d0, pair_weight, pair_weight]
    capacity = coo_matrix((np.rint(cap * scale).astype(np.int64), (row, col)), shape=(n + 2, n + 2)).tocsr()
    result = maximum_flow(capacity, source, sink, method='dinic')
    residual = capacity - result.flow
    residual.data = (residual.data > 0).astype(np.int64)
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, source, directed=True, return_predecessors=False)
    take_alpha = np.ones(n, dtype=bool)
    take_alpha[reachable[reachable < n]] = False
    return take_alpha


def expansion_move(labels, alpha, unary, edges, weight):
    u, v = edges.T
    v00 = weight * (labels[u] != labels[v])
    v01 = weight * (labels[u] != alpha)
    v10 = weight * (alpha != labels[v])
    pair = .5 * (v01 + v10 - v00)
    assert pair.min(initial=0) >= -1e-9
    a, b = v10 - v00 - pair, v01 - v00 - pair
    d0 = unary[np.arange(len(labels)), labels].copy()
    d1 = unary[:, alpha].copy()
    np.add.at(d1, u, a)
    np.add.at(d1, v, b)
    proposal = labels.copy()
    proposal[binary_cut(d0, d1, edges, np.maximum(pair, 0))] = alpha
    return proposal


def optimize(unary, edges, weight, strength, max_cycles=8):
    """Approximately minimise sum unary + strength * sum weight [labels differ]. The last label is never expanded."""
    labels = unary.argmin(1)
    weighted = weight * strength
    history = [energy(labels, unary, edges, weighted)]
    for cycle in range(max_cycles):
        changed = False
        for alpha in range(unary.shape[1] - 1):
            proposal = expansion_move(labels, alpha, unary, edges, weighted)
            new = energy(proposal, unary, edges, weighted)
            if new < history[-1] - 1e-5:
                labels = proposal
                history.append(new)
                changed = True
        if not changed:
            break
    return labels, dict(energy=history, cycles=cycle + 1)
