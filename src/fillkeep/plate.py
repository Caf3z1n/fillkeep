"""The smoothest surface through known vertices, with no look at the scan."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def plate(grid, hidden):
    """Fill `hidden` with the least squared second differences. Known vertices are kept."""
    n, m = hidden.shape
    ids = np.arange(n * m).reshape(n, m)
    rows, cols, vals, k = [], [], [], 0
    for terms in (((ids[:-2], 1), (ids[1:-1], -2), (ids[2:], 1)),
                  ((ids[:, :-2], 1), (ids[:, 1:-1], -2), (ids[:, 2:], 1)),
                  ((ids[:-1, :-1], 2**.5), (ids[1:, 1:], 2**.5), (ids[1:, :-1], -2**.5), (ids[:-1, 1:], -2**.5))):
        size = terms[0][0].size
        for where, weight in terms:
            rows.append(np.arange(k, k + size))
            cols.append(where.ravel())
            vals.append(np.full(size, float(weight)))
        k += size
    bend = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (k, n * m)).tocsc()
    x, free = grid.reshape(-1, 3).astype(float), hidden.ravel()
    if (~free).sum() < 3:
        raise ValueError("Too few known vertices around the hole")
    part = bend[:, free]
    x[free] = spsolve((part.T @ part).tocsc(), -(part.T @ (bend[:, ~free] @ x[~free]))).reshape(-1, 3)
    return x.reshape(n, m, 3)
