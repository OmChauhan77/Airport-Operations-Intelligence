"""Association utilities (cost matrices + Hungarian assignment)."""

from __future__ import annotations

import numpy as np


def euclidean_cost(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean cost between (N,2) and (M,2) point sets."""
    if len(rows) == 0 or len(cols) == 0:
        return np.zeros((len(rows), len(cols)))
    diff = rows[:, None, :] - cols[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def associate(cost_matrix: np.ndarray, gate: float = np.inf):
    """Gated Hungarian assignment.

    Returns ``(matches, unmatched_rows, unmatched_cols)`` where matches is a list
    of ``(row, col)`` pairs whose cost is within ``gate``.
    """
    n, m = cost_matrix.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))

    from scipy.optimize import linear_sum_assignment

    masked = np.where(cost_matrix <= gate, cost_matrix, 1e12)
    row_ind, col_ind = linear_sum_assignment(masked)

    matches: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    for i, j in zip(row_ind, col_ind):
        if masked[i, j] < 1e11:
            matches.append((int(i), int(j)))
            matched_rows.add(int(i))
            matched_cols.add(int(j))

    unmatched_rows = [i for i in range(n) if i not in matched_rows]
    unmatched_cols = [j for j in range(m) if j not in matched_cols]
    return matches, unmatched_rows, unmatched_cols
