"""Lossless recombination of history flows for a single linear objective."""

import numpy as np
from scipy import sparse


def compress(flow, matrix, rhs, cost, *moments):
    """Merge histories with identical continuation problems, working backwards.

    Matrix rows must follow PathFlow.equalities (history, then spot/VIX).
    At a shared spot all histories have the same menu of VIX choices and
    the same conditional next-spot probabilities. Keep their choices distinct.
    """
    columns, rows = [], []
    child_class = None
    for j in reversed(range(len(flow.stages))):
        stage = flow.stages[j]
        size = len(stage.spot)
        block = flow.blocks[j]
        # Sort keys per available action, including its vector of successor classes.
        scores = np.column_stack([v[stage.ids] for v in (cost, *moments)])
        if child_class is not None:
            child = flow.stages[j+1]
            successors = np.full((len(stage.row), block.shape[2]), -1, dtype=int)
            successors[child.parent, child.spot] = child_class
            scores = np.column_stack((scores, successors))
        keys = np.zeros((size, block.shape[1], scores.shape[1]))
        keys[stage.row, stage.vix] = scores
        _, classes = np.unique(np.column_stack((stage.spot, keys.reshape(size, -1))),
                               axis=0, return_inverse=True)
        child_class = classes.ravel()
        _, group = np.unique(child_class[stage.row]*block.shape[1]+stage.vix,
                             return_inverse=True)
        columns.append(group.ravel())
        rows.append(np.r_[child_class, child_class.max()+1+np.arange(block.shape[0]*block.shape[1])])

    def indices(parts):
        offset = 0
        chunks = []
        for ids in reversed(parts):
            chunks.append(ids+offset)
            offset += ids.max()+1
        return np.concatenate(chunks)

    row = indices(rows)
    col = indices(columns)
    aggregate = sparse.csr_matrix((np.ones(len(row)), (row, np.arange(len(row)))))
    _, representatives = np.unique(col, return_index=True)
    # After adding equivalent conservation rows, all columns in a group agree.
    merged = aggregate @ matrix
    reduced = merged[:, representatives]
    delta = merged - reduced[:, col]
    if delta.nnz and np.max(np.abs(delta.data)) > 1e-13:
        raise RuntimeError("Inconsistent transition probabilities in merged states")
    return reduced, aggregate @ rhs, [v[representatives] for v in (cost, *moments)]
