"""Graph construction for the cross-sectional GNN expert — Playbook Sec 2.1.

Builds a sparse stock-to-stock graph combining:
  (a) static sector/industry membership edges (SECTOR_MAP)
  (b) dynamic top-k rolling return-correlation edges (GNN_CORR_WINDOW)

The resulting adjacency is consumed by pipeline.alpha_models.GNNAlphaExpert.
No torch_geometric dependency is required — the model layer implements its
own lightweight multi-head attention aggregation over this adjacency, which
keeps the whole stack installable on a laptop/Nifty-50-scale graph (50 nodes).
"""
from __future__ import annotations
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantis.config import SECTOR_MAP, GNN_TOPK_CORR_NEIGHBORS, GNN_CORR_WINDOW
from quantis.pipeline.market_data import rolling_correlation_matrix

logger = logging.getLogger("quantis.graph")


@dataclass
class StockGraph:
    tickers: list[str]
    adjacency: np.ndarray   # (N, N) row-normalised, symmetric-ish soft adjacency
    edge_kinds: np.ndarray  # (N, N) in {0: none, 1: sector, 2: corr, 3: both}


def build_stock_graph(
    tickers: list[str],
    stock_data: dict[str, pd.DataFrame],
    corr_window: int = GNN_CORR_WINDOW,
    top_k: int = GNN_TOPK_CORR_NEIGHBORS,
) -> StockGraph:
    """Construct the sector + correlation graph over `tickers`."""
    n = len(tickers)
    idx = {t: i for i, t in enumerate(tickers)}
    sector_adj = np.zeros((n, n), dtype=np.float64)
    corr_adj = np.zeros((n, n), dtype=np.float64)

    # (a) Sector edges: fully connect stocks sharing a sector, weight 1.0
    sectors = {t: SECTOR_MAP.get(t, "Unknown") for t in tickers}
    for i, ti in enumerate(tickers):
        for j, tj in enumerate(tickers):
            if i != j and sectors[ti] == sectors[tj] and sectors[ti] != "Unknown":
                sector_adj[i, j] = 1.0

    # (b) Correlation edges: top-k neighbours by |rolling corr|, sparse
    corr_mat = rolling_correlation_matrix(
        {t: stock_data[t] for t in tickers if t in stock_data}, window=corr_window
    )
    if not corr_mat.empty:
        for ti in corr_mat.index:
            if ti not in idx:
                continue
            i = idx[ti]
            row = corr_mat.loc[ti].drop(labels=[ti], errors="ignore").abs()
            row = row[row.index.isin(idx.keys())]
            top = row.sort_values(ascending=False).head(top_k)
            for tj, w in top.items():
                j = idx.get(tj)
                if j is not None:
                    corr_adj[i, j] = max(corr_adj[i, j], float(w))

    edge_kinds = np.zeros((n, n), dtype=np.int8)
    edge_kinds[(sector_adj > 0) & (corr_adj == 0)] = 1
    edge_kinds[(sector_adj == 0) & (corr_adj > 0)] = 2
    edge_kinds[(sector_adj > 0) & (corr_adj > 0)] = 3

    # Combine: additive blend then row-normalise (soft adjacency, self-loop added)
    combined = 0.5 * sector_adj + 1.0 * corr_adj
    np.fill_diagonal(combined, combined.diagonal() + 1.0)  # self-loop
    row_sums = combined.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    adjacency = combined / row_sums

    logger.info(
        "Built stock graph: %d nodes, %d sector-only edges, %d corr-only edges, %d both",
        n, int((edge_kinds == 1).sum()), int((edge_kinds == 2).sum()), int((edge_kinds == 3).sum()),
    )
    return StockGraph(tickers=tickers, adjacency=adjacency, edge_kinds=edge_kinds)
