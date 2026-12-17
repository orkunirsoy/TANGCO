import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_graph_wiring(neighbors):
    """Convert adjacency lists to mean-aggregation edge tensors.

    Returns
    -------
    src, dst : LongTensor
        Message edges (src -> dst), one per directed neighbor link.
    inv_deg : FloatTensor
        1/degree per node (degree floored at 1).
    """
    N = len(neighbors)
    src_list, dst_list = [], []
    deg_arr = np.empty(N, dtype=np.float32)
    for i, nbrs in enumerate(neighbors):
        deg_arr[i] = max(1, len(nbrs))
        for j in nbrs:
            src_list.append(j)
            dst_list.append(i)
    src = torch.tensor(src_list, dtype=torch.long)
    dst = torch.tensor(dst_list, dtype=torch.long)
    inv_deg = 1.0 / torch.from_numpy(deg_arr)
    return src, dst, inv_deg


class MessagePassingPolicy(nn.Module):
    """
    Simple mean-aggregation GNN.
    Input features per node: [log(L0), log(deg+1)] (+ optional extended).
    Output: scalar logit delta per node for the residual softmax allocation.

    Graph wiring may be registered at init (single-graph / Phase 0) or passed
    to ``forward`` each call (multi-graph / transfer). Weights are graph-agnostic.
    """

    def __init__(
        self,
        neighbors=None,
        in_dim=2,
        hidden=64,
        layers=3,
        context_dim=0,
        context_hidden=32,
    ):
        super().__init__()
        self.layers = layers
        self.hidden = hidden
        self.context_dim = context_dim
        self.context_hidden = context_hidden
        self.input_proj = nn.Linear(in_dim, hidden)
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
            )
            for _ in range(layers)
        ])
        # Same scalar head whether or not the layer updates are conditioned.
        self.output_proj = nn.Linear(hidden, 1)
        if context_dim:
            self.context_encoder = nn.Sequential(
                nn.Linear(context_dim, context_hidden),
                nn.ReLU(),
            )
            self.film_heads = nn.ModuleList([
                nn.Linear(context_hidden, 2 * hidden) for _ in range(layers)
            ])
            for head in self.film_heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        if neighbors is not None:
            src, dst, inv_deg = build_graph_wiring(neighbors)
            self.register_buffer("src", src)
            self.register_buffer("dst", dst)
            self.register_buffer("inv_deg", inv_deg)

    def zero_output_head(self):
        """Zero the scalar output layer so a zero residual matches the anchor."""
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
        return self

    def _modulate(self, layer_index, update, context_embedding):
        """Scale and shift one layer's residual update. gamma starts at 1."""
        film = self.film_heads[layer_index](context_embedding)
        delta_gamma, beta = film.split(self.hidden, dim=0)
        gamma = 1.0 + delta_gamma
        return gamma * update + beta

    def forward(self, x, src=None, dst=None, inv_deg=None, context=None):
        if src is None:
            src = self.src
        if dst is None:
            dst = self.dst
        if inv_deg is None:
            inv_deg = self.inv_deg

        context_embedding = None
        if self.context_dim:
            if context is None:
                raise ValueError("context is required when context_dim > 0")
            if context.ndim != 1 or context.shape[0] != self.context_dim:
                raise ValueError(
                    f"context must have shape ({self.context_dim},), "
                    f"got {tuple(context.shape)}"
                )
            context_embedding = self.context_encoder(context)

        h = F.relu(self.input_proj(x))
        for layer_index, mlp in enumerate(self.mlps):
            msg = h[src] * inv_deg[src].unsqueeze(1)
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, msg)
            update = mlp(torch.cat([h, agg], dim=1))
            if context_embedding is not None:
                update = self._modulate(layer_index, update, context_embedding)
            h = h + update
        return self.output_proj(h).squeeze(-1)


class FreeParameterPolicy(nn.Module):
    """
    No-GNN ablation: one learnable logit-delta per node.

    Initialized to zero so the deterministic allocation (sigma=0) matches the
    anchor at the start of training, mirroring the zeroed GNN output head.
    """

    def __init__(self, n_nodes: int):
        super().__init__()
        self.mu_delta = nn.Parameter(torch.zeros(n_nodes))

    def forward(self) -> torch.Tensor:
        return self.mu_delta
