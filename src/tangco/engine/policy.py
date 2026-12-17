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
        context_embedding_dim=16,
        readout_hidden=64,
    ):
        super().__init__()
        self.layers = layers
        self.context_dim = context_dim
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
        if context_dim == 0:
            # Keep the legacy module name and state_dict exactly unchanged.
            self.output_proj = nn.Linear(hidden, 1)
        else:
            self.context_mlp = nn.Sequential(
                nn.Linear(context_dim, context_hidden),
                nn.ReLU(),
                nn.Linear(context_hidden, context_embedding_dim),
                nn.ReLU(),
            )
            self.context_readout = nn.Sequential(
                nn.Linear(hidden + context_embedding_dim, readout_hidden),
                nn.ReLU(),
            )
            # Deliberately named scalar head for straightforward initialization.
            self.context_output_proj = nn.Linear(readout_hidden, 1)

        if neighbors is not None:
            src, dst, inv_deg = build_graph_wiring(neighbors)
            self.register_buffer("src", src)
            self.register_buffer("dst", dst)
            self.register_buffer("inv_deg", inv_deg)

    def zero_output_head(self):
        """Zero the active scalar output layer."""
        output_head = (
            self.output_proj
            if self.context_dim == 0
            else self.context_output_proj
        )
        nn.init.zeros_(output_head.weight)
        nn.init.zeros_(output_head.bias)
        return self

    def forward(self, x, src=None, dst=None, inv_deg=None, context=None):
        if src is None:
            src = self.src
        if dst is None:
            dst = self.dst
        if inv_deg is None:
            inv_deg = self.inv_deg

        h = F.relu(self.input_proj(x))
        for mlp in self.mlps:
            msg = h[src] * inv_deg[src].unsqueeze(1)
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, msg)
            h = mlp(torch.cat([h, agg], dim=1)) + h   # residual skip
        if self.context_dim == 0:
            return self.output_proj(h).squeeze(-1)

        if context is None:
            raise ValueError("context is required when context_dim > 0")
        if context.ndim != 1 or context.shape[0] != self.context_dim:
            raise ValueError(
                f"context must have shape ({self.context_dim},), "
                f"got {tuple(context.shape)}"
            )
        context_embedding = self.context_mlp(context)
        context_per_node = context_embedding.unsqueeze(0).expand(h.shape[0], -1)
        readout = self.context_readout(
            torch.cat([h, context_per_node], dim=1)
        )
        return self.context_output_proj(readout).squeeze(-1)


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
