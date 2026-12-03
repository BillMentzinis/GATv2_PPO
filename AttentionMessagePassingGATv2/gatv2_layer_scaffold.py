import torch
import torch.nn as nn
import torch.nn.functional as F


class GATv2Layer(nn.Module):
    """
    Single GATv2 message-passing layer supporting edge features (Equations 11 & 12
    of Moayyedi et al.) implemented from scratch in pure PyTorch.

    Architecture specs from Fig. 3:
      - Input node embedding dim:  in_features (e.g., 32 after FC2, or 96 between GAT layers)
      - Edge feature dim:          edge_features (3: max_bw, rem_bw, delay)
      - Attention heads:           num_heads = 3
      - Per-head output dim:       out_features = 32  --> total output dim = 3 * 32 = 96
    """

    def __init__(self, in_features: int, out_features: int, edge_features: int = 3, num_heads: int = 3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.edge_features = edge_features
        self.num_heads = num_heads

        # Total concatenated input to W in Eq. 11: [h_v || h_u || h_vu]
        concat_dim = (2 * in_features) + edge_features  # e.g., 32 + 32 + 3 = 67

        # Learned linear projection W: maps [2|E|, concat_dim] -> [2|E|, num_heads * out_features]
        self.W_edge = nn.Linear(concat_dim, num_heads * out_features, bias=False)

        # Learned neighbor value projection W_u: maps [2|E|, in_features] -> [2|E|, num_heads * out_features]
        self.W_src = nn.Linear(in_features, num_heads * out_features, bias=False)

        # Learned attention vector `a` in Eq. 11: one weight vector of size `out_features` per head
        self.attn_a = nn.Parameter(torch.empty(num_heads, out_features))
        nn.init.xavier_uniform_(self.attn_a)

        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h:          Node embeddings of shape [|V|, in_features]
            edge_index: Directed COO edge list of shape [2, 2|E|]
                        (row 0 = source/neighbor u, row 1 = target/central node v)
            edge_attr:  Edge features of shape [2|E|, edge_features]

        Returns:
            h_prime:    Updated node embeddings of shape [|V|, num_heads * out_features]
        """
        num_nodes = h.size(0)
        num_edges = edge_index.size(1)

        # ------------------------------------------------------------------
        # TODO 1: Gather endpoint embeddings and build [h_dst || h_src || edge_attr]
        #   - Extract `src = edge_index[0]` (neighbor u) and `dst = edge_index[1]` (central node v).
        #   - Gather `h_src = h[src]` and `h_dst = h[dst]`, both of shape [2|E|, in_features].
        #   - Concatenate `[h_dst, h_src, edge_attr]` along dim=1 -> shape [2|E|, 2*in_features + edge_features].
        # ------------------------------------------------------------------
        # --- YOUR CODE HERE ---
        src = edge_index[0]
        dst = edge_index[1]
        h_src = h[src]
        h_dst = h[dst]
        res1 = torch.cat([h_dst, h_src, edge_attr], dim=1)
        # ----------------------

        # ------------------------------------------------------------------
        # TODO 2: Compute unnormalized GATv2 attention logits e(h_v, h_u) (Eq. 11)
        #   - Pass concatenated edge inputs through `self.W_edge` and reshape to
        #     [2|E|, num_heads, out_features] using `.view(num_edges, self.num_heads, self.out_features)`.
        #   - Apply `self.leaky_relu(...)`.
        #   - Multiply element-wise by `self.attn_a` (broadcasts [num_heads, out_features] across 2|E| edges)
        #     and sum over the last dimension (`dim=-1`) to get `e` of shape [2|E|, num_heads].
        # ------------------------------------------------------------------
        # --- YOUR CODE HERE ---
        res2 = self.W_edge(res1).view(num_edges, self.num_heads, self.out_features)
        res2 = self.leaky_relu(res2)
        e = (res2 * self.attn_a).sum(dim=-1)
        # ----------------------

        # ------------------------------------------------------------------
        # TODO 3: Softmax-normalize attention scores across each target node's incoming edges
        #   Hint: Because graphs have varying node degrees, we compute a numerically stable
        #   grouped softmax over `dst` (target node v) using `scatter_add_`:
        #     1. Subtract max per target node (or clamp `e`) and compute `exp_e = torch.exp(e - e.max(dim=0, keepdim=True)[0])`.
        #     2. Create `denom = torch.zeros(num_nodes, self.num_heads, device=h.device)` and accumulate
        #        incoming `exp_e` per target node via `denom.index_add_(0, dst, exp_e)`.
        #     3. Divide `alpha = exp_e / (denom[dst] + 1e-16)` -> shape [2|E|, num_heads].
        # ------------------------------------------------------------------
        # --- YOUR CODE HERE ---
        raise NotImplementedError("Complete TODO 3: Compute neighborhood softmax `alpha`")
        # ----------------------

        # ------------------------------------------------------------------
        # TODO 4: Weight neighbor messages by `alpha` and aggregate onto target nodes (Eq. 12)
        #   - Project `h_src` through `self.W_src` and reshape to [2|E|, num_heads, out_features].
        #   - Weight each message by `alpha.unsqueeze(-1)` (shape [2|E|, num_heads, 1]).
        #   - Aggregate weighted messages into `out = torch.zeros(num_nodes, self.num_heads, self.out_features, device=h.device)`
        #     using `out.index_add_(0, dst, weighted_messages)`.
        #   - Flatten heads with `.reshape(num_nodes, self.num_heads * self.out_features)`
        #     and apply ELU activation `F.elu(...)`.
        # ------------------------------------------------------------------
        # --- YOUR CODE HERE ---
        raise NotImplementedError("Complete TODO 4: Aggregate messages & apply non-linearity")
        # ----------------------


# =====================================================================
# Verification Suite (Tests your GATv2Layer on our 5-node graph!)
# =====================================================================
if __name__ == "__main__":
    torch.manual_seed(42)

    # 5-node graph tensors from your previous milestone
    edge_index = torch.tensor([
        [0, 1, 0, 2, 1, 3, 2, 4, 3, 4],
        [1, 0, 2, 0, 3, 1, 4, 2, 4, 3],
    ], dtype=torch.long)

    X_sl_e_norm = torch.tensor([
        [1.0, 0.83, 0.48], [1.0, 0.83, 0.48],
        [1.0, 1.00, 0.48], [1.0, 1.00, 0.48],
        [0.67, 0.53, 0.18], [0.67, 0.53, 0.18],
        [0.67, 0.67, 0.18], [0.67, 0.67, 0.18],
        [0.67, 0.60, 0.18], [0.67, 0.60, 0.18],
    ], dtype=torch.float32)

    # Simulated node embeddings after FC2: shape [5, 32]
    H_in = torch.randn(5, 32)

    # Instantiate Layer 1 of the GATv2 stack (32 -> 3 heads x 32 = 96)
    gat_layer_1 = GATv2Layer(in_features=32, out_features=32, edge_features=3, num_heads=3)
    H_out = gat_layer_1(H_in, edge_index, X_sl_e_norm)

    assert H_out.shape == (5, 96), f"Expected output shape (5, 96), got {H_out.shape}"
    assert not torch.isnan(H_out).any(), "Output contains NaNs!"
    print("[PASS] GATv2Layer forward pass verified! Output shape:", H_out.shape)

    # Bonus: Verify topology independence (zero-shot scaling to 13 nodes!)
    H_13 = torch.randn(13, 32)
    edge_index_13 = torch.randint(0, 13, (2, 32))
    edge_attr_13 = torch.randn(32, 3)
    H_out_13 = gat_layer_1(H_13, edge_index_13, edge_attr_13)
    assert H_out_13.shape == (13, 96), f"Expected (13, 96), got {H_out_13.shape}"
    print("[PASS] Zero-shot topology scaling verified on 13-node graph! Output shape:", H_out_13.shape)