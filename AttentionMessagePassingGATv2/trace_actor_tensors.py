import torch
import torch.nn as nn

# 1. Exact tensors produced by your FiveNodeSubstrateNetwork (Step 1: Cloud Gaming DU)
X_sl = torch.tensor([
    [12000.0, 12000.0, 300.0, 300.0, 2.0, 6.6, 1600.0, 300.0, 1.0, 2.0, 0.0, 0.0, 450.0, 12.0],
    [ 6000.0,  4500.0, 150.0, 110.0, 1.0, 1.8, 1600.0, 300.0, 1.0, 2.0, 0.0, 0.0, 450.0, 12.0],
    [ 6000.0,  6000.0, 150.0, 150.0, 1.0, 3.6, 1800.0, 300.0, 1.0, 2.0, 0.0, 0.0, 450.0, 12.0],
    [ 4000.0,  3200.0, 100.0,  80.0, 0.0, 0.0, 3000.0, 300.0, 1.0, 2.0, 0.0, 0.0, 450.0, 12.0],
    [ 4000.0,  4000.0, 100.0, 100.0, 0.0, 1.8, 1800.0, 300.0, 1.0, 2.0, 0.0, 0.0, 450.0, 12.0],
], dtype=torch.float32)  # Shape: [5, 14]

edge_index = torch.tensor([
    [0, 1, 0, 2, 1, 3, 2, 4, 3, 4],  # src (10 directed edges)
    [1, 0, 2, 0, 3, 1, 4, 2, 4, 3],  # dst
], dtype=torch.long)  # Shape: [2, 10]

X_sl_e = torch.tensor([
    [3000.0, 2500.0, 4.8], [3000.0, 2500.0, 4.8],
    [3000.0, 3000.0, 4.8], [3000.0, 3000.0, 4.8],
    [2000.0, 1600.0, 1.8], [2000.0, 1600.0, 1.8],
    [2000.0, 2000.0, 1.8], [2000.0, 2000.0, 1.8],
    [2000.0, 1800.0, 1.8], [2000.0, 1800.0, 1.8],
], dtype=torch.float32)  # Shape: [10, 3]

node_scales = torch.tensor([
    12000.0, 12000.0, 300.0, 300.0, 2.0, 10.0, 3000.0,
    300.0, 4.0, 10.0, 2000.0, 60.0, 2000.0, 60.0
], dtype=torch.float32)  # Shape: [14]


# =====================================================================
# TODO 1: 1D Broadcasting Normalization
# Divide `X_sl` (shape [5, 14]) by `node_scales` (shape [14]) to produce
# `X_norm` of shape [5, 14].
# Hint: PyTorch aligns dimensions from right to left automatically—you
# do NOT need `.expand()` or `.repeat()` for element-wise division.
# =====================================================================
# --- YOUR CODE HERE ---
X_norm = X_sl / node_scales
# ----------------------


# =====================================================================
# TODO 2: Dynamic Batching Through Actor's 2 FC Layers (Fig. 3)
# 1. Define `fc1` (`nn.Linear` mapping 14 -> 128) and `fc2` (`nn.Linear`
#    mapping 128 -> 32).
# 2. Pass `X_norm` through `fc1`, apply `torch.relu`, pass through `fc2`,
#    and apply `torch.relu` again to produce `H` of shape [5, 32].
# =====================================================================
torch.manual_seed(42)
# --- YOUR CODE HERE ---
fc1 = nn.Linear(in_features=14, out_features=128)
fc2 = nn.Linear(in_features=128, out_features=32)
X_norm_h = fc1(X_norm)
X_norm_h = torch.relu(X_norm_h)
X_norm_h = fc2(X_norm_h)
H = torch.relu(X_norm_h)
# ----------------------


# =====================================================================
# TODO 3: Edge-Indexed Gathering & Concatenation (Eq. 11)
# Build `gat_edge_inputs` of shape [10, 67] representing [h_dst || h_src || X_sl_e]:
#   1. Extract 1D index tensors `src = edge_index[0]` and `dst = edge_index[1]` (each shape [10]).
#   2. Index into `H` (`[5, 32]`) using `dst` and `src` to gather `h_dst` and `h_src` (each shape [10, 32]).
#   3. Concatenate `[h_dst, h_src, X_sl_e]` along `dim=1` (`32 + 32 + 3 = 67`).
# =====================================================================
# --- YOUR CODE HERE ---
src = edge_index[0]
dst = edge_index[1]
h_dst = H[dst]
h_src = H[src]
gat_edge_inputs = torch.cat([h_dst, h_src, X_sl_e], dim=1)
# ----------------------


# =====================================================================
# Verification Suite (Run this file to test your 3 TODOs)
# =====================================================================
if __name__ == "__main__":
    # Check TODO 1
    assert X_norm is not None, "TODO 1 incomplete: X_norm is None"
    assert X_norm.shape == (5, 14), f"Expected X_norm shape (5, 14), got {X_norm.shape}"
    assert torch.isclose(X_norm[0, 0], torch.tensor(1.0)), f"Expected X_norm[0, 0] == 1.0, got {X_norm[0, 0]}"
    assert torch.isclose(X_norm[1, 1], torch.tensor(4500.0 / 12000.0)), "Broadcast division mismatch on Node 1"
    print("[PASS] TODO 1: Broadcast normalization verified! Shape:", X_norm.shape)

    # Check TODO 2
    assert H is not None, "TODO 2 incomplete: H is None"
    assert H.shape == (5, 32), f"Expected H shape (5, 32), got {H.shape}"
    assert (H >= 0).all(), "H has negative values—did you apply torch.relu after fc2?"
    # Bonus check: verify fc1 & fc2 work on a 13-node graph without any changes
    assert fc2(torch.relu(fc1(torch.randn(13, 14)))).shape == (13, 32)
    print("[PASS] TODO 2: Dynamic batch FC layers verified! Shape:", H.shape)

    # Check TODO 3
    assert gat_edge_inputs is not None, "TODO 3 incomplete: gat_edge_inputs is None"
    assert gat_edge_inputs.shape == (10, 67), f"Expected (10, 67), got {gat_edge_inputs.shape}"
    # Verify edge 0 (0 -> 1): dst is Node 1, src is Node 0
    assert torch.allclose(gat_edge_inputs[0, :32], H[1]), "First 32 cols of edge 0 must be H[dst] = H[1]"
    assert torch.allclose(gat_edge_inputs[0, 32:64], H[0]), "Cols 32:64 of edge 0 must be H[src] = H[0]"
    assert torch.allclose(gat_edge_inputs[0, 64:], X_sl_e[0]), "Last 3 cols of edge 0 must be X_sl_e[0]"
    print("[PASS] TODO 3: Edge-indexed gathering & concatenation verified! Shape:", gat_edge_inputs.shape)
    print("\nAll checks passed! Ready to build the GATv2 attention layer.")