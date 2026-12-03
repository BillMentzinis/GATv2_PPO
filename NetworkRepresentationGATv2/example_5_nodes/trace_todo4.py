import torch

# 1. Starting 1D tensors (each has shape [5], one value per node)
node_tiers = torch.tensor([2.0, 1.0, 1.0, 0.0, 0.0])
max_cpu    = torch.tensor([12000.0, 6000.0, 6000.0, 4000.0, 4000.0])
rem_cpu    = torch.tensor([12000.0, 4500.0, 6000.0, 3200.0, 4000.0])
max_ram    = torch.tensor([300.0, 150.0, 150.0, 100.0, 100.0])
rem_ram    = torch.tensor([300.0, 110.0, 150.0, 80.0, 100.0])

# Outputs from TODO 2 (Dijkstra from Node 3)
path_delay    = torch.tensor([6.6, 1.8, 3.6, 0.0, 1.8])
bottleneck_bw = torch.tensor([1600.0, 1600.0, 1800.0, 3000.0, 1800.0])

# Active Slice Request dictionary
sr_state = {
    "op_time": 300.0,
    "vnf_idx": 1.0,
    "delay_budget": 2.0,
    "prev_cpu": 0.0,
    "prev_ram": 0.0,
    "curr_cpu": 450.0,
    "curr_ram": 12.0,
}

print("=== STEP 1: INDIVIDUAL 1D NODE TENSORS ===")
print(f"max_cpu shape:    {max_cpu.shape} -> {max_cpu}")
print(f"path_delay shape: {path_delay.shape} -> {path_delay}\n")

# ---------------------------------------------------------
# STEP 2: torch.stack(..., dim=1)
# Takes seven 1D tensors of shape [5] and stands them up as COLUMNS
# dim=0 would stack them as rows [7, 5]; dim=1 stacks them as columns [5, 7]
# ---------------------------------------------------------
node_local = torch.stack(
    [max_cpu, rem_cpu, max_ram, rem_ram, node_tiers, path_delay, bottleneck_bw],
    dim=1,
)
print("=== STEP 2: node_local = torch.stack(..., dim=1) ===")
print(f"Shape: {node_local.shape} (5 nodes x 7 local features)")
for node_id in range(5):
    print(f"  Node {node_id}: {node_local[node_id].tolist()}")
print()

# ---------------------------------------------------------
# STEP 3: Pack sr_state dict into a 1D tensor of shape [7]
# ---------------------------------------------------------
sr_vec = torch.tensor(
    [
        sr_state["op_time"],
        sr_state["vnf_idx"],
        sr_state["delay_budget"],
        sr_state["prev_cpu"],
        sr_state["prev_ram"],
        sr_state["curr_cpu"],
        sr_state["curr_ram"],
    ],
    dtype=torch.float32,
)
print("=== STEP 3: sr_vec (1D Tensor from Dict) ===")
print(f"Shape: {sr_vec.shape} -> {sr_vec}\n")

# ---------------------------------------------------------
# STEP 4: .unsqueeze(0) adds a new dimension at index 0
# Transforms shape [7] -> [1, 7] (1 row, 7 columns)
# ---------------------------------------------------------
sr_row = sr_vec.unsqueeze(0)
print("=== STEP 4: sr_row = sr_vec.unsqueeze(0) ===")
print(f"Shape: {sr_row.shape} -> {sr_row}\n")

# ---------------------------------------------------------
# STEP 5: .expand(5, -1) repeats row 0 across 5 rows
# '-1' means 'keep the existing size (7) for this dimension'
# Transforms shape [1, 7] -> [5, 7] without copying extra memory
# ---------------------------------------------------------
sr_broadcast = sr_row.expand(5, -1)
print("=== STEP 5: sr_broadcast = sr_row.expand(5, -1) ===")
print(f"Shape: {sr_broadcast.shape} (5 nodes x 7 repeated SR features)")
for node_id in range(5):
    print(f"  Node {node_id}: {sr_broadcast[node_id].tolist()}")
print()

# ---------------------------------------------------------
# STEP 6: torch.cat([node_local, sr_broadcast], dim=1)
# Glues [5, 7] and [5, 7] side-by-side along columns (dim=1) -> [5, 14]
# ---------------------------------------------------------
X_sl = torch.cat([node_local, sr_broadcast], dim=1)
print("=== STEP 6: FINAL X_sl = torch.cat([node_local, sr_broadcast], dim=1) ===")
print(f"Shape: {X_sl.shape} (5 nodes x 14 total features)")
for node_id in range(5):
    print(f"  Node {node_id}: {X_sl[node_id].tolist()}")