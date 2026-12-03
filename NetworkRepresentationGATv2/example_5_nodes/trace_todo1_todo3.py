import pprint
import torch

# 1. A LIST of 5-element TUPLES (each tuple is one undirected physical link)
undirected_links = [
    (0, 1, 3000.0, 2500.0, 4.8),
    (0, 2, 3000.0, 3000.0, 4.8),
    (1, 3, 2000.0, 1600.0, 1.8),
    (2, 4, 2000.0, 2000.0, 1.8),
    (3, 4, 2000.0, 1800.0, 1.8),
]

# 2. A DICT mapping each node ID (int) -> an empty LIST of neighbors
adj = {i: [] for i in range(5)}

# 3. A DICT mapping a canonical edge TUPLE (min_u, max_v) -> a DICT of metrics
link_state = {}
for u, v, max_bw, rem_bw, delay in undirected_links:
    link_state[(min(u, v), max(u, v))] = {
        "max_bw": max_bw,
        "rem_bw": rem_bw,
        "delay": delay,
    }

print("=== INITIAL link_state (Dict of Tuple -> Dict) ===")
pprint.pprint(link_state)

# 4. Watch TODO 1 build `adj`, `src_list`, and `dst_list` loop by loop
src_list = []
dst_list = []

print("\n=== STEP-BY-STEP TODO 1 TRACE ===")
for step, (u, v, _, _, _) in enumerate(undirected_links):
    adj[u].append(v)
    adj[v].append(u)

    # Directed edge u -> v
    src_list.append(u)
    dst_list.append(v)

    # Directed edge v -> u
    src_list.append(v)
    dst_list.append(u)

    print(f"\nAfter link {step} ({u} <-> {v}):")
    print(f"  adj:      {adj}")
    print(f"  src_list: {src_list}")
    print(f"  dst_list: {dst_list}")

# Convert the two flat Python lists into a [2, 10] PyTorch tensor
edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
print("\n=== FINAL edge_index TENSOR [2, 10] ===")
print(edge_index)

# 5. Watch TODO 3 build `X_sl_e` (List of Lists -> [10, 3] Tensor)
rows = []
print("\n=== STEP-BY-STEP TODO 3 TRACE (Aligning X_sl_e with edge_index) ===")
# edge_index.shape[1] is 10 (the number of directed edges)
for col in range(edge_index.shape[1]):
    s = edge_index[0, col].item()  # .item() converts a 0-D tensor to a plain Python int
    d = edge_index[1, col].item()

    # Look up the link dict using the sorted tuple key
    metrics = link_state[(min(s, d), max(s, d))]
    row = [metrics["max_bw"], metrics["rem_bw"], metrics["delay"]]
    rows.append(row)
    print(f"  col {col:2d} ({s} -> {d}): appended {row}")

X_sl_e = torch.tensor(rows, dtype=torch.float32)
print("\n=== FINAL X_sl_e TENSOR [10, 3] ===")
print(X_sl_e)