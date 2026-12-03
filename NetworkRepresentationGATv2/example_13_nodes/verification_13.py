from NetworkRepresentationGATv2.example_13_nodes.node_example_13 import SubstrateNetwork

net = SubstrateNetwork()

sample_sr = {
    "op_time": 300.0,
    "vnf_idx": 1.0,        # Placing f_1 (DU) after f_0 (RU) was fixed at node 3
    "delay_budget": 2.0,   # DU HARQ loop latency budget (2 ms)
    "prev_cpu": 0.0,       # RU is fixed at access node
    "prev_ram": 0.0,
    "curr_cpu": 450.0,     # DU CPU demand (GOPS)
    "curr_ram": 12.0,      # DU RAM demand (GiB)
}

X_sl, edge_index, X_sl_e = net.get_state_tensors(last_vnf_node=3, sr_state=sample_sr)

print("X_sl shape:      ", X_sl.shape)        # torch.Size([13, 14])
print("edge_index shape:", edge_index.shape)  # torch.Size([2, 36])
print("X_sl_e shape:    ", X_sl_e.shape)      # torch.Size([36, 3])