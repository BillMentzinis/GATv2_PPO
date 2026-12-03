import heapq
from typing import Dict, List, Tuple
import torch


class FiveNodeSubstrateNetwork:
    """
    Scaffold for the 5-node 5G metropolitan substrate network.
    Fill in the 4 TODO sections and run the verification tests at the bottom.
    """

    def __init__(self):
        self.num_nodes = 5

        # Node 0: Core (Tier 2) | Nodes 1-2: Aggr (Tier 1) | Nodes 3-4: Access (Tier 0)
        self.node_tiers = torch.tensor([2.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        self.max_cpu = torch.tensor([12000.0, 6000.0, 6000.0, 4000.0, 4000.0], dtype=torch.float32)
        self.rem_cpu = torch.tensor([12000.0, 4500.0, 6000.0, 3200.0, 4000.0], dtype=torch.float32)

        self.max_ram = torch.tensor([300.0, 150.0, 150.0, 100.0, 100.0], dtype=torch.float32)
        self.rem_ram = torch.tensor([300.0, 110.0, 150.0, 80.0, 100.0], dtype=torch.float32)

        # Undirected physical links: (u, v, max_bw_mbps, rem_bw_mbps, delay_ms)
        self.undirected_links = [
            (0, 1, 3000.0, 2500.0, 4.8),
            (0, 2, 3000.0, 3000.0, 4.8),
            (1, 3, 2000.0, 1600.0, 1.8),
            (2, 4, 2000.0, 2000.0, 1.8),
            (3, 4, 2000.0, 1800.0, 1.8),
        ]

        # Canonical link lookup: (min(u,v), max(u,v)) -> dict of link metrics
        self.link_state: Dict[Tuple[int, int], Dict[str, float]] = {}
        for u, v, max_bw, rem_bw, delay in self.undirected_links:
            self.link_state[(min(u, v), max(u, v))] = {
                "max_bw": max_bw,
                "rem_bw": rem_bw,
                "delay": delay,
            }

        self.adj: Dict[int, List[int]] = {i: [] for i in range(self.num_nodes)}
        self.edge_index = self._build_graph_structures()

    def _build_graph_structures(self) -> torch.Tensor:
        """
        TODO 1:
        Iterate over `self.undirected_links`. For each undirected link (u, v):
          1. Add `v` to `self.adj[u]` and `u` to `self.adj[v]`.
          2. Append BOTH directed edges (u -> v) and (v -> u) to `src_list` and `dst_list`.
        Return `edge_index` as a torch.long tensor of shape [2, 10].
        """
        src_list: List[int] = []
        dst_list: List[int] = []

        # --- YOUR CODE HERE ---
        for u, v, _, _, _ in self.undirected_links:
            self.adj[u].append(v)
            self.adj[v].append(u)
            
            # Edge 1: u -> v
            src_list.append(u)
            dst_list.append(v)
            
            # Edge 2: v -> u
            src_list.append(v)
            dst_list.append(u)
        # ----------------------

        return torch.tensor([src_list, dst_list], dtype=torch.long)

    def compute_shortest_paths(self, src_node: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        TODO 2:
        Use Dijkstra's algorithm from `src_node` (minimizing link delay) to compute:
          - `delays`: shape [5], shortest cumulative delay (ms) from `src_node` to every node.
          - `bottleneck_bw`: shape [5], minimum `rem_bw` along that shortest path.
        Hint:
          - Initialize `delays[src_node] = 0.0` and `bottleneck_bw[src_node] = 3000.0`
            (representing abundant local co-location bandwidth).
          - Look up link properties between `u` and `v` using:
            `link = self.link_state[(min(u, v), max(u, v))]`
        """
        delays = [float("inf")] * self.num_nodes
        bottleneck_bw = [0.0] * self.num_nodes

        # --- YOUR CODE HERE ---
        delays[src_node] = 0.0
        bottleneck_bw[src_node] = 3000.0
        pq = [(0.0, src_node)]  # priority queue of (current_delay, node_id)

        while pq:
            curr_delay, u = heapq.heappop(pq)

            # Skip if we already found a faster path to `u`
            if curr_delay > delays[u]:
                continue

            # Check every direct neighbor `v` of `u`
            for v in self.adj[u]:
                link = self.link_state[(min(u, v), max(u, v))]
                new_delay = curr_delay + link["delay"]

                if new_delay < delays[v]:
                    delays[v] = new_delay
                    bottleneck_bw[v] = min(bottleneck_bw[u], link["rem_bw"])
                    heapq.heappush(pq, (new_delay, v))
        # ----------------------

        return (
            torch.tensor(delays, dtype=torch.float32),
            torch.tensor(bottleneck_bw, dtype=torch.float32),
        )

    def get_edge_features(self) -> torch.Tensor:
        """
        TODO 3:
        Build and return `X_sl_e` of shape [10, 3], where each row is:
            [max_bw, rem_bw, delay]
        Important: Row k MUST correspond to the directed edge (edge_index[0, k] -> edge_index[1, k]).
        """
        rows: List[List[float]] = []

        # --- YOUR CODE HERE ---
        for col in range(self.edge_index.shape[1]):
            u = self.edge_index[0,col].item()
            v = self.edge_index[1,col].item()
            link = self.link_state[(min(u, v), max(u, v))]
            rows.append([link["max_bw"], link["rem_bw"], link["delay"]])
        # ----------------------

        return torch.tensor(rows, dtype=torch.float32)

    def get_node_features(self, last_vnf_node: int, sr_state: Dict[str, float]) -> torch.Tensor:
        """
        TODO 4:
        Build and return `X_sl` of shape [5, 14]:
          - Columns 0..6 (per-node features):
              [max_cpu, rem_cpu, max_ram, rem_ram, node_tiers, path_delay, bottleneck_bw]
          - Columns 7..13 (broadcast SR features, identical across all 5 rows):
              [op_time, vnf_idx, delay_budget, prev_cpu, prev_ram, curr_cpu, curr_ram]
        Hint: Use `torch.stack(..., dim=1)` for the 7 node-level tensors,
              `.unsqueeze(0).expand(self.num_nodes, -1)` to broadcast the SR vector,
              and `torch.cat(..., dim=1)` to combine them.
        """
        # --- YOUR CODE HERE ---
        # 1. Get shortest-path delay and bottleneck bandwidth from last_vnf_node (each shape: [5])
        path_delay, bottleneck_bw = self.compute_shortest_paths(last_vnf_node)

        # 2. Stack the 7 per-node 1D tensors into a [5, 7] matrix
        node_local = torch.stack(
            [
                self.max_cpu,
                self.rem_cpu,
                self.max_ram,
                self.rem_ram,
                self.node_tiers,
                path_delay,
                bottleneck_bw,
            ],
            dim=1,
        )

        # 3. Pack the 7 SR features into a [7] tensor and broadcast to [5, 7]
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
        sr_broadcast = sr_vec.unsqueeze(0).expand(self.num_nodes, -1)

        print("node_local shape:  ", node_local.shape)    # torch.Size([5, 7])
        print("sr_vec shape:      ", sr_vec.shape)        # torch.Size([7])
        print("sr_broadcast shape:", sr_broadcast.shape)  # torch.Size([5, 7])
        print("Final X_sl:\n", torch.cat([node_local, sr_broadcast], dim=1))

        # 4. Concatenate along columns (dim=1) to form X_sl of shape [5, 14]
        return torch.cat([node_local, sr_broadcast], dim=1)
        # ----------------------


# =====================================================================
# Verification Suite (Run this file to test your implementation)
# =====================================================================
if __name__ == "__main__":
    net = FiveNodeSubstrateNetwork()

    # 1. Verify edge_index
    assert net.edge_index.shape == (2, 10), f"Expected (2, 10), got {net.edge_index.shape}"
    assert net.edge_index.dtype == torch.long, "edge_index must be torch.long"
    print("[PASS] TODO 1: edge_index shape and dtype verified.")

    # 2. Verify shortest paths from Node 3 (RU placement)
    delays, bws = net.compute_shortest_paths(src_node=3)
    expected_delays = torch.tensor([6.6, 1.8, 3.6, 0.0, 1.8])
    expected_bws = torch.tensor([1600.0, 1600.0, 1800.0, 3000.0, 1800.0])
    assert torch.allclose(delays, expected_delays), f"Delays mismatch: {delays}"
    assert torch.allclose(bws, expected_bws), f"Bottleneck BW mismatch: {bws}"
    print("[PASS] TODO 2: Shortest-path delays and bottleneck bandwidths verified.")

    # 3. Verify X_sl_e
    X_sl_e = net.get_edge_features()
    assert X_sl_e.shape == (10, 3), f"Expected (10, 3), got {X_sl_e.shape}"
    # Check alignment between edge_index[:, 4] and X_sl_e[4]
    u, v = net.edge_index[0, 4].item(), net.edge_index[1, 4].item()
    link = net.link_state[(min(u, v), max(u, v))]
    assert torch.allclose(
        X_sl_e[4], torch.tensor([link["max_bw"], link["rem_bw"], link["delay"]])
    ), "Row 4 of X_sl_e does not match column 4 of edge_index!"
    print("[PASS] TODO 3: X_sl_e shape and edge_index alignment verified.")

    # 4. Verify X_sl for Cloud Gaming DU placement (f_1) after RU at Node 3
    cg_sr_step1 = {
        "op_time": 300.0,
        "vnf_idx": 1.0,
        "delay_budget": 2.0,
        "prev_cpu": 0.0,
        "prev_ram": 0.0,
        "curr_cpu": 450.0,
        "curr_ram": 12.0,
    }
    X_sl = net.get_node_features(last_vnf_node=3, sr_state=cg_sr_step1)
    assert X_sl.shape == (5, 14), f"Expected (5, 14), got {X_sl.shape}"
    assert torch.allclose(
        X_sl[0],
        torch.tensor([12000.0, 12000.0, 300.0, 300.0, 2.0, 6.6, 1600.0,
                      300.0, 1.0, 2.0, 0.0, 0.0, 450.0, 12.0]),
    ), f"Node 0 feature row mismatch: {X_sl[0]}"
    print("[PASS] TODO 4: X_sl shape and feature values verified!")
    print("\nAll checks passed! Your graph tensors are ready for the GATv2 actor.")