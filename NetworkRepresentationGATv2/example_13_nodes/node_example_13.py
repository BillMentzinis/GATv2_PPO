import heapq
from typing import Dict, List, Tuple
import torch


class SubstrateNetwork:
    """
    Represents the 5G metropolitan substrate network G = (V, E) from Moayyedi et al.
    Maintains resource state and generates PyTorch tensors (X_sl, edge_index, X_sl_e)
    for the GATv2-based slicing actor.
    """

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.num_nodes = 13

        # 1. Initialize Node Capacities & Tiers (Section V)
        # Node 0: Core (tier 2) | Nodes 1-2: Aggr (tier 1) | Nodes 3-12: Access (tier 0)
        self.node_tiers = [2] + [1] * 2 + [0] * 10
        self.max_cpu = torch.tensor(
            [12000.0] + [6000.0] * 2 + [4000.0] * 10, dtype=torch.float32, device=self.device
        )
        self.max_ram = torch.tensor(
            [300.0] + [150.0] * 2 + [100.0] * 10, dtype=torch.float32, device=self.device
        )

        # 2. Define Undirected Links matching Figure 4 topology
        # Tier 2 links: (u, v, max_bw_mbps, delay_ms)
        tier2_links = [
            (0, 1, 3000.0, 4.8),
            (0, 2, 3000.0, 4.8),
        ]
        # Tier 1 links: Aggregation <-> Access and Access <-> Access mesh
        tier1_links = [
            (1, 3, 2000.0, 1.8), (1, 4, 2000.0, 1.8),
            (2, 5, 2000.0, 1.8), (2, 6, 2000.0, 1.8),
            (3, 7, 2000.0, 1.8), (4, 7, 2000.0, 1.8), (4, 8, 2000.0, 1.8),
            (7, 8, 2000.0, 1.8), (7, 11, 2000.0, 1.8), (8, 11, 2000.0, 1.8),
            (8, 9, 2000.0, 1.8), (5, 9, 2000.0, 1.8), (5, 10, 2000.0, 1.8),
            (6, 10, 2000.0, 1.8), (9, 10, 2000.0, 1.8), (9, 12, 2000.0, 1.8),
        ]
        self.undirected_links = tier2_links + tier1_links

        # 3. Build Static Bidirectional COO edge_index [2, 2|E|] and Lookup Structures
        src_list, dst_list = [], []
        self.edge_max_bw_list = []
        self.edge_delay_list = []
        self.adj: Dict[int, List[int]] = {i: [] for i in range(self.num_nodes)}
        self.link_state: Dict[Tuple[int, int], Dict[str, float]] = {}

        for u, v, bw, delay in self.undirected_links:
            # Store canonical undirected link state
            key = (min(u, v), max(u, v))
            self.link_state[key] = {"max_bw": bw, "rem_bw": bw, "delay": delay}

            # Add both directed edges (u -> v and v -> u) for GATv2 message passing
            for s, d in ((u, v), (v, u)):
                src_list.append(s)
                dst_list.append(d)
                self.edge_max_bw_list.append(bw)
                self.edge_delay_list.append(delay)
                self.adj[s].append(d)

        self.edge_index = torch.tensor([src_list, dst_list], dtype=torch.long, device=self.device)
        self.reset()

    def reset(self):
        """Resets remaining CPU, RAM, and link bandwidth to maximum capacities."""
        self.rem_cpu = self.max_cpu.clone()
        self.rem_ram = self.max_ram.clone()
        for key in self.link_state:
            self.link_state[key]["rem_bw"] = self.link_state[key]["max_bw"]

    def _get_link(self, u: int, v: int) -> Dict[str, float]:
        return self.link_state[(min(u, v), max(u, v))]

    def shortest_path_metrics(self, src_node: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Runs Dijkstra from `src_node` (where the previous VNF was placed) to all nodes
        to compute (path_delay, bottleneck_rem_bw) required by Section IV-B.
        """
        delays = [float("inf")] * self.num_nodes
        bottleneck_bw = [0.0] * self.num_nodes
        delays[src_node] = 0.0
        # Co-locating on the same node incurs 0 link delay and infinite local bandwidth
        bottleneck_bw[src_node] = 1e6

        pq = [(0.0, src_node)]
        while pq:
            curr_d, u = heapq.heappop(pq)
            if curr_d > delays[u]:
                continue
            for v in self.adj[u]:
                link = self._get_link(u, v)
                new_d = curr_d + link["delay"]
                if new_d < delays[v]:
                    delays[v] = new_d
                    bottleneck_bw[v] = min(bottleneck_bw[u], link["rem_bw"])
                    heapq.heappush(pq, (new_d, v))

        return (
            torch.tensor(delays, dtype=torch.float32, device=self.device),
            torch.tensor(bottleneck_bw, dtype=torch.float32, device=self.device),
        )

    def get_edge_features(self) -> torch.Tensor:
        """Builds X_sl_e of shape [2|E|, 3]: [max_bw, rem_bw, delay]."""
        rows = []
        for u, v, _, _ in self.undirected_links:
            link = self._get_link(u, v)
            feat = [link["max_bw"], link["rem_bw"], link["delay"]]
            # Duplicate for both directed edges (u -> v) and (v -> u)
            rows.append(feat)
            rows.append(feat)
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def get_state_tensors(
        self,
        last_vnf_node: int,
        sr_state: Dict[str, float],
        normalize: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generates (X_sl, edge_index, X_sl_e) for the current slicing step.

        Args:
            last_vnf_node: Physical node index hosting the previously placed VNF.
            sr_state: Dict with keys:
                'op_time', 'vnf_idx', 'delay_budget',
                'prev_cpu', 'prev_ram', 'curr_cpu', 'curr_ram'
        """
        path_delay, path_rem_bw = self.shortest_path_metrics(last_vnf_node)
        tiers = torch.tensor(self.node_tiers, dtype=torch.float32, device=self.device)

        # Per-node features: [13, 7]
        node_local = torch.stack(
            [
                self.max_cpu,
                self.rem_cpu,
                self.max_ram,
                self.rem_ram,
                tiers,
                path_delay,
                path_rem_bw,
            ],
            dim=1,
        )

        # Broadcast SR & VNF features across all 13 nodes: [13, 7]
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
            device=self.device,
        )
        sr_broadcast = sr_vec.unsqueeze(0).expand(self.num_nodes, -1)

        # Concatenate into X_sl: [13, 14]
        x_sl = torch.cat([node_local, sr_broadcast], dim=1)
        x_sl_e = self.get_edge_features()

        if normalize:
            # Simple scale normalization so GNN gradients stay well-conditioned
            node_scales = torch.tensor(
                [12000.0, 12000.0, 300.0, 300.0, 2.0, 20.0, 3000.0,
                400.0, 4.0, 200.0, 2000.0, 60.0, 2000.0, 60.0],
                device=self.device,
            )
            edge_scales = torch.tensor([3000.0, 3000.0, 10.0], device=self.device)
            x_sl = torch.clamp(x_sl / node_scales, 0.0, 2.0)
            x_sl_e = x_sl_e / edge_scales

        return x_sl, self.edge_index, x_sl_e