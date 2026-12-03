import heapq

# 1. Define the 5-node network connectivity and link properties
num_nodes = 5
undirected_links = [
    (0, 1, 3000.0, 2500.0, 4.8),
    (0, 2, 3000.0, 3000.0, 4.8),
    (1, 3, 2000.0, 1600.0, 1.8),
    (2, 4, 2000.0, 2000.0, 1.8),
    (3, 4, 2000.0, 1800.0, 1.8),
]

adj = {i: [] for i in range(num_nodes)}
link_state = {}
for u, v, max_bw, rem_bw, delay in undirected_links:
    adj[u].append(v)
    adj[v].append(u)
    link_state[(min(u, v), max(u, v))] = {
        "max_bw": max_bw,
        "rem_bw": rem_bw,
        "delay": delay,
    }


def trace_shortest_paths(src_node: int):
    # Initialize arrays
    delays = [float("inf")] * num_nodes
    bottleneck_bw = [0.0] * num_nodes

    delays[src_node] = 0.0
    bottleneck_bw[src_node] = 3000.0

    # Priority queue stores tuples: (cumulative_delay, node_id)
    pq = [(0.0, src_node)]

    print(f"=== INITIAL STATE (Starting from Node {src_node}) ===")
    print(f"  pq:            {pq}")
    print(f"  delays:        {delays}")
    print(f"  bottleneck_bw: {bottleneck_bw}\n")

    step = 0
    while pq:
        step += 1
        print(f"--- ITERATION {step} ---")
        print(f"  Heap before pop: {pq}")

        # Pop the node with the smallest cumulative delay
        curr_delay, u = heapq.heappop(pq)
        print(f"  Popped: node {u} with curr_delay = {curr_delay:.1f} ms")

        if curr_delay > delays[u]:
            print(f"  [SKIP] Stale entry ({curr_delay:.1f} > {delays[u]:.1f})\n")
            continue

        print(f"  Neighbors of Node {u}: {adj[u]}")
        for v in adj[u]:
            link = link_state[(min(u, v), max(u, v))]
            new_delay = round(curr_delay + link["delay"], 2)
            print(f"    -> Checking neighbor {v} (link delay={link['delay']} ms, link rem_bw={link['rem_bw']} Mbps):")
            print(f"       Candidate delay = {curr_delay:.1f} + {link['delay']} = {new_delay:.1f} ms (current best: {delays[v]})")

            if new_delay < delays[v]:
                old_delay = delays[v]
                delays[v] = new_delay
                bottleneck_bw[v] = min(bottleneck_bw[u], link["rem_bw"])
                heapq.heappush(pq, (new_delay, v))
                print(f"       [UPDATE] Improved Node {v}! {old_delay} -> {new_delay:.1f} ms | bottleneck_bw[{v}] = {bottleneck_bw[v]}")
                print(f"       Pushed ({new_delay:.1f}, {v}) to heap.")
            else:
                print(f"       [NO CHANGE] {new_delay:.1f} >= {delays[v]}")

        print(f"  End of Iteration {step} State:")
        print(f"    pq:            {pq}")
        print(f"    delays:        {delays}")
        print(f"    bottleneck_bw: {bottleneck_bw}\n")

    print("=== FINAL RESULTS ===")
    print(f"  delays:        {delays}")
    print(f"  bottleneck_bw: {bottleneck_bw}")


if __name__ == "__main__":
    # Trace from Node 3 (where RU is placed in our Cloud Gaming example)
    trace_shortest_paths(src_node=3)