# energy_sdn_simulator.py
import argparse
import random
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import heapq
import os

# ------------------------------------------------------------
# 1. BUILD TOPOLOGY
# ------------------------------------------------------------
def build_grid_topology(rows, cols, energy_min, energy_max, seed):
    random.seed(seed)
    G = nx.grid_2d_graph(rows, cols)
    G = nx.convert_node_labels_to_integers(G)

    for u, v in G.edges():
        G[u][v]["energy"] = random.uniform(energy_min, energy_max)
        G[u][v]["weight"] = 1
    return G

# ------------------------------------------------------------
# 2. ALGORITHMS
# ------------------------------------------------------------
def run_dijkstra(G, s, t):
    try:
        path = nx.shortest_path(G, s, t, weight="weight")
        return path
    except:
        return None


def run_greedy(G, s, t):
    current = s
    visited = set([s])
    path = [s]

    while current != t:
        neighbors = list(G.neighbors(current))
        candidates = [(G[current][nbr]["energy"], nbr) for nbr in neighbors if nbr not in visited]
        if not candidates:
            return None

        best_nbr = max(candidates)[1]
        path.append(best_nbr)
        visited.add(best_nbr)
        current = best_nbr
    return path


def run_a_star(G, s, t):
    pq = [(0, s)]
    parent = {s: None}
    g = {s: 0}

    while pq:
        cost, node = heapq.heappop(pq)
        if node == t:
            path = []
            while node:
                path.append(node)
                node = parent[node]
            return path[::-1]

        for nbr in G.neighbors(node):
            new_cost = g[node] + 1 - G[node][nbr]["energy"] * 0.3
            if nbr not in g or new_cost < g[nbr]:
                g[nbr] = new_cost
                priority = new_cost + abs(t - nbr)
                heapq.heappush(pq, (priority, nbr))
                parent[nbr] = node
    return None

# ------------------------------------------------------------
# 3. SIMULATOR
# ------------------------------------------------------------
def simulate(G, flows, mode):
    results = []
    nodes = list(G.nodes())

    for _ in range(flows):
        s, t = random.sample(nodes, 2)

        if mode == "dijkstra":
            path = run_dijkstra(G, s, t)
        elif mode == "greedy":
            path = run_greedy(G, s, t)
        elif mode == "astar":
            path = run_a_star(G, s, t)
        else:
            raise ValueError("Unknown mode")

        if path is None:
            continue

        energy = sum(G[path[i]][path[i + 1]]["energy"] for i in range(len(path) - 1))

        results.append({
            "src": s,
            "dst": t,
            "hops": len(path) - 1,
            "energy": energy,
            "mode": mode
        })

    return pd.DataFrame(results)

# ------------------------------------------------------------
# 4. PLOTTING
# ------------------------------------------------------------
def plot_results(df, outdir):
    if df.empty:
        return

    for metric in ["energy", "hops"]:
        plt.figure()
        df.groupby("mode")[metric].mean().plot(kind="bar")
        plt.title(f"Average {metric} per algorithm")
        plt.ylabel(metric)
        plt.tight_layout()
        plt.savefig(f"{outdir}/{metric}_comparison.png")
        plt.close()

# ------------------------------------------------------------
# 5. MAIN
# ------------------------------------------------------------
def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--flows", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--mode", choices=["dijkstra", "greedy", "astar", "all"], default="all")

    parser.add_argument("--energy-min", type=float, default=1.0)
    parser.add_argument("--energy-max", type=float, default=5.0)

    args, unknown = parser.parse_known_args()
    return args


if __name__== "_main_":
    args = parse_arguments()

    G = build_grid_topology(args.rows, args.cols, args.energy_min, args.energy_max, args.seed)

    outdir = "outputs"
    os.makedirs(outdir, exist_ok=True)

    modes = ["dijkstra", "greedy", "astar"] if args.mode == "all" else [args.mode]

    all_results = []

    for m in modes:
        df = simulate(G, args.flows, m)
        all_results.append(df)

    final_df = pd.concat(all_results, ignore_index=True)

    final_df.to_csv(f"{outdir}/sim_{args.rows}x{args.cols}_seed{args.seed}.csv", index=False)

    plot_results(final_df, outdir)

    print("Simulation complete. Results saved in /outputs/")