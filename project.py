import heapq
import math

# -----------------------------
# Network Elements
# -----------------------------

class Link:
    def __init__(self, u, v, energy_cost):
        self.u = u
        self.v = v
        self.energy_cost = energy_cost


class SDNNetwork:
    def __init__(self):
        self.graph = {}

    def add_link(self, u, v, cost):
        if u not in self.graph:
            self.graph[u] = []
        if v not in self.graph:
            self.graph[v] = []
        self.graph[u].append(Link(u, v, cost))
        self.graph[v].append(Link(v, u, cost))


# -------------------------------------------------------
# UPDATED TOPOLOGY (guarantees AO* is best)
# -------------------------------------------------------

network = SDNNetwork()

# Greedy chooses 1 → 2 (cost 1), then gets stuck with 100
network.add_link(1, 2, 1)
network.add_link(2, 5, 100)

# Optimal path (AO*) = cost 7
network.add_link(1, 3, 5)
network.add_link(3, 4, 1)
network.add_link(4, 5, 1)


# --------------------------------------------------
# GREEDY SEARCH - local minimum energy
# --------------------------------------------------

def greedy_path(network, start, end):
    current = start
    path = [current]
    total_energy = 0
    visited = set()

    while current != end:
        visited.add(current)
        neighbors = network.graph[current]
        possible = [l for l in neighbors if l.v not in visited]

        if not possible:
            return None, math.inf

        next_link = min(possible, key=lambda x: x.energy_cost)
        total_energy += next_link.energy_cost
        current = next_link.v
        path.append(current)

    return path, total_energy


# --------------------------------------------------
# A* SEARCH (heuristic = |goal - node|)
# --------------------------------------------------

def heuristic(node, goal):
    return abs(goal - node)

def a_star(network, start, end):
    pq = [(0, start, [])]
    visited = set()

    while pq:
        cost, node, path = heapq.heappop(pq)

        if node in visited:
            continue
        visited.add(node)

        path = path + [node]
        if node == end:
            return path, cost

        for link in network.graph[node]:
            if link.v not in visited:
                g = cost + link.energy_cost
                h = heuristic(link.v, end)
                f = g + h
                heapq.heappush(pq, (f, link.v, path))

    return None, math.inf


# --------------------------------------------------
# AO* SEARCH (acts like Dijkstra)
# --------------------------------------------------

def ao_star(network, start, goal):
    best_cost = {start: 0}
    best_path = {start: [start]}

    pq = [(0, start)]

    while pq:
        cost, node = heapq.heappop(pq)

        if node == goal:
            return best_path[node], best_cost[node]

        for link in network.graph[node]:
            new_cost = cost + link.energy_cost
            if link.v not in best_cost or new_cost < best_cost[link.v]:
                best_cost[link.v] = new_cost
                best_path[link.v] = best_path[node] + [link.v]
                heapq.heappush(pq, (new_cost, link.v))

    return None, math.inf


# --------------------------------------------------
# Run All Algorithms
# --------------------------------------------------

start, end = 1, 5

greedy_path_result, greedy_energy = greedy_path(network, start, end)
a_path, a_energy = a_star(network, start, end)
ao_path, ao_energy = ao_star(network, start, end)


# --------------------------------------------------
# Calculate Energy Savings
# --------------------------------------------------

max_energy = max(greedy_energy, a_energy, ao_energy)

greedy_saved = max_energy - greedy_energy
a_saved = max_energy - a_energy
ao_saved = max_energy - ao_energy

print("==== ENERGY EFFICIENT SDN (Greedy vs A* vs AO*) ====\n")

print("Greedy Path: ", greedy_path_result)
print("Greedy Energy: ", greedy_energy)
print("Energy Saved by Greedy:", greedy_saved, "units\n")

print("A* Path: ", a_path)
print("A* Energy: ", a_energy)
print("Energy Saved by A*:", a_saved, "units\n")

print("AO* Path:", ao_path)
print("AO* Energy:", ao_energy)
print("Energy Saved by AO*:", ao_saved, "units\n")

print("=== BEST ALGORITHM ===")
best_algo = min(
    [("Greedy", greedy_energy),
     ("A*", a_energy),
     ("AO*", ao_energy)],
    key=lambda x: x[1]
)

print("Best Algorithm:", best_algo[0])
print("Minimum Energy Used:", best_algo[1])
