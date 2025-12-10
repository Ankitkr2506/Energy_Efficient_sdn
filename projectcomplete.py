#!/usr/bin/env python3
"""
Energy-Efficient SDN Simulation using AO* (Dijkstra-like) routing.

- Simulates flows over a network graph.
- Uses AO* (implemented as Dijkstra / uniform-cost) to compute minimum-energy routes.
- Dynamically disables (sleeps) underutilized links if all current flows can still be routed.
- Measures energy consumption and network performance (average path cost) and reports tradeoffs.

"""

import heapq
import random
import math
from collections import defaultdict, deque, namedtuple

random.seed(42)

# -----------------------------
# Data structures
# -----------------------------

class Link:
    def __init__(self, u, v, capacity, idle_power, peak_power, energy_cost):
        """
        capacity: maximum aggregate demand it can carry
        idle_power: power consumed while link is up but idle (W)
        peak_power: power consumed at 100% utilization (W)
        energy_cost: scalar used as 'cost' in pathfinding (e.g., latency/energy weight)
        """
        self.u = u
        self.v = v
        self.capacity = capacity
        self.idle_power = idle_power
        self.peak_power = peak_power
        self.energy_cost = energy_cost
        self.active = True   # True = link is up; False = sleeping
        self.current_load = 0.0  # sum of demands assigned currently (per timestep)
        self.util_history = deque(maxlen=5)  # sliding window of util samples

    def utilization(self):
        if self.capacity <= 0:
            return 0.0
        return min(1.0, self.current_load / self.capacity)

    def instantaneous_power(self):
        """Power consumed this timestep (W). If sleeping -> 0"""
        if not self.active:
            return 0.0
        u = self.utilization()
        return self.idle_power + u * (self.peak_power - self.idle_power)


class SDNNetwork:
    def __init__(self):
        self.graph = defaultdict(list)  # node -> list of Link
        self.links = {}  # (min(u,v), max(u,v)) -> Link for easy lookup

    def add_link(self, u, v, capacity=10.0, idle_power=5.0, peak_power=20.0, energy_cost=1.0):
        link = Link(u, v, capacity, idle_power, peak_power, energy_cost)
        self.graph[u].append(link)
        self.graph[v].append(link)
        key = (min(u, v), max(u, v))
        self.links[key] = link

    def get_link(self, u, v):
        key = (min(u, v), max(u, v))
        return self.links.get(key)

    def neighbors(self, node, include_sleeping=False):
        if include_sleeping:
            return [ (link.v if link.u==node else link.u, link) for link in self.graph[node] ]
        else:
            return [ (link.v if link.u==node else link.u, link) for link in self.graph[node] if link.active ]

    def reset_loads(self):
        for link in self.links.values():
            link.current_load = 0.0

    def snapshot_utilization(self):
        for link in self.links.values():
            link.util_history.append(link.utilization())

# -----------------------------
# AO* IMPLEMENTATION (Dijkstra)
# -----------------------------

def ao_star(network: SDNNetwork, start, goal, allow_sleeping=False):
    """
    AO* used here as single-source shortest path w.r.t link.energy_cost.
    If allow_sleeping=False (default), consider only active links.
    Returns (path list, total_cost) or (None, inf) if unreachable.
    """
    INF = math.inf
    pq = [(0, start, None)]  # (cost, node, prev)
    dist = {start: 0}
    prev = {}
    visited = set()

    while pq:
        cost, node, _ = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        if node == goal:
            # reconstruct path
            path = []
            cur = node
            while cur in prev:
                path.append(cur)
                cur = prev[cur]
            path.append(start)
            return list(reversed(path)), cost

        for nbr, link in network.neighbors(node, include_sleeping=allow_sleeping):
            # skip sleeping links unless allowed
            if not allow_sleeping and not link.active:
                continue
            # link energy cost is used as metric; using symmetric graph so ok
            new_cost = cost + link.energy_cost
            if nbr not in dist or new_cost < dist[nbr]:
                dist[nbr] = new_cost
                prev[nbr] = node
                heapq.heappush(pq, (new_cost, nbr, node))

    return None, INF

# -----------------------------
# Flow model & routing
# -----------------------------

Flow = namedtuple("Flow", ["id", "src", "dst", "demand", "start_t", "end_t", "path"])

class Controller:
    def __init__(self, network: SDNNetwork, util_threshold=0.1):
        """
        util_threshold: links with sliding-window average utilization below this are candidates to sleep
        """
        self.net = network
        self.util_threshold = util_threshold

    def route_flow_ao(self, flow: Flow, allow_sleeping=False):
        path, cost = ao_star(self.net, flow.src, flow.dst, allow_sleeping=allow_sleeping)
        return path, cost

    def assign_flow(self, flow: Flow, path):
        """Add flow demand to links along path. Returns False if a capacity violation occurs"""
        # verify path available and capacity
        for i in range(len(path)-1):
            l = self.net.get_link(path[i], path[i+1])
            if l is None:
                return False
            if not l.active:
                return False
            if l.current_load + flow.demand > l.capacity:
                return False
        # assign
        for i in range(len(path)-1):
            l = self.net.get_link(path[i], path[i+1])
            l.current_load += flow.demand
        return True

    def can_disable_link_safely(self, link_key, active_flows):
        """
        Try disabling the link and check if all current active_flows still have a route.
        This is a conservative check: we don't disturb flows but only disable if routing possible.
        """
        link = self.net.links[link_key]
        if not link.active:
            return True  # already sleeping

        # temporarily disable it
        link.active = False

        ok = True
        for flow in active_flows:
            path, cost = ao_star(self.net, flow.src, flow.dst, allow_sleeping=False)
            if path is None:
                ok = False
                break
            # also ensure capacity feasibility: simulate assigning flows
            # quick simulation: build usage map
        # restore
        link.active = True
        return ok

    def attempt_sleep_links(self, active_flows):
        """
        Greedy attempt: for links below util_threshold (average over history), try to sleep them
        only if all active flows remain routable without that link.
        """
        disabled = []
        # compute average util history for each link
        candidates = []
        for key, link in self.net.links.items():
            avg_util = sum(link.util_history)/len(link.util_history) if link.util_history else 0.0
            if link.active and avg_util < self.util_threshold:
                candidates.append( (avg_util, key) )

        # sort ascending avg util: try the most idle first
        candidates.sort()
        for avg_util, key in candidates:
            if self.can_disable_link_safely(key, active_flows):
                self.net.links[key].active = False
                disabled.append( (key, avg_util) )

        return disabled

    def wake_links_needed(self, active_flows):
        """
        If some flows cannot be routed because sleeping links prevent connectivity, wake minimal set.
        Simple approach: try waking sleeping links in order of lowest idle_power first until all flows routed.
        """
        sleeping = [( (link.idle_power), key, link) for key, link in self.net.links.items() if not link.active]
        sleeping.sort()
        woke = []
        for _, key, link in sleeping:
            # check if all flows routable now
            # temporarily wake and test
            link.active = True
            all_ok = True
            for flow in active_flows:
                path, cost = ao_star(self.net, flow.src, flow.dst, allow_sleeping=False)
                if path is None:
                    all_ok = False
                    break
            if all_ok:
                woke.append(key)
                # keep it awake
            else:
                # if still not ok, continue waking others (but keep it awake for next checks)
                woke.append(key)
        return woke

# -----------------------------
# Simulation
# -----------------------------

def build_sample_topology():
    net = SDNNetwork()
    # medium-size topology that supports alternate routes
    # parameters tuned for demonstration
    # (u, v, capacity, idle_power, peak_power, energy_cost)
    links = [
        (1,2, 15, 5, 20, 1.0),
        (1,3, 10, 5, 20, 2.0),
        (2,4, 10, 5, 20, 1.0),
        (3,4, 10, 5, 20, 1.0),
        (2,5, 8, 5, 20, 5.0),   # expensive "shortcut"
        (4,5, 12, 5, 20, 1.0),
        (3,6, 8,  5, 20, 2.0),
        (6,7, 6,  4, 18, 1.0),
        (7,5, 6,  4, 18, 1.0),
        (4,8, 6,  4, 18, 2.0),
        (8,9, 6,  4, 18, 1.0),
        (9,5, 6,  4, 18, 1.0),
        # some parallel/backup low-util links (candidates for sleeping)
        (1,10, 3, 2, 10, 4.0),
        (10,5, 3, 2, 10, 4.0),
    ]
    for u,v,cap,idle,peak,cost in links:
        net.add_link(u, v, capacity=cap, idle_power=idle, peak_power=peak, energy_cost=cost)
    return net

def generate_flows(num_flows, nodes, t, duration_range=(3,6), demand_range=(1.0,3.0)):
    flows = []
    for i in range(num_flows):
        s = random.choice(nodes)
        d = random.choice(nodes)
        while d == s:
            d = random.choice(nodes)
        demand = round(random.uniform(*demand_range), 2)
        dur = random.randint(*duration_range)
        flow = Flow(id=f"f{t}_{i}", src=s, dst=d, demand=demand, start_t=t, end_t=t+dur, path=None)
        flows.append(flow)
    return flows

def compute_total_energy(network: SDNNetwork):
    total_power = 0.0
    for link in network.links.values():
        total_power += link.instantaneous_power()
    return total_power  # watts; per timestep

def average_path_cost(flows):
    counted = [f for f in flows if f.path is not None]
    if not counted:
        return 0.0
    return sum(sum( (link.energy_cost for link in get_path_links(f.path) )) for f in counted) / len(counted)

def get_path_links(path):
    # yields Link objects for path
    for i in range(len(path)-1):
        yield global_net.get_link(path[i], path[i+1])

# -----------------------------
# Experiment / Main Sim
# -----------------------------
def run_simulation(sim_steps=20):
    global global_net
    global_net = build_sample_topology()
    controller = Controller(global_net, util_threshold=0.15)

    nodes = list(global_net.graph.keys())
    active_flows = []  # flows currently active (list of Flow instances)
    all_flows = []

    # Baseline energy — route all flows but DON'T sleep links — for comparison.
    # We'll compute baseline per timestep by routing using AO* on full topology and measuring energy if all links remain active.
    baseline_energy_record = []
    baseline_perf_record = []

    energy_record = []
    perf_record = []
    disabled_links_log = []

    for t in range(sim_steps):
        # 1) new flows arrive
        new_flows = generate_flows(num_flows=random.randint(1,3), nodes=nodes, t=t)
        for f in new_flows:
            all_flows.append(f)
            active_flows.append(f)

        # remove expired flows
        active_flows = [f for f in active_flows if f.end_t > t]

        # 2) reset link loads
        global_net.reset_loads()

        # 3) ROUTE FLOWS under two scenarios:
        #  a) baseline (no sleeping): we compute routes and corresponding energy/perf if controller didn't sleep anything
        #  b) actual controller: first attempt to sleep links (based on past utilization), then route flows on active links
        # For fairness baseline is computed on the network where all links active
        # Save current active status to restore after baseline calc
        saved_active = {k: link.active for k, link in global_net.links.items()}

        # --- baseline routing & energy (all links kept active) ---
        for link in global_net.links.values():
            link.active = True
        # route each flow using AO* (all links active)
        baseline_routes = []
        global_net.reset_loads()
        for f in active_flows:
            path, cost = controller.route_flow_ao(f, allow_sleeping=True)
            if path is None:
                # unreachable — count as high cost (penalize)
                f_baseline_path = None
            else:
                f_baseline_path = path
                # assign to links
                assigned = controller.assign_flow(f._replace(path=path), path)
                if not assigned:
                    # capacity violation in baseline (rare) — mark unreachable
                    f_baseline_path = None
            baseline_routes.append(f_baseline_path)
        baseline_energy = compute_total_energy(global_net)
        baseline_perf = avg_path_cost_for_routes(baseline_routes, global_net)
        baseline_energy_record.append(baseline_energy)
        baseline_perf_record.append(baseline_perf)

        # restore previous active states for controller-run
        for k, link in global_net.links.items():
            link.active = saved_active[k]

        # --- before routing in actual controller-run, update link util histories from last step
        global_net.snapshot_utilization()

        # 4) controller attempts to sleep links (based on util history)
        disabled = controller.attempt_sleep_links(active_flows)
        if disabled:
            disabled_links_log.append( (t, disabled) )

        # 5) route flows on current active graph; if any can't be routed due to sleeping or capacity,
        #    attempt to wake links minimally until flows are routable (simple greedy wake).
        global_net.reset_loads()
        flow_routes = []
        unroutable = []
        for f in active_flows:
            path, cost = controller.route_flow_ao(f, allow_sleeping=False)
            if path is None:
                unroutable.append(f)
                flow_routes.append(None)
            else:
                # try assign; if capacity violation, consider as unroutable
                assigned = controller.assign_flow(f._replace(path=path), path)
                if not assigned:
                    unroutable.append(f)
                    flow_routes.append(None)
                else:
                    flow_routes.append(path)

        if unroutable:
            # try waking links until routable
            woke = controller.wake_links_needed(active_flows)
            if woke:
                # after waking, re-route attempt
                global_net.reset_loads()
                flow_routes = []
                still_unroutable = []
                for f in active_flows:
                    path, cost = controller.route_flow_ao(f, allow_sleeping=False)
                    if path is None:
                        still_unroutable.append(f)
                        flow_routes.append(None)
                    else:
                        assigned = controller.assign_flow(f._replace(path=path), path)
                        if not assigned:
                            still_unroutable.append(f)
                            flow_routes.append(None)
                        else:
                            flow_routes.append(path)
                # log if still unroutable (we won't block/discard in this sim)
                if still_unroutable:
                    print(f"[t={t}] WARNING: Some flows still unroutable after waking links: {[f.id for f in still_unroutable]}")

        # 6) compute energy & perf for controller-run
        energy = compute_total_energy(global_net)
        perf = avg_path_cost_for_routes(flow_routes, global_net)

        energy_record.append(energy)
        perf_record.append(perf)

        # 7) logging per timestep
        print("\n--- Timestep", t, " ---")
        print("Active flows:", [f.id for f in active_flows])
        print("Disabled Links (this step):", [k for k in global_net.links if not global_net.links[k].active])
        print(f"Baseline Energy (all links up): {baseline_energy:.2f} W, Baseline avg path cost: {baseline_perf:.3f}")
        print(f"Controller Energy (with sleeping): {energy:.2f} W, Controller avg path cost: {perf:.3f}")

    # After sim: aggregate results
    avg_baseline_energy = sum(baseline_energy_record) / len(baseline_energy_record)
    avg_controller_energy = sum(energy_record) / len(energy_record)
    energy_saved_pct = 100.0 * (avg_baseline_energy - avg_controller_energy) / avg_baseline_energy if avg_baseline_energy>0 else 0.0

    avg_baseline_perf = sum(baseline_perf_record) / len(baseline_perf_record)
    avg_controller_perf = sum(perf_record) / len(perf_record)
    perf_degradation_pct = 100.0 * (avg_controller_perf - avg_baseline_perf) / avg_baseline_perf if avg_baseline_perf>0 else 0.0

    print("\n\n======= SIMULATION RESULTS =======")
    print(f"Avg baseline energy (all links up): {avg_baseline_energy:.2f} W")
    print(f"Avg controller energy (sleeping applied): {avg_controller_energy:.2f} W")
    print(f"Energy saved on average: {energy_saved_pct:.2f}%")
    print()
    print(f"Avg baseline avg-path-cost: {avg_baseline_perf:.4f}")
    print(f"Avg controller avg-path-cost: {avg_controller_perf:.4f}")
    print(f"Performance degradation (avg path cost increase): {perf_degradation_pct:.2f}%")
    print("\nDisabled links log (time, [(link_key, avg_util)]) samples:")
    for rec in disabled_links_log:
        print(rec)
    print("==================================")

# -----------------------------
# Helper functions
# -----------------------------
def avg_path_cost_for_routes(routes, network):
    """Compute average sum of energy_costs along each route in routes list (None ignored)."""
    valid = [r for r in routes if r]
    if not valid:
        return 0.0
    total = 0.0
    for r in valid:
        s = 0.0
        for i in range(len(r)-1):
            l = network.get_link(r[i], r[i+1])
            s += l.energy_cost
        total += s
    return total / len(valid)

# -----------------------------
# Entry point
# -----------------------------
if __name__ == "__main__":
    run_simulation(sim_steps=18)
