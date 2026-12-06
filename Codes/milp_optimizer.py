"""
milp_optimizer.py - Joint Route and Speed Selection via MILP.
"""

import time
import pulp
import numpy as np
from typing import Dict, Tuple, List
from environment import UAVEnvironment3D
from energy_model import AerodynamicEnergyModel

class JointRouteSpeedMILP:
    def __init__(self, env: UAVEnvironment3D, energy_model: AerodynamicEnergyModel, energy_budget: float = 75.0):
        self.env = env
        self.model = energy_model
        self.energy_budget = energy_budget
        self.e_table, self.t_table = energy_model.build_lookup_tables(env)

    def solve(self, start_id: int, goal_id: int, time_limit_sec: int = 60) -> Tuple[List[int], List[str], float, float, float, str]:
        start_time = time.perf_counter()
        prob = pulp.LpProblem("UAV_Joint_Path_Speed_Optimization", pulp.LpMinimize)

        # Build feasible edges list
        directed_edges = []
        for u in self.env.nodes:
            for v in self.env.adj_list[u]:
                directed_edges.append((u, v))

        speed_modes = list(self.model.speed_options.keys())

        # Decision Variables
        x = pulp.LpVariable.dicts("edge", directed_edges, cat=pulp.LpBinary)
        y = pulp.LpVariable.dicts("speed", [(u, v, k) for u, v in directed_edges for k in speed_modes], cat=pulp.LpBinary)

        # Objective Function: Minimize Total Estimated Energy (Wh)
        prob += pulp.lpSum([self.e_table[(u, v, k)] * y[(u, v, k)] 
                            for u, v in directed_edges for k in speed_modes])

        incoming = {nid: [] for nid in self.env.nodes}
        for u, v in directed_edges:
            incoming[v].append(u)

        # Constraint 1: Flow Conservation
        for nid in self.env.nodes:
            out_flow = pulp.lpSum([x[(nid, v)] for v in self.env.adj_list[nid]])
            in_flow = pulp.lpSum(x[(u, nid)] for u in incoming[nid])

            if nid == start_id:
                prob += (out_flow - in_flow == 1), f"Flow_Start_{nid}"
            elif nid == goal_id:
                prob += (out_flow - in_flow == -1), f"Flow_Goal_{nid}"
            else:
                prob += (out_flow - in_flow == 0), f"Flow_Bal_{nid}"

        # Constraint 2: Route & Speed Coupling
        for u, v in directed_edges:
            prob += (pulp.lpSum([y[(u, v, k)] for k in speed_modes]) == x[(u, v)]), f"Coupl_{u}_{v}"

        # Constraint 3: Hard Planning Energy Budget
        prob += (pulp.lpSum([self.e_table[(u, v, k)] * y[(u, v, k)] 
                             for u, v in directed_edges for k in speed_modes]) <= self.energy_budget), "Energy_Budget"

        # Solve MILP
        solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit_sec, threads=1, gapRel=0)
        if not solver.available():
            raise RuntimeError("CBC was not found. Install the packages in requirements.txt.")
        prob.solve(solver)

        status_str = pulp.LpStatus[prob.status]
        exec_time = time.perf_counter() - start_time

        if prob.sol_status == pulp.LpSolutionIntegerFeasible:
            status_str = "Feasible (time limit; optimality not proved)"
        if prob.sol_status not in (pulp.LpSolutionOptimal, pulp.LpSolutionIntegerFeasible):
            return [], [], float('inf'), 0.0, exec_time, status_str

        # Check route extraction instead of silently overwriting branches.
        selected = [(u, v) for u, v in directed_edges if pulp.value(x[(u, v)]) > 0.5]
        active_edges = {}
        for u, v in selected:
            if u in active_edges:
                raise RuntimeError("MILP returned a branched route")
            active_edges[u] = v
        path = [start_id]
        curr = start_id
        visited = {start_id}

        while curr in active_edges:
            nxt = active_edges[curr]
            path.append(nxt)
            if nxt in visited:
                raise RuntimeError("MILP returned a cycle")
            visited.add(nxt)
            curr = nxt

        if path[-1] != goal_id or len(selected) != len(path)-1:
            raise RuntimeError("MILP returned an incomplete or disconnected route")

        speeds = []
        for i in range(len(path)-1):
            u, v = path[i], path[i+1]
            chosen_k = None
            for k in speed_modes:
                if pulp.value(y[(u, v, k)]) > 0.5:
                    chosen_k = k
                    break
            if chosen_k is None:
                raise RuntimeError("No speed selected for an active edge")
            speeds.append(chosen_k)

        total_energy = pulp.value(prob.objective)
        route_energy = sum(self.e_table[(u, v, k)] for u, v, k in zip(path[:-1], path[1:], speeds))
        if not np.isclose(total_energy, route_energy, rtol=1e-6, atol=1e-7):
            raise RuntimeError("Route energy does not match the MILP objective")
        path_len = sum(np.linalg.norm(self.env.nodes[path[i+1]] - self.env.nodes[path[i]]) 
                       for i in range(len(path)-1))

        exec_time = time.perf_counter() - start_time
        return path, speeds, total_energy, path_len, exec_time, status_str