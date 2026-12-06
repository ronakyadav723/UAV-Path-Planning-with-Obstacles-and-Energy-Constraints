"""
astar.py - Energy-Aware Graph Search Baseline.
"""

import heapq
import time
import numpy as np
from typing import Dict, Tuple, List
from environment import UAVEnvironment3D
from energy_model import AerodynamicEnergyModel

class EnergyAwareAStar:
    def __init__(self, env: UAVEnvironment3D, energy_model: AerodynamicEnergyModel):
        self.env = env
        self.model = energy_model
        self.e_table, self.t_table = energy_model.build_lookup_tables(env)
        self.e_min_per_m = energy_model.get_min_energy_per_meter()

    def solve(self, start_id: int, goal_id: int) -> Tuple[List[int], float, float, float]:
        start_time = time.perf_counter()
        goal_pt = self.env.nodes[goal_id]
        self.speed_schedule = []

        open_set = []
        # Item: (f_score, g_score, current_node)
        heapq.heappush(open_set, (0.0, 0.0, start_id))

        came_from: Dict[int, int] = {}
        g_score: Dict[int, float] = {nid: float('inf') for nid in self.env.nodes}
        g_score[start_id] = 0.0

        while open_set:
            _, current_g, u = heapq.heappop(open_set)

            if current_g > g_score[u]:
                continue

            if u == goal_id:
                # Reconstruct path
                path = [u]
                while u in came_from:
                    u = came_from[u]
                    path.append(u)
                path.reverse()
                self.speed_schedule = [
                    min(self.model.speed_options, key=lambda k: self.e_table[(a, b, k)])
                    for a, b in zip(path[:-1], path[1:])
                ]
                
                exec_time = time.perf_counter() - start_time
                path_len = sum(np.linalg.norm(self.env.nodes[path[i+1]] - self.env.nodes[path[i]]) 
                               for i in range(len(path)-1))
                return path, current_g, path_len, exec_time

            if current_g > g_score[u]:
                continue

            for v in self.env.adj_list[u]:
                # Choose lowest energy option among discrete speed choices for edge (u,v)
                best_edge_e = min(self.e_table[(u, v, mode)] for mode in self.model.speed_options)
                tentative_g = current_g + best_edge_e

                if tentative_g < g_score[v]:
                    came_from[v] = u
                    g_score[v] = tentative_g
                    dist_to_goal = np.linalg.norm(self.env.nodes[v] - goal_pt)
                    h_score = self.e_min_per_m * dist_to_goal
                    heapq.heappush(open_set, (tentative_g + h_score, tentative_g, v))

        return [], float('inf'), 0.0, time.perf_counter() - start_time