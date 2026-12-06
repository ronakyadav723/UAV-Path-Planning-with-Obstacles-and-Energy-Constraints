"""
energy_model.py - Power model and edge energy costs.
"""

import numpy as np
from typing import Dict, Tuple, List
from environment import UAVEnvironment3D

class AerodynamicEnergyModel:
    def __init__(self, wind_vec: np.ndarray = np.array([2.83, 2.83, 0.0]), # 4 m/s @ 45 deg
                 m_total: float = 1.5, P_hover: float = 180.0,
                 c_parasitic: float = 0.08, eta_climb: float = 0.85):
        self.wind_vec = wind_vec
        self.m_total = m_total
        self.g = 9.81
        self.P_hover = P_hover
        self.c_parasitic = c_parasitic
        self.eta_climb = eta_climb
        self.speed_options = {'Slow': 5.0, 'Medium': 10.0, 'Fast': 15.0}

    def compute_edge_energy(self, p1: np.ndarray, p2: np.ndarray, v_ground: float) -> Tuple[float, float]:
        """Calculates energy (Wh) and time (s) for moving along a 3D directed edge."""
        d_vec = p2 - p1
        d_total = np.linalg.norm(d_vec)
        if d_total < 1e-6:
            return 0.0, 0.0

        unit_dir = d_vec / d_total
        v_g_vec = unit_dir * v_ground
        v_air_vec = v_g_vec - self.wind_vec
        v_air_mag = np.linalg.norm(v_air_vec)

        if v_ground <= 0:
            raise ValueError("Ground speed must be positive")

        # Aerodynamic power components
        P_parasitic = self.c_parasitic * (v_air_mag ** 3)
        v_z = v_g_vec[2]
        P_climb = max(0.0, self.m_total * self.g * v_z / self.eta_climb)
        
        P_total = self.P_hover + P_parasitic + P_climb
        tau = d_total / v_ground
        energy_Wh = (P_total * tau) / 3600.0
        return energy_Wh, tau

    def build_lookup_tables(self, env: UAVEnvironment3D) -> Tuple[Dict[Tuple[int, int, str], float], Dict[Tuple[int, int, str], float]]:
        if getattr(self, "_table_env", None) is env:
            return self._energy_table, self._time_table
        energy_table = {}
        time_table = {}
        
        for u in env.nodes:
            p1 = env.nodes[u]
            for v in env.adj_list[u]:
                p2 = env.nodes[v]
                for mode, v_g in self.speed_options.items():
                    e_Wh, tau = self.compute_edge_energy(p1, p2, v_g)
                    energy_table[(u, v, mode)] = e_Wh
                    time_table[(u, v, mode)] = tau
                    
        self._table_env = env
        self._energy_table, self._time_table = energy_table, time_table
        return energy_table, time_table

    def get_min_energy_per_meter(self) -> float:
        # A bound over every actual graph edge, including endpoint connectors.
        env = self._table_env
        return min(e / np.linalg.norm(env.nodes[v] - env.nodes[u])
                   for (u, v, mode), e in self._energy_table.items())
