"""Trajectory checks and comparison metrics."""
import numpy as np
from environment import segment_box_closest


class TrajectoryValidator:
    def __init__(self, env, energy_model, energy_budget=75.0):
        self.env = env
        self.model = energy_model
        self.energy_budget = energy_budget

    def calculate_smoothness_score(self, pts):
        if len(pts) <= 2:
            return 0.0
        differences = pts[2:] - 2*pts[1:-1] + pts[:-2]
        return float(np.mean(np.sum(differences**2, axis=1)))

    def validate_trajectory(self, pts, speeds):
        pts = np.asarray(pts, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2 or not np.all(np.isfinite(pts)):
            raise ValueError("Expected at least two finite 3D waypoints")
        if len(speeds) != len(pts)-1 or any(k not in self.model.speed_options for k in speeds):
            raise ValueError("One valid speed mode is required per segment")
        collision_free = True
        clearance = float('inf')
        energy, length = 0.0, 0.0
        for p1, p2, mode in zip(pts[:-1], pts[1:], speeds):
            for obs in self.env.obstacles:
                if obs.intersects_segment(p1, p2):
                    collision_free = False
                lo = [obs.raw_x_min, obs.raw_y_min, obs.raw_z_min]
                hi = [obs.raw_x_max, obs.raw_y_max, obs.raw_z_max]
                clearance = min(clearance, segment_box_closest(p1, p2, lo, hi)[0])
            edge_energy, _ = self.model.compute_edge_energy(p1, p2, self.model.speed_options[mode])
            energy += edge_energy
            length += np.linalg.norm(p2-p1)
        env = self.env
        bounds_ok = bool(np.all(pts[:, 0] >= env.x_lim[0]-1e-6) and
                         np.all(pts[:, 0] <= env.x_lim[1]+1e-6) and
                         np.all(pts[:, 1] >= env.y_lim[0]-1e-6) and
                         np.all(pts[:, 1] <= env.y_lim[1]+1e-6) and
                         np.all(pts[:, 2] >= min(env.z_layers)-1e-6) and
                         np.all(pts[:, 2] <= max(env.z_layers)+1e-6))
        endpoint_ok = (not hasattr(env, 'start_pt') or
                       (np.allclose(pts[0], env.start_pt, rtol=0, atol=1e-6) and
                        np.allclose(pts[-1], env.goal_pt, rtol=0, atol=1e-6)))
        battery_ok = energy <= self.energy_budget+1e-7
        clearance_ok = clearance >= env.d_safe-1e-6
        return dict(is_collision_free=collision_free, total_energy_wh=float(energy),
                    path_length_m=float(length), min_clearance_m=clearance,
                    smoothness_score=self.calculate_smoothness_score(pts),
                    battery_feasible=battery_ok, bounds_feasible=bounds_ok,
                    endpoints_correct=endpoint_ok,
                    feasible=bool(collision_free and clearance_ok and battery_ok and bounds_ok and endpoint_ok))
