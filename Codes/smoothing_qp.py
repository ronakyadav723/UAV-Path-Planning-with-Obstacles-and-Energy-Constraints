"""
smoothing_qp.py - Safe Corridor Constrained QP Trajectory Smoothing.
"""

import cvxpy as cp
import numpy as np
from typing import Tuple
from environment import segment_box_closest

class ConstrainedQPSmoother:
    def __init__(self, lambda_smooth: float = 5.0, lambda_dev: float = 1.0, corridor_radius: float = 4.0, env=None):
        self.lambda_s = lambda_smooth
        self.lambda_d = lambda_dev
        self.radius = corridor_radius
        self.env = env
        self.status = "Not run"

    def smooth(self, path_pts: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        path_pts: (N, 3) matrix of reference waypoints from MILP route.
        """
        N = len(path_pts)
        if N <= 2:
            self.status = "Not needed"
            return path_pts, True

        P = cp.Variable((N, 3))
        obj_terms = []

        # 1. Smoothness Objective: sum of squared 2nd-order differences
        for i in range(1, N - 1):
            diff2 = P[i+1] - 2*P[i] + P[i-1]
            obj_terms.append(self.lambda_s * cp.sum_squares(diff2))

        # 2. Deviation Objective: sum of squared distance from reference
        for i in range(1, N - 1):
            obj_terms.append(self.lambda_d * cp.sum_squares(P[i] - path_pts[i]))

        objective = cp.Minimize(cp.sum(obj_terms))

        # 3. Fixed Start/Goal & Tight Safe Corridor Bounding Constraints
        constraints = [
            P[0] == path_pts[0],         # Fixed Start
            P[N-1] == path_pts[N-1]      # Fixed Goal
        ]

        for i in range(1, N - 1):
            # Strict box corridor around each verified MILP waypoint
            constraints.append(P[i] >= path_pts[i] - self.radius)
            constraints.append(P[i] <= path_pts[i] + self.radius)

        if self.env is not None:
            env = self.env
            constraints += [P[:, 0] >= env.x_lim[0], P[:, 0] <= env.x_lim[1],
                            P[:, 1] >= env.y_lim[0], P[:, 1] <= env.y_lim[1],
                            P[:, 2] >= min(env.z_layers), P[:, 2] <= max(env.z_layers)]
            # Bounds alone do not prevent corner cutting. A separating plane
            # for each reference segment/box keeps both new endpoints safe.
            for i in range(N-1):
                for obs in env.obstacles:
                    lo = np.array([obs.x_min, obs.y_min, obs.z_min])
                    hi = np.array([obs.x_max, obs.y_max, obs.z_max])
                    distance, on_segment, on_box = segment_box_closest(path_pts[i], path_pts[i+1], lo, hi)
                    if distance <= 1e-9:
                        self.status = "Unsafe reference"
                        return path_pts.copy(), False
                    normal = (on_segment-on_box)/distance
                    offset = normal @ on_box + min(1e-5, distance/2)
                    constraints += [P[i] @ normal >= offset, P[i+1] @ normal >= offset]

        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.OSQP, eps_abs=1e-8, eps_rel=1e-8,
                       max_iter=100000, polishing=True, verbose=False)
        except cp.error.SolverError:
            self.status = "Solver failed"
            return path_pts.copy(), False
        self.status = str(prob.status)

        if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            result = P.value.copy()
            result[0], result[-1] = path_pts[0], path_pts[-1]
            return result, True
        else:
            return path_pts, False
