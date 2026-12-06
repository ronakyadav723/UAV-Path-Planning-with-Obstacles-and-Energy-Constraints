"""
environment.py - 3D Environment, Obstacle Generation, and Collision Detection.
"""

import numpy as np
from typing import List, Tuple, Set, Dict

class CuboidObstacle:
    """3D Axis-Aligned Bounding Box (AABB) Obstacle with safety margin and visual properties."""
    def __init__(self, x_min: float, x_max: float, y_min: float, y_max: float, 
                 z_min: float, z_max: float, d_safe: float = 2.0, color: str = '#3498db'):
        # Raw physical dimensions (for visualization)
        self.raw_x_min = x_min
        self.raw_x_max = x_max
        self.raw_y_min = y_min
        self.raw_y_max = y_max
        self.raw_z_min = z_min
        self.raw_z_max = z_max
        
        # Inflated bounds with safety clearance margin (for collision checking)
        self.x_min = x_min - d_safe
        self.x_max = x_max + d_safe
        self.y_min = y_min - d_safe
        self.y_max = y_max + d_safe
        self.z_min = max(0.0, z_min - d_safe)
        self.z_max = z_max + d_safe
        
        # Visual color property
        self.color = color

    def contains_point(self, pt: np.ndarray) -> bool:
        """Check if a 3D point lies inside the inflated obstacle collision box."""
        return (self.x_min <= pt[0] <= self.x_max and
                self.y_min <= pt[1] <= self.y_max and
                self.z_min <= pt[2] <= self.z_max)

    def intersects_segment(self, p1: np.ndarray, p2: np.ndarray) -> bool:
        """Slab method for 3D Line-Segment AABB intersection test."""
        dir_vec = p2 - p1
        t_min, t_max = 0.0, 1.0

        for i in range(3):
            inv_d = 1.0 / dir_vec[i] if abs(dir_vec[i]) > 1e-9 else float('inf')
            if inv_d == float('inf'):
                b_min_val = self.x_min if i == 0 else (self.y_min if i == 1 else self.z_min)
                b_max_val = self.x_max if i == 0 else (self.y_max if i == 1 else self.z_max)
                if p1[i] < b_min_val or p1[i] > b_max_val:
                    return False
            else:
                b_min = self.x_min if i == 0 else (self.y_min if i == 1 else self.z_min)
                b_max = self.x_max if i == 0 else (self.y_max if i == 1 else self.z_max)
                t1 = (b_min - p1[i]) * inv_d
                t2 = (b_max - p1[i]) * inv_d
                t_near = min(t1, t2)
                t_far = max(t1, t2)
                t_min = max(t_min, t_near)
                t_max = min(t_max, t_far)
                if t_min > t_max:
                    return False
        return True

class UAVEnvironment3D:
    def __init__(self, x_lim=(0, 250), y_lim=(0, 250), z_layers=[10, 20, 30, 40, 50],
                 dx=10.0, dy=10.0, obstacle_density=0.3, d_safe=2.0, boundary_margin=5.0, seed=42):
        self.x_lim = x_lim
        self.y_lim = y_lim
        self.z_layers = z_layers
        self.dx = dx
        self.dy = dy
        self.d_safe = d_safe
        self.boundary_margin = boundary_margin  # Keep nodes/obstacles inside outer margin
        
        # Distinct color palette for obstacles
        self.color_palette = [
            '#E74C3C', '#8E44AD', '#3498DB', '#1ABC9C', 
            '#F39C12', '#D35400', '#2ECC71', '#C0392B', 
            '#16A085', '#2980B9', '#9B59B6', '#F1C40F'
        ]
        
        np.random.seed(seed)
        self.obstacles: List[CuboidObstacle] = []
        self._generate_obstacles(obstacle_density)

        self.nodes: Dict[int, np.ndarray] = {}
        self.coord_to_id: Dict[Tuple[int, int, int], int] = {}
        self.adj_list: Dict[int, List[int]] = {}
        self._build_graph()

    def _generate_obstacles(self, density: float):
        num_obstacles = int((self.x_lim[1] * self.y_lim[1]) * density / 400.0)
        for i in range(num_obstacles):
            w, h = np.random.uniform(15, 30), np.random.uniform(15, 30)
            # Ensure obstacles respect outer boundary margins
            x_min = np.random.uniform(self.x_lim[0] + self.boundary_margin + 10, self.x_lim[1] - self.boundary_margin - 40)
            y_min = np.random.uniform(self.y_lim[0] + self.boundary_margin + 10, self.y_lim[1] - self.boundary_margin - 40)
            z_max = np.random.uniform(25, 55)
            
            color = self.color_palette[i % len(self.color_palette)]
            self.obstacles.append(CuboidObstacle(
                x_min, x_min + w, y_min, y_min + h, 0, z_max, 
                d_safe=self.d_safe, color=color
            ))

    def _build_graph(self):
        # Generate grid points strictly within boundary margins
        x_coords = np.arange(self.x_lim[0] + self.boundary_margin, self.x_lim[1] - self.boundary_margin + 1e-5, self.dx)
        y_coords = np.arange(self.y_lim[0] + self.boundary_margin, self.y_lim[1] - self.boundary_margin + 1e-5, self.dy)
        
        node_id = 0
        for ix, x in enumerate(x_coords):
            for iy, y in enumerate(y_coords):
                for iz, z in enumerate(self.z_layers):
                    pt = np.array([x, y, z], dtype=float)
                    if not any(obs.contains_point(pt) for obs in self.obstacles):
                        self.nodes[node_id] = pt
                        self.coord_to_id[(ix, iy, iz)] = node_id
                        self.adj_list[node_id] = []
                        node_id += 1

        # 26-connectivity neighbor setup
        id_to_coord = {v: k for k, v in self.coord_to_id.items()}
        for nid, (ix, iy, iz) in id_to_coord.items():
            p1 = self.nodes[nid]
            for dix in [-1, 0, 1]:
                for diy in [-1, 0, 1]:
                    for diz in [-1, 0, 1]:
                        if dix == 0 and diy == 0 and diz == 0:
                            continue
                        neighbor_key = (ix + dix, iy + diy, iz + diz)
                        if neighbor_key in self.coord_to_id:
                            neighbor_id = self.coord_to_id[neighbor_key]
                            p2 = self.nodes[neighbor_id]
                            # Line-segment collision check
                            if not any(obs.intersects_segment(p1, p2) for obs in self.obstacles):
                                self.adj_list[nid].append(neighbor_id)

    def add_endpoint(self, target_pt):
        target_pt = np.asarray(target_pt, dtype=float)
        if any(obs.contains_point(target_pt) for obs in self.obstacles):
            raise ValueError(f"Endpoint {target_pt} lies inside an obstacle safety margin")
        candidates = sorted(self.nodes, key=lambda n: np.linalg.norm(self.nodes[n] - target_pt))
        for nid in candidates:
            if np.linalg.norm(self.nodes[nid] - target_pt) < 1e-9:
                return nid
        for nid in candidates:
            if not any(obs.intersects_segment(target_pt, self.nodes[nid]) for obs in self.obstacles):
                new_id = len(self.nodes)
                self.nodes[new_id] = target_pt.copy()
                self.adj_list[new_id] = [nid]
                self.adj_list[nid].append(new_id)
                return new_id
        raise ValueError("No safe connection to the grid for the requested endpoint")

    def get_nearest_node(self, target_pt: np.ndarray) -> int:
        best_id = -1
        best_dist = float('inf')
        for nid, pt in self.nodes.items():
            dist = np.linalg.norm(pt - target_pt)
            if dist < best_dist:
                best_dist = dist
                best_id = nid
        return best_id

def segment_box_closest(p, q, lo, hi):
    """Return Euclidean distance and closest points on segment and closed box.

    Squared distance is piecewise quadratic in segment parameter t. Box-face
    crossings partition [0,1]; minimize the quadratic on every interval.
    No sampling and no distance-to-centre approximation.
    """
    p, q, lo, hi = (np.asarray(v, dtype=float) for v in (p, q, lo, hi))
    d = q - p
    breaks = [0., 1.]
    for j in range(3):
        if abs(d[j]) > 1e-15:
            breaks.extend(t for t in ((lo[j]-p[j])/d[j], (hi[j]-p[j])/d[j]) if 0 < t < 1)
    breaks = sorted(set(breaks))
    candidates = list(breaks)
    for a, b in zip(breaks[:-1], breaks[1:]):
        mid = p + ((a+b)/2)*d
        active = (mid < lo) | (mid > hi)
        target = np.where(mid < lo, lo, hi)
        denom = float(d[active] @ d[active])
        if denom > 0:
            t = -float(d[active] @ (p[active]-target[active])) / denom
            candidates.append(float(np.clip(t, a, b)))
    best = None
    for t in candidates:
        on_segment = p + t*d
        on_box = np.clip(on_segment, lo, hi)
        dist = float(np.linalg.norm(on_segment-on_box))
        if best is None or dist < best[0]:
            best = (dist, on_segment, on_box)
    return best

