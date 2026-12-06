"""Run the planners and display the two trajectory plots."""
import sys
import time
from pathlib import Path
import numpy as np
import matplotlib

if '--save-only' in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

from environment import UAVEnvironment3D
from energy_model import AerodynamicEnergyModel
from astar import EnergyAwareAStar
from milp_optimizer import JointRouteSpeedMILP
from smoothing_qp import ConstrainedQPSmoother
from validation import TrajectoryValidator


def plot_trajectories(env, a_pts, m_pts, final_pts, final_label):
    plots = Path(__file__).resolve().parent / 'plots'
    plots.mkdir(exist_ok=True)
    for final_only in (False, True):
        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection='3d')
        for obs in env.obstacles:
            ax.bar3d(obs.raw_x_min, obs.raw_y_min, obs.raw_z_min,
                     obs.raw_x_max-obs.raw_x_min, obs.raw_y_max-obs.raw_y_min,
                     obs.raw_z_max-obs.raw_z_min, color=obs.color,
                     alpha=0.15, edgecolor=obs.color, linewidth=0.5)
        if not final_only:
            ax.plot(*a_pts.T, 'r--o', label='Energy-aware A*', linewidth=2, markersize=4)
            ax.plot(*m_pts.T, 'b:s', label='Joint MILP', linewidth=2, markersize=4)
        ax.plot(*final_pts.T, 'g-', label=final_label, linewidth=2.8)
        ax.scatter(*env.start_pt, color='black', s=90, marker='o', label='Start', depthshade=False)
        ax.scatter(*env.goal_pt, color='black', s=140, marker='*', label='Goal', depthshade=False)
        ax.set(xlabel='X (m)', ylabel='Y (m)', zlabel='Altitude (m)',
               xlim=env.x_lim, ylim=env.y_lim, zlim=(0, 60))
        ax.view_init(elev=30, azim=-60)
        ax.set_title('Final trajectory' if final_only else 'Trajectory comparison')
        ax.legend(loc='upper left', fontsize=9)
        fig.tight_layout()
        filename = 'final_trajectory.png' if final_only else 'trajectory_comparison.png'
        fig.savefig(plots / filename, dpi=200)
    print(f'Both plots saved in: {plots}')
    if '--save-only' not in sys.argv:
        print('Opening both plot windows. Close the windows to finish.')
        plt.show()
    else:
        plt.close('all')


def main():
    print('Building the 3D environment... ', flush=True)
    env = UAVEnvironment3D(
        x_lim=(0, 250), y_lim=(0, 250), z_layers=[10, 20, 30, 40, 50],
        dx=10.0, dy=10.0, obstacle_density=0.3, d_safe=2.0,
        boundary_margin=5.0, seed=42
    )
    env.start_pt = np.array([18.0, 21.0, 10.0])
    env.goal_pt = np.array([240.0, 240.0, 30.0])
    start_id = env.add_endpoint(env.start_pt)
    goal_id = env.add_endpoint(env.goal_pt)
    print(f'Start: {env.nodes[start_id]}, goal: {env.nodes[goal_id]}')
    energy_model = AerodynamicEnergyModel()
    validator = TrajectoryValidator(env, energy_model, energy_budget=75.0)

    print('Running energy-aware A*... ', flush=True)
    astar_solver = EnergyAwareAStar(env, energy_model)
    a_path, a_energy, a_len, a_time = astar_solver.solve(start_id, goal_id)
    if not a_path:
        print('No route exists on this grid.')
        return
    a_pts = np.array([env.nodes[nid] for nid in a_path])
    a_metrics = validator.validate_trajectory(a_pts, astar_solver.speed_schedule)

    print('Running the route and speed MILP (60 s solver limit)... ', flush=True)
    milp_solver = JointRouteSpeedMILP(env, energy_model, energy_budget=75.0)
    m_path, m_speeds, m_energy, m_len, m_time, m_status = milp_solver.solve(
        start_id, goal_id, time_limit_sec=60)
    if not m_path:
        print(f'No MILP route available. Solver status: {m_status}')
        return
    m_pts = np.array([env.nodes[nid] for nid in m_path])
    m_metrics = validator.validate_trajectory(m_pts, m_speeds)
    if not m_metrics['feasible']:
        raise RuntimeError('The MILP route failed validation.')

    print('Smoothing and checking the trajectory... ', flush=True)
    qp_smoother = ConstrainedQPSmoother(
        lambda_smooth=5.0, lambda_dev=1.0, corridor_radius=4.0, env=env)
    tick = time.perf_counter()
    qp_pts, qp_success = qp_smoother.smooth(m_pts)
    qp_time = time.perf_counter()-tick
    qp_metrics = validator.validate_trajectory(qp_pts, m_speeds)
    bounds_ok = np.max(np.abs(qp_pts-m_pts)) <= qp_smoother.radius+1e-5
    qp_status = qp_smoother.status
    final_label = 'MILP + QP'
    if not qp_success or not qp_metrics['feasible'] or not bounds_ok:
        print('Smoothing failed validation; retaining the checked MILP route.')
        qp_pts, qp_metrics = m_pts.copy(), m_metrics.copy()
        qp_status = 'Fallback to MILP'
        final_label = 'Final path (MILP fallback)'

    rows = [
        ('Estimated energy (Wh)', [a_metrics['total_energy_wh'], m_metrics['total_energy_wh'], qp_metrics['total_energy_wh']]),
        ('Path length (m)', [a_len, m_len, qp_metrics['path_length_m']]),
        ('Planning time (s)', [a_time, m_time, m_time+qp_time]),
        ('Min. clearance (m)', [a_metrics['min_clearance_m'], m_metrics['min_clearance_m'], qp_metrics['min_clearance_m']]),
        ('Smoothness score (m^2)', [a_metrics['smoothness_score'], m_metrics['smoothness_score'], qp_metrics['smoothness_score']])
    ]
    print(f'\n{"Metric":<27}{"Energy-A*":>14}{"Joint MILP":>14}{"MILP + QP":>14}')
    print('-'*69)
    for title, values in rows:
        print(f'{title:<27}' + ''.join(f'{v:>14.4f}' for v in values))
    for title, key in [('Battery <= 75 Wh', 'battery_feasible'), ('Collision-free', 'is_collision_free'),
                       ('All checks passed', 'feasible')]:
        print(f'{title:<27}' + ''.join(f'{"YES" if d[key] else "NO":>14}' for d in (a_metrics,m_metrics,qp_metrics)))
    print(f'\nMILP status: {m_status}; QP status: {qp_status}')
    print('Planning times exclude shared graph/energy setup and validation.')
    print('A* and MILP use the same edge costs; their minimum energies may match.')
    plot_trajectories(env, a_pts, m_pts, qp_pts, final_label)


if __name__ == '__main__':
    main()
