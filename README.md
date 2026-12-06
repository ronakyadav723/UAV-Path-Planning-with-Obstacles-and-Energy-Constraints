# UAV Path Planning with Obstacles and Energy Constraints

This project compares energy-aware A*, a route-and-speed MILP, and QP path smoothing in a 3D obstacle environment for a point UAV with various wind ,obstacle and energy constraints.

## Run on Windows  

Use Python 3.12 or 3.13 from python.org. During installation, select **Add Python to PATH**. If Python is already installed, check it with `python --version`.

1. Extract the ZIP. Open the extracted `UAV_Project` folder containing `main.py`.
2. Click the File Explorer address bar, type `cmd`, and press Enter. This opens a terminal in the correct folder.
3. Run these commands, one at a time:

```bat
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Package installation needs an internet connection. The specified PuLP package includes CBC on supported Windows systems; no separate solver installation or environment activation is needed.

On later runs, only the last command is needed:

```bat
.venv\Scripts\python main.py
```

## What to expect

The terminal prints progress followed by a table of energy, path length, planning time, obstacle clearance, and smoothness. Graph construction and optimization take some time. The CBC solver has a 60-second limit.

Two plot windows then open:

- **Trajectory comparison:** A*, MILP, and the final smoothed path.
- **Final trajectory:** the final path with obstacles, start, and goal.

Both figures also save in a `plots` folder as `trajectory_comparison.png` and `final_trajectory.png`. Rotate or zoom the plot windows to inspect the routes. Close both windows to finish.

To save the images without opening windows, for example on a server:

```bat
.venv\Scripts\python main.py --save-only
```

If `python` is not recognised, reopen the terminal after installing Python, or replace `python` in the first command with `py -3.12` or `py -3.13`. If plot windows do not open, check the printed `plots` location. Use the standard python.org Windows installation with Tk support for interactive Matplotlib windows.

On macOS/Linux with Python 3.12 or 3.13:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

## Files

| File | Purpose |
|---|---|
| `main.py` | Runs the pipeline, prints results, and opens/saves plots |
| `environment.py` | Grid, obstacles, endpoint connections, and collision geometry |
| `energy_model.py` | Wind-dependent power and edge energy costs |
| `astar.py` | Energy-aware A* baseline |
| `milp_optimizer.py` | Route and speed selection using PuLP/CBC |
| `smoothing_qp.py` | Waypoint smoothing using CVXPY/OSQP |
| `validation.py` | Collision, clearance, energy, and path-quality checks |

## Parameters and results

The main parameters are in `main.py`: 250 m x 250 m workspace, five altitude levels, 10 m grid spacing, 2 m obstacle margin, 75 Wh usable energy, and seed 42. QP weights are 5 and 1, with waypoint movement bounded to +/-4 m. Wind and power constants are in `energy_model.py`.

This version retains the original map generator, colour scheme, and seven-module structure. Off-grid endpoints have checked connections to the grid. The 0.3 obstacle-density input controls obstacle count; overlapping cuboids do not guarantee exactly 30% occupied volume.

The corrections use the actual A* speed choices during validation, measure QP time, and calculate clearance from obstacle surfaces. Added linear separating planes keep smoothed segments outside inflated obstacles; waypoint bounds alone cannot ensure this. The final path is checked again and falls back to MILP if needed.

A* and MILP can return equal minimum energy because both use the same graph and energy costs. Their lines can overlap. Smoothing minimises waypoint roughness, not flight energy; energy is recalculated afterwards. The smoothness score is the mean squared second waypoint difference, in m^2. Planning time excludes common preprocessing and validation.

Results are calculated when the program runs. They may differ from earlier report values or other map versions; use the displayed values for the report. This is a geometric simulation with a simplified energy model, not a flight-dynamics simulator.

