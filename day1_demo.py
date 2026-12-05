"""
day1_demo.py -- Day 1: drop the ball on the trampoline using Stormer-Verlet
===========================================================================

Run it from a terminal:
    python day1_demo.py

It prints a short summary and saves three pictures in the figures/ folder:
    day1_motion.png     - height of the ball and the sheet over time
    day1_energy.png     - the energies over time (the important one!)
    day1_snapshots.png  - 3D pictures: the start and the deepest moment
"""

import os

import numpy as np

import plots
from integrators import stormer_verlet
from model import Params, Trampoline
from simulate import run

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(HERE, "figures")
os.makedirs(FIGURES, exist_ok=True)

# ---------------------------------------------------------------- set up
model = Trampoline(Params())
p = model.p
h = 1e-4        # time step: 0.0001 s
t_end = 2.0     # simulate 2 seconds

print("=== Day 1: ball dropped on the trampoline, Stormer-Verlet ===")
print(f"Sheet: {p.N} x {p.N} nodes ({model.free[:-1].sum()} free), {len(model.springs)} springs")
print(f"Grid spacing {model.spacing:.3f} m, spring rest length {model.rest_length:.3f} m "
      f"(springs start stretched)")

# ---------------------------------------------------------------- simulate
result = run(model, stormer_verlet, h=h, t_end=t_end)
print(f"Time step h = {h:g} s -> {int(t_end / h)} steps, "
      f"simulated {t_end} s in {result.runtime:.1f} s of computer time")

# ---------------------------------------------------------------- summary
t = result.times
E = result.energy
touching = np.nonzero(E["contact"] > 0)[0]
deepest = np.argmin(result.positions[:, model.center_node, 2])
drift = np.abs(E["total"] - E["total"][0]).max()
drop_energy = p.ball_mass * p.g * p.drop_height   # energy the falling ball brings

if len(touching):
    print(f"Ball first touches the sheet at t = {t[touching[0]]:.3f} s")
print(f"Deepest point: sheet centre reaches z = "
      f"{result.positions[deepest, model.center_node, 2]:.3f} m at t = {t[deepest]:.3f} s")
print(f"Largest change in TOTAL energy: {drift:.2e} J  "
      f"(= {100 * drift / drop_energy:.3f}% of the {drop_energy:.2f} J the falling ball brings)")

# ---------------------------------------------------------------- pictures
plots.plot_motion(model, result, os.path.join(FIGURES, "day1_motion.png"))
plots.plot_energy(result, os.path.join(FIGURES, "day1_energy.png"))
plots.plot_snapshots(model, result, [0, deepest], os.path.join(FIGURES, "day1_snapshots.png"))
print(f"Pictures saved in {FIGURES}")
