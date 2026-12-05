"""
simulate.py -- run a simulation from start to finish and record what happened
=============================================================================

    result = run(model, stormer_verlet, h=1e-4, t_end=2.0)

The loop is simple:
    1. start from the initial state
    2. call the integrator again and again, each time moving forward by h
    3. every `record_dt` seconds, save the positions and energies so we can
       plot and animate them later
"""

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Result:
    method: str            # name of the integrator, e.g. "stormer_verlet"
    h: float               # time step [s]
    times: np.ndarray      # shape (S,): the time of each saved sample [s]
    positions: np.ndarray  # shape (S, P, 3): every particle's position at each sample
    velocities: np.ndarray # shape (S, P, 3): every particle's velocity at each sample
    energy: dict          # "kinetic", "spring", "gravity", "contact", "total" -> shape (S,)
    blew_up: bool          # True if the simulation exploded and was stopped early
    runtime: float         # how long the computer took [s]


def run(model, step, h, t_end, record_dt=0.002):
    """Simulate from t = 0 to t = t_end with time step h.

    model     : a Trampoline
    step      : an integrator function, e.g. stormer_verlet
    h         : time step [s]
    t_end     : how long to simulate [s]
    record_dt : save a sample every this many seconds (0.002 s = 500 per second)
    """
    X, V = model.initial_state()
    n_steps = int(round(t_end / h))
    record_every = max(1, int(round(record_dt / h)))  # steps between saved samples

    times, positions, velocities, energies = [], [], [], []
    blew_up = False
    start = time.perf_counter()

    for n in range(n_steps + 1):
        if n % record_every == 0:                     # time to save a sample
            times.append(n * h)
            positions.append(X.copy())
            velocities.append(V.copy())
            energies.append(model.energy(X, V))
        if n == n_steps:
            break

        X, V = step(model, X, V, h)                   # <-- one time step

        # Safety check: if numbers became infinite/NaN or something flew
        # more than 1 km away, the simulation has exploded. Stop it.
        if not np.isfinite(X).all() or np.abs(X).max() > 1e3:
            blew_up = True
            print(f"  ! {step.__name__} blew up at t = {(n + 1) * h:.4f} s")
            break

    runtime = time.perf_counter() - start
    energy = {key: np.array([e[key] for e in energies]) for key in energies[0]}
    return Result(
        method=step.__name__,
        h=h,
        times=np.array(times),
        positions=np.array(positions),
        velocities=np.array(velocities),
        energy=energy,
        blew_up=blew_up,
        runtime=runtime,
    )
