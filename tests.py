"""
tests.py -- check that the code does what the maths says
=========================================================

Run:   python tests.py

Each check prints PASS or FAIL and the numbers behind it.
If everything passes, we can trust the experiments.
"""

import warnings

import numpy as np

from integrators import explicit_euler, implicit_euler, stormer_verlet
from model import Params, Trampoline
from oscillator import Oscillator
from simulate import run

outcomes = []


def check(name, ok, detail):
    outcomes.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"       {detail}")


def messy_state(model, seed=0):
    """A random-looking state with the ball pressed into the sheet, so that
    springs AND contact forces are all active at the same time."""
    rng = np.random.default_rng(seed)
    X, _ = model.initial_state()
    free_nodes = np.flatnonzero(model.free[: model.n_nodes])
    X[free_nodes] += rng.normal(scale=[0.002, 0.002, 0.01], size=(len(free_nodes), 3))
    X[model.ball] = (0.003, -0.002, model.p.ball_radius - 0.03)
    return X


def random_direction(model, seed=1):
    """A random small change of the free particles' positions (fixed ones stay put)."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(model.n_particles, 3)) * model.free[:, None]


# ----------------------------------------------------------------------
# 1. The model
# ----------------------------------------------------------------------
def test_forces_match_energy():
    """If force = -(slope of energy), then nudging the particles a tiny bit
    should change the energy by exactly -(force . nudge)."""
    model = Trampoline()
    X = messy_state(model)
    dX = random_direction(model)
    eps = 1e-6
    U = lambda Y: model.energy(Y, np.zeros_like(Y))["total"]
    numeric = (U(X + eps * dX) - U(X - eps * dX)) / (2 * eps)
    exact = -np.sum(model.forces(X) * dX)
    rel = abs(numeric - exact) / abs(exact)
    touching = len(model._contact_overlap(X)[0])
    check("Forces are the downhill slope of the energy (F = -dE/dx)", rel < 1e-6,
          f"energy change {numeric:.8f}, predicted from forces {exact:.8f}, "
          f"relative difference {rel:.1e}  ({touching} nodes touching the ball)")


def test_stiffness_matrix():
    """K should predict how the forces change when we nudge the positions."""
    model = Trampoline()
    X = messy_state(model)
    dX = random_direction(model)
    eps = 1e-6
    numeric = ((model.forces(X + eps * dX) - model.forces(X - eps * dX)) / (2 * eps)).ravel()
    exact = model.stiffness_matrix(X) @ dX.ravel()
    rel = np.linalg.norm(numeric - exact) / np.linalg.norm(exact)
    check("Stiffness matrix K matches how the forces really change", rel < 1e-6,
          f"relative difference {rel:.1e}")


# ----------------------------------------------------------------------
# 2. The integrators on the simple oscillator (exact answers known)
# ----------------------------------------------------------------------
def test_energy_factors():
    """Each step should multiply the energy by exactly (1 + h^2 w^2) for
    Explicit Euler and by 1 / (1 + h^2 w^2) for Implicit Euler."""
    osc = Oscillator(k=1.0, m=1.0)       # w = 1
    h, n = 0.1, 50
    for step, expected, word in [(explicit_euler, (1 + h * h) ** n, "grows"),
                                 (implicit_euler, (1 + h * h) ** -n, "shrinks")]:
        X, V = osc.initial_state()
        E0 = osc.energy(X, V)["total"]
        for _ in range(n):
            X, V = step(osc, X, V, h)
        ratio = osc.energy(X, V)["total"] / E0
        check(f"{step.__name__}: energy {word} by exactly the predicted factor",
              abs(ratio / expected - 1) < 1e-9,
              f"after {n} steps: energy ratio {ratio:.10f}, theory {expected:.10f}")

    X, V = osc.initial_state()
    E0 = osc.energy(X, V)["total"]
    worst = 0.0
    for _ in range(10_000):
        X, V = stormer_verlet(osc, X, V, h)
        worst = max(worst, abs(osc.energy(X, V)["total"] / E0 - 1))
    check("stormer_verlet: energy error stays small for 10,000 steps (no drift)", worst < h * h,
          f"largest relative energy error {worst:.2e}  (bound h^2 w^2 = {h * h:.0e})")


def test_order_of_accuracy():
    """Halving h should halve the error (order 1: Eulers) or
    divide it by 4 (order 2: Verlet)."""
    osc = Oscillator()
    T = 2.0
    for step, expected in [(explicit_euler, 1), (implicit_euler, 1), (stormer_verlet, 2)]:
        errors = []
        for h in [0.01, 0.005]:
            X, V = osc.initial_state()
            for _ in range(round(T / h)):
                X, V = step(osc, X, V, h)
            errors.append(abs(X[0, 0] - osc.exact(T)[0]))
        order = np.log2(errors[0] / errors[1])
        check(f"{step.__name__}: order of accuracy is {expected}", abs(order - expected) < 0.15,
              f"error {errors[0]:.2e} -> {errors[1]:.2e} when h halves: measured order {order:.2f}")


# ----------------------------------------------------------------------
# 3. The integrators on the trampoline
# ----------------------------------------------------------------------
def test_verlet_energy_without_contact():
    model = Trampoline(Params(drop_height=2.0))    # ball far away: no contact in 0.3 s
    res = run(model, stormer_verlet, h=1e-4, t_end=0.3)
    drift = np.abs(res.energy["total"] - res.energy["total"][0]).max()
    check("Verlet on the trampoline (no contact yet): total energy almost constant",
          drift < 1e-5, f"largest change {drift:.1e} J")


def test_symmetry_and_fixed_border():
    """Ball dropped exactly in the middle -> the dent must stay symmetric,
    and the border must not move at all."""
    model = Trampoline()
    res = run(model, stormer_verlet, h=1e-4, t_end=0.45)
    N = model.p.N
    z = res.positions[-1, : model.n_nodes, 2].reshape(N, N)
    asym = max(np.abs(z - z[::-1, :]).max(), np.abs(z - z[:, ::-1]).max(), np.abs(z - z.T).max())
    border = ~model.free
    moved = np.abs(res.positions[:, border] - res.positions[0, border]).max()
    check("Dent stays symmetric (left/right, front/back, diagonal)", asym < 1e-9,
          f"largest asymmetry {asym:.1e} m")
    check("Border nodes never move", moved == 0.0, f"largest border movement {moved} m")


def test_euler_energy_directions_on_trampoline():
    model = Trampoline()
    res = run(model, explicit_euler, h=1e-4, t_end=0.2)
    gain = res.energy["total"][-1] - res.energy["total"][0]
    check("Explicit Euler on the trampoline: energy goes UP", gain > 0, f"change {gain:+.2e} J")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run(model, implicit_euler, h=1e-3, t_end=0.6)
    loss = res.energy["total"][-1] - res.energy["total"][0]
    check("Implicit Euler on the trampoline: energy goes DOWN, Newton converges",
          loss < 0 and not caught,
          f"change {loss:+.2e} J, Newton warnings: {len(caught)}, "
          f"runtime {res.runtime:.1f} s for {round(0.6 / 1e-3)} steps")


if __name__ == "__main__":
    test_forces_match_energy()
    test_stiffness_matrix()
    test_energy_factors()
    test_order_of_accuracy()
    test_verlet_energy_without_contact()
    test_symmetry_and_fixed_border()
    test_euler_energy_directions_on_trampoline()
    print(f"\n{sum(outcomes)} of {len(outcomes)} checks passed")
