"""
integrators.py -- how the simulation moves forward in time
==========================================================

A computer can't follow motion smoothly. It jumps forward in small
time steps of length h (for example h = 0.0001 s):

    state at t  ->  state at t+h  ->  state at t+2h  ->  ...

An INTEGRATOR (or "time-stepping scheme") is the recipe for one jump.
Different recipes make different kinds of errors. Your project compares three:

    Stormer-Verlet   energy wiggles a little but never drifts away  (best)
    Explicit Euler   energy keeps GROWING until the simulation explodes
    Implicit Euler   energy keeps SHRINKING: fake friction ("numerical damping")

Every integrator here has the same shape:

    X_new, V_new = step(model, X, V, h)

    model : the Trampoline (it knows the forces)
    X, V  : positions and velocities now
    h     : time step in seconds

THE KEY FORMULA FOR THE REPORT
------------------------------
Apply each method to one vibration  x'' = -w^2 x  (w = angular frequency).
After one step the energy is multiplied by:

    Explicit Euler :  (1 + h^2 w^2)       > 1  -> grows, for EVERY h
    Implicit Euler :  1 / (1 + h^2 w^2)   < 1  -> shrinks, for EVERY h
    Stormer-Verlet :  wiggles, no growth or decay, as long as h * w < 2

tests.py checks these numbers exactly.
"""

import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def explicit_euler(model, X, V, h):
    """Explicit Euler (also called "forward Euler").

    In words: use only what you know NOW to jump forward.
        new position = position + h * velocity      (velocity at the START of the step)
        new velocity = velocity + h * acceleration  (acceleration at the START of the step)

    Why the energy grows: for something swinging back and forth, the
    velocity at the start of a step always points slightly "outward"
    from the path it should follow, so every step lands a little too far out.
    """
    A = model.acceleration(X, V)
    X_new = X + h * V
    V_new = V + h * A
    return X_new, V_new


def stormer_verlet(model, X, V, h):
    """Stormer-Verlet (also called "velocity Verlet" or "leapfrog").

    In words: KICK - DRIFT - KICK
      1. half kick : change the velocity using HALF a step of the current acceleration
      2. drift     : move the positions for a FULL step with that velocity
      3. half kick : recompute the acceleration at the new positions and
                     apply the other HALF to the velocity

    Because the recipe is symmetric (half kick, drift, half kick), the errors
    from one step tend to cancel those of the next. As a result, the energy
    error stays small and bounded forever. This property is called
    "symplectic", and showing it is the main point of this project.

    (With physical damping switched on, the friction force in the second
    half kick uses the half-step velocity V_half.)
    """
    A = model.acceleration(X, V)           # acceleration now
    V_half = V + 0.5 * h * A               # 1. half kick
    X_new = X + h * V_half                 # 2. drift
    A_new = model.acceleration(X_new, V_half)  # acceleration at the new positions
    V_new = V_half + 0.5 * h * A_new       # 3. half kick
    return X_new, V_new


def implicit_euler(model, X, V, h, tol=1e-10, max_iter=25):
    """Implicit Euler (also called "backward Euler").

    In words: jump forward using the velocity and the acceleration at the
    END of the step:
        new position = position + h * NEW velocity
        new velocity = velocity + h * acceleration(NEW position)

    The new values appear on both sides, so we can't just compute them.
    We have to SOLVE for them. Putting the first line into the second gives
    one big equation for the new velocity:

        M (v_new - v) - h * F(x + h * v_new) = 0          (M = masses, F = forces)

    We solve it with NEWTON'S METHOD:
        1. guess v_new (start with the old velocity)
        2. r = left-hand side above   ("residual": how wrong the guess is)
        3. J = M - h^2 K              ("Jacobian": how r changes when v_new changes;
                                        K = stiffness matrix from model.py)
        4. solve J * delta = -r, then improve the guess: v_new = v_new + delta
        5. repeat until delta is tiny (usually 2-4 times)

    Why the energy shrinks: each step lands slightly "inside" the path it
    should follow. It never blows up, but it acts like fake friction.
    """
    if getattr(getattr(model, "p", None), "damping", 0) > 0:
        raise NotImplementedError("implicit_euler is written for the undamped system (damping = 0)")

    shape = X.shape
    free = np.flatnonzero(np.repeat(model.free, 3))   # coordinates that are allowed to change
    m = np.repeat(model.mass, 3)[free]                 # the mass belonging to each of them
    M = sp.diags(m)
    x, v = X.ravel(), V.ravel()

    v_new = v.copy()                                   # 1. first guess: velocity unchanged
    for _ in range(max_iter):
        X_try = (x + h * v_new).reshape(shape)
        F = model.forces(X_try).ravel()
        r = m * (v_new[free] - v[free]) - h * F[free]  # 2. residual
        K = model.stiffness_matrix(X_try)[free][:, free]
        J = (M - h * h * K).tocsc()                    # 3. Jacobian
        delta = spsolve(J, -r)                         # 4. Newton correction
        v_new[free] += delta
        if np.abs(delta).max() < tol:                  # 5. good enough?
            break
    else:
        warnings.warn(f"implicit_euler: Newton did not fully converge "
                      f"(last correction {np.abs(delta).max():.1e} m/s)")

    X_new = (x + h * v_new).reshape(shape)
    return X_new, v_new.reshape(shape)
