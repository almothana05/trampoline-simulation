"""
oscillator.py -- the simplest vibrating system: one mass on one spring
======================================================================

Used to
  1. TEST the integrators against an exact answer (tests.py), and
  2. show what each method does in the clearest possible way (experiment E0).

The mass moves along x and a spring pulls it back toward 0:
    acceleration = -(k/m) * x = -w^2 * x,     w = sqrt(k/m)  (angular frequency)

Exact solution (starting at x0 with velocity v0):
    x(t) = x0 cos(w t) + (v0 / w) sin(w t)

It has the same methods as Trampoline (initial_state, forces, acceleration,
stiffness_matrix, energy, mass, free), so the integrators work on it unchanged.
Each vibration of the trampoline behaves like one of these oscillators,
which is why the results carry over.
"""

import numpy as np
import scipy.sparse as sp


class Oscillator:
    def __init__(self, k=1.0, m=1.0, x0=1.0, v0=0.0):
        self.k = k
        self.mass = np.array([m])
        self.free = np.array([True])
        self.omega = np.sqrt(k / m)
        self.x0, self.v0 = x0, v0

    def initial_state(self):
        return np.array([[self.x0, 0.0, 0.0]]), np.array([[self.v0, 0.0, 0.0]])

    def forces(self, X):
        return -self.k * X

    def acceleration(self, X, V=None):
        return self.forces(X) / self.mass[:, None]

    def stiffness_matrix(self, X):
        return sp.csr_matrix(-self.k * np.eye(3))

    def energy(self, X, V):
        kinetic = 0.5 * self.mass[0] * np.sum(V**2)
        spring = 0.5 * self.k * np.sum(X**2)
        return {"kinetic": kinetic, "spring": spring, "total": kinetic + spring}

    def exact(self, t):
        """Exact position and velocity at time t."""
        w = self.omega
        x = self.x0 * np.cos(w * t) + self.v0 / w * np.sin(w * t)
        v = -self.x0 * w * np.sin(w * t) + self.v0 * np.cos(w * t)
        return x, v
