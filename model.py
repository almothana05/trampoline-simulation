"""
model.py -- the PHYSICS of the trampoline
==========================================

THE IDEA
--------
A computer can't simulate a smooth sheet directly, so we replace the
trampoline with something simpler: a square grid of small point masses
("nodes") joined by springs.

    #---#---#---#---#      #    = node on the border: FIXED (nailed to the frame)
    |   |   |   |   |      o    = node inside the sheet: FREE to move
    #---o---o---o---#      - |  = springs between neighbouring nodes
    |   |   |   |   |
    #---o---o---o---#      A ball (one more point mass, with a radius)
    |   |   |   |   |      is dropped onto the middle of the sheet.
    #---#---#---#---#

WHAT EACH PARTICLE HAS
----------------------
    position  (x, y, z)     in metres          (z points UP)
    velocity  (vx, vy, vz)  in metres/second
    mass      m             in kilograms

All positions are stored in ONE array X with shape (P, 3): one row per particle.
    rows 0 ... N*N-1  ->  the sheet nodes, row by row
    the last row      ->  the ball
Velocities are stored in an array V with the same shape.

THE FORCES
----------
    1. springs  - pull neighbouring nodes back toward their rest length
    2. gravity  - pulls everything down
    3. contact  - pushes the ball and the sheet apart when they overlap
   (4. damping  - optional real friction, only for the damping experiment)

Each force comes from an ENERGY (a "potential energy"), and the force always
points "downhill" on that energy (in maths: F = -dE/dx).  When every force
comes from an energy like this, the TOTAL energy can never change:

    kinetic + spring + gravity + contact = constant

So if a simulation's total energy changes, the numerical method caused it,
not the physics.  That's how we judge the three integrators.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class Params:
    """All the numbers that describe the trampoline and the ball.

    To try a different setup, change them here or pass new values, e.g.
        Params(N=15, ball_mass=0.5)
    """

    # ---- the sheet ----
    N: int = 21                # nodes per side (odd, so there is a centre node)
    side: float = 1.0          # side length of the square sheet [m]
    sheet_mass: float = 0.5    # mass of the whole sheet [kg]
    k: float = 500.0           # spring stiffness [N/m] = force per metre of stretch
    rest_ratio: float = 0.9    # spring rest length = rest_ratio * grid spacing.
                               # Below 1 means every spring starts out STRETCHED,
                               # so the sheet is tight like a real trampoline.
                               # (A slack sheet barely pushes back when pressed.)

    # ---- the ball ----
    ball_mass: float = 0.2     # [kg]
    ball_radius: float = 0.08  # [m] must be BIGGER than the grid spacing (0.05 m),
                               #     otherwise the ball slips between the nodes
    drop_height: float = 0.5   # gap between the bottom of the ball and the sheet at t = 0 [m]

    # ---- contact and gravity ----
    k_contact: float = 1e4     # how hard ball and node push apart per metre of overlap [N/m]
    g: float = 9.81            # gravitational acceleration [m/s^2]

    # ---- physical friction (only for the damping experiment) ----
    damping: float = 0.0       # drag strength gamma [1/s]: every particle feels the
                               # force -gamma * m * v (like air resistance).
                               # 0 = no friction (the main experiments use 0)


class Trampoline:
    """The trampoline + ball system.

    The methods you will use most:
        initial_state()   -> X, V     starting positions and velocities
        acceleration(X)   -> A        a = F / m for every particle (Newton's 2nd law)
        energy(X, V)      -> dict     kinetic, spring, gravity, contact and total energy
    """

    def __init__(self, p=None):
        self.p = p if p is not None else Params()
        p = self.p
        N = p.N

        self.spacing = p.side / (N - 1)               # distance between neighbouring nodes [m]
        self.rest_length = p.rest_ratio * self.spacing

        # ---- particle bookkeeping ----
        self.n_nodes = N * N                          # number of sheet nodes
        self.ball = self.n_nodes                      # index of the ball (the LAST particle)
        self.n_particles = self.n_nodes + 1
        self.center_node = (N // 2) * N + (N // 2)    # the node in the middle of the sheet

        # ---- masses: one number per particle ----
        self.mass = np.full(self.n_particles, p.sheet_mass / self.n_nodes)
        self.mass[self.ball] = p.ball_mass

        # ---- which particles are allowed to move? ----
        # Node number n sits in row (n // N) and column (n % N).
        row, col = np.divmod(np.arange(self.n_nodes), N)
        on_border = (row == 0) | (row == N - 1) | (col == 0) | (col == N - 1)
        self.free = np.append(~on_border, True)       # True = can move; the ball is free

        # ---- springs: a list of (i, j) pairs of connected nodes ----
        self.springs = self._build_springs()

    # ------------------------------------------------------------------
    # Setting things up
    # ------------------------------------------------------------------
    def _build_springs(self):
        """Connect every node to its right neighbour and to the neighbour below it."""
        N = self.p.N
        pairs = []
        for r in range(N):
            for c in range(N):
                n = r * N + c
                if c + 1 < N:
                    pairs.append((n, n + 1))      # spring to the right
                if r + 1 < N:
                    pairs.append((n, n + N))      # spring downward (next row)
        pairs = np.array(pairs)

        # A spring with BOTH ends on the fixed border never moves and never
        # pushes anything that can move, so we leave it out.
        keep = self.free[pairs[:, 0]] | self.free[pairs[:, 1]]
        return pairs[keep]

    def initial_state(self):
        """Flat sheet at height z = 0, ball hanging above the centre, nothing moving."""
        N, side = self.p.N, self.p.side
        X = np.zeros((self.n_particles, 3))

        coords = np.linspace(-side / 2, side / 2, N)  # sheet goes from -0.5 m to +0.5 m
        row, col = np.divmod(np.arange(self.n_nodes), N)
        X[: self.n_nodes, 0] = coords[col]            # x position of every node
        X[: self.n_nodes, 1] = coords[row]            # y position of every node
        # z of the nodes stays 0 -> flat sheet

        # Ball centre: above the middle, high enough that its bottom is
        # `drop_height` above the sheet.
        X[self.ball] = (0.0, 0.0, self.p.drop_height + self.p.ball_radius)

        V = np.zeros_like(X)                          # everything starts at rest
        return X, V

    # ------------------------------------------------------------------
    # Geometry helpers (shared by the force and energy code)
    # ------------------------------------------------------------------
    def _spring_vectors(self, X):
        """For every spring: its current length and its direction (a unit
        vector pointing from end j to end i)."""
        i, j = self.springs[:, 0], self.springs[:, 1]
        d = X[i] - X[j]                               # vector from j to i
        length = np.linalg.norm(d, axis=1)
        direction = d / length[:, None]
        return direction, length

    def _contact_overlap(self, X):
        """Which nodes are inside the ball, how deep, and which way is 'out'."""
        from_ball = X[: self.n_nodes] - X[self.ball]  # vector: ball centre -> node
        dist = np.linalg.norm(from_ball, axis=1)
        overlap = self.p.ball_radius - dist           # > 0 means the node is INSIDE the ball
        inside = np.nonzero(overlap > 0)[0]           # indices of those nodes
        outward = from_ball[inside] / dist[inside, None]
        return inside, overlap[inside], outward

    # ------------------------------------------------------------------
    # Forces
    # ------------------------------------------------------------------
    def spring_forces(self, X):
        """Hooke's law: force = -k * (length - rest_length), along the spring.

        Stretched spring  (length > rest length) -> pulls its two ends together.
        Compressed spring (length < rest length) -> pushes them apart.
        """
        direction, length = self._spring_vectors(X)
        stretch = length - self.rest_length
        f = -self.p.k * stretch[:, None] * direction  # force on end i of each spring

        F = np.zeros_like(X)
        # np.add.at adds each spring's force to the right row. A node with
        # 4 springs gets 4 contributions added together.
        np.add.at(F, self.springs[:, 0], f)           # end i gets f
        np.add.at(F, self.springs[:, 1], -f)          # end j gets -f (Newton's 3rd law)
        return F

    def gravity_forces(self, X):
        """Weight: force = m * g, pointing down (-z)."""
        F = np.zeros_like(X)
        F[:, 2] = -self.mass * self.p.g
        return F

    def contact_forces(self, X):
        """A very stiff spring that only exists while a node is inside the ball.

        It pushes the node out of the ball (away from the ball's centre) with
        force k_contact * overlap, and pushes the ball the opposite way.
        This trick is called PENALTY CONTACT.
        """
        F = np.zeros_like(X)
        inside, overlap, outward = self._contact_overlap(X)
        f = self.p.k_contact * overlap[:, None] * outward   # force on each touching node
        F[inside] += f
        F[self.ball] -= f.sum(axis=0)                 # Newton's 3rd law for the ball
        return F

    def forces(self, X):
        """Total force on every particle."""
        return self.spring_forces(X) + self.gravity_forces(X) + self.contact_forces(X)

    def damping_forces(self, X, V):
        """PHYSICAL friction: a drag force on every particle, like air resistance.

            force = -gamma * m * v      (always opposite to the motion)

        It removes energy for real: the total energy drops at the rate
        2 * gamma * (kinetic energy). In Lagrangian mechanics this comes from the
        Rayleigh dissipation function R = 1/2 * gamma * sum(m v^2).
        Only used in the damping experiment (damping > 0).
        """
        return -self.p.damping * self.mass[:, None] * V

    def acceleration(self, X, V=None):
        """Newton's 2nd law: a = F / m.  Fixed border nodes get a = 0.

        V is only needed when physical damping is switched on.
        """
        F = self.forces(X)
        if self.p.damping > 0 and V is not None:
            F = F + self.damping_forces(X, V)
        A = F / self.mass[:, None]
        A[~self.free] = 0.0
        return A

    # ------------------------------------------------------------------
    # Stiffness matrix (only Implicit Euler needs this)
    # ------------------------------------------------------------------
    def stiffness_matrix(self, X):
        """The STIFFNESS MATRIX K: how each force changes when a position changes.

        Number all 3P coordinates as  x0, y0, z0, x1, y1, z1, ...
        Then  K[a, b] = d(force a) / d(coordinate b).

        Implicit Euler needs K to solve its equation with Newton's method.
        Each spring or contact only links TWO particles, so almost all entries
        of K are zero. We store it as a SPARSE matrix, which keeps only the
        non-zero numbers and is much faster.

        For a link between particles i and j we compute a 3x3 block G:
            spring : G = -k [ u u^T + (1 - L0/length) (I - u u^T) ]
            contact: G = k_c [ (overlap/dist) (I - u u^T) - u u^T ]
        (u = unit vector along the link). Gravity is constant, so it adds nothing.
        """
        I3 = np.eye(3)

        # springs
        u, length = self._spring_vectors(X)
        uu = u[:, :, None] * u[:, None, :]                       # u u^T for every spring
        G_spring = -self.p.k * (uu + (1 - self.rest_length / length)[:, None, None] * (I3 - uu))

        # ball-node contacts
        inside, overlap, u_c = self._contact_overlap(X)
        dist = self.p.ball_radius - overlap
        uu_c = u_c[:, :, None] * u_c[:, None, :]
        G_contact = self.p.k_contact * ((overlap / dist)[:, None, None] * (I3 - uu_c) - uu_c)

        first = np.concatenate([self.springs[:, 0], inside])
        second = np.concatenate([self.springs[:, 1], np.full(len(inside), self.ball)])
        G = np.concatenate([G_spring, G_contact])
        return self._assemble(first, second, G)

    def _assemble(self, I, J, G):
        """Put each link's 3x3 block into the big matrix:
        +G at (i,i) and (j,j),  -G at (i,j) and (j,i)."""
        a = np.arange(3)
        rows, cols, vals = [], [], []
        for p, q, sign in [(I, I, 1), (J, J, 1), (I, J, -1), (J, I, -1)]:
            r = (3 * p[:, None] + a)[:, :, None]                 # row numbers, shape (n, 3, 1)
            c = (3 * q[:, None] + a)[:, None, :]                 # column numbers, shape (n, 1, 3)
            rows.append(np.broadcast_to(r, G.shape).ravel())
            cols.append(np.broadcast_to(c, G.shape).ravel())
            vals.append((sign * G).ravel())
        n = 3 * self.n_particles
        K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, n))
        return K.tocsr()   # duplicates (a node with several springs) get added up here

    # ------------------------------------------------------------------
    # Energy (the thing we watch to judge the integrators)
    # ------------------------------------------------------------------
    def energy(self, X, V):
        """Return each kind of energy [J] and their sum."""
        p = self.p
        _, length = self._spring_vectors(X)
        _, overlap, _ = self._contact_overlap(X)

        E = {
            "kinetic": 0.5 * np.sum(self.mass * np.sum(V**2, axis=1)),    # 1/2 m v^2
            "spring": 0.5 * p.k * np.sum((length - self.rest_length) ** 2),  # 1/2 k stretch^2
            "gravity": np.sum(self.mass * p.g * X[:, 2]),                  # m g z
            "contact": 0.5 * p.k_contact * np.sum(overlap**2),             # 1/2 k_c overlap^2
        }
        E["total"] = E["kinetic"] + E["spring"] + E["gravity"] + E["contact"]
        return E
