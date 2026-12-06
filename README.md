# Trampoline Simulation: Comparing Time Integration Schemes

AMCS 255 Advanced Computational Physics, final project · Almothana Alzahrani · December 2026

This README is the project report. The six videos are animated GIFs that play inline on GitHub and in most Markdown
viewers; each one also has an MP4 copy in `movies/`. All videos run in 4× slow motion, with a graph that draws itself
underneath (the dotted line is "now").

## 1. Introduction

We drop a ball on a trampoline, modelled as a grid of point masses joined by springs, and compare three time
integration schemes: Störmer–Verlet, explicit Euler and implicit Euler. The model has no physical damping, so its total
energy is exactly conserved, and any change in the simulated energy is an error of the integrator.

Störmer–Verlet keeps the energy error small and bounded. Explicit Euler gains energy at every step and survives the
1.2 s simulation only with h ≤ 2 µs. Implicit Euler never explodes, but it removes energy, so the ball bounces lower as
h grows. For the same accuracy, Störmer–Verlet is about 200 times cheaper than explicit Euler and 4,000 times cheaper
than implicit Euler.

## 2. Mathematical model

The sheet is a 21 × 21 grid of point masses, 1 m wide and initially flat at z = 0, each joined to its four neighbours
by springs. The 80 border nodes are fixed to the frame. The ball is one more point mass, with radius R, released above
the centre. Using only the 361 free nodes and the ball as coordinates removes the fixed-border constraints:
q ∈ ℝ¹⁰⁸⁶, with a diagonal mass matrix M.

**Potential energy.** Springs (the set S of the 760 springs with at least one free end), gravity, and contact between
the ball centre x\_b and the nodes:

```math
V(q) = \sum_{(i,j)\in S} \frac{k}{2}\left(\lVert x_i - x_j\rVert - L_0\right)^2 + \sum_{i} m_i\, g\, z_i + \sum_{i\,\in\,\text{nodes}} \frac{k_c}{2}\,\max\!\left(0,\; R - \lVert x_i - x_b\rVert\right)^2
```

**Equations of motion.** With kinetic energy T = ½ q̇ᵀ M q̇ and Lagrangian L = T − V, the Euler–Lagrange equations give

```math
M\,\ddot q = F(q) = -\nabla V(q), \qquad H(q, p) = \tfrac12\, p^\top M^{-1} p + V(q) = \text{const.}
```

L does not depend explicitly on time, so the energy H is conserved (Noether's theorem). H is the quantity we monitor
in every experiment.

**Pre-tension and contact.** The spring rest length is L₀ = 0.9a (grid spacing a = 0.05 m), so the sheet starts under
tension like a real trampoline; without it, a flat sheet has no first-order restoring force against vertical
displacement. Contact is a penalty potential: a stiff spring that acts only while a node is inside the ball. It
conserves energy, but its second derivative jumps at first touch, which limits the integrators' accuracy during
impacts (Section 5.3).

**Parameters.** Sheet mass 0.5 kg (1.13 g per node), spring stiffness k = 500 N/m, ball mass M\_b = 0.2 kg and radius
R = 0.08 m (larger than a, so it cannot slip between nodes), drop height 0.5 m above the sheet, contact stiffness
k\_c = 10⁴ N/m, g = 9.81 m/s². The ball's drop energy, M\_b g · 0.5 m = 0.98 J, is the reference scale for energy
errors.

## 3. Numerical integration schemes

All three schemes advance the first-order system q̇ = v, M v̇ = F(q) by a time step h. They differ in where the
velocity and the force are evaluated.

**Explicit Euler** uses only the current state:

```math
q_{n+1} = q_n + h\,v_n, \qquad v_{n+1} = v_n + h\,M^{-1}F(q_n)
```

**Störmer–Verlet** (velocity form: half kick, drift, half kick) is also explicit and needs one force evaluation per
step:

```math
v_{n+\frac12} = v_n + \tfrac{h}{2}M^{-1}F(q_n), \qquad q_{n+1} = q_n + h\,v_{n+\frac12}, \qquad v_{n+1} = v_{n+\frac12} + \tfrac{h}{2}M^{-1}F(q_{n+1})
```

**Implicit Euler** evaluates velocity and force at the end of the step:

```math
q_{n+1} = q_n + h\,v_{n+1}, \qquad v_{n+1} = v_n + h\,M^{-1}F(q_{n+1})
```

This is a nonlinear system for vₙ₊₁, solved with Newton's method (K = ∂F/∂q is the stiffness matrix):

```math
r(v_{n+1}) = M\,(v_{n+1} - v_n) - h\,F(q_n + h\,v_{n+1}) = 0, \qquad \left(M - h^2 K\right)\delta = -r, \qquad v_{n+1} \leftarrow v_{n+1} + \delta
```

**Linear analysis.** Near equilibrium the sheet splits into normal modes q̈ = −ω²q. For one mode with energy
E = ½(v² + ω²q²), each Euler step multiplies the energy by a fixed factor:

```math
E_{n+1}^{\text{explicit}} = \left(1 + h^2\omega^2\right) E_n, \qquad E_{n+1}^{\text{implicit}} = \frac{E_n}{1 + h^2\omega^2}
```

Explicit Euler gains energy for every h > 0, so it is unstable for any undamped oscillation. Implicit Euler is
unconditionally stable but dissipates energy, most strongly in the fastest modes.

Störmer–Verlet is symplectic: its one-step map has determinant exactly 1, like the exact flow (explicit Euler:
1 + h²ω², implicit Euler: 1/(1 + h²ω²)). It conserves a modified energy exactly:

```math
\tilde E = \tfrac12 v^2 + \tfrac12\,\omega^2 \left(1 - \tfrac{h^2\omega^2}{4}\right) q^2
```

The true energy therefore oscillates within a relative band of about h²ω²/4 and does not drift. The modified energy is
positive definite only if hω < 2, which gives the stability limit h < 2/ω\_max.

| Scheme | Order | Energy per step (one mode) | Stability |
| --- | --- | --- | --- |
| Explicit Euler | 1 | × (1 + h²ω²), grows | never (undamped) |
| Implicit Euler | 1 | ÷ (1 + h²ω²), decays | always |
| Störmer–Verlet | 2 | bounded oscillation, no drift | h < 2/ω\_max |

## 4. Implementation

The code is written in Python with NumPy, SciPy (sparse linear algebra) and Matplotlib. Positions and velocities are
P × 3 arrays, and fixed border nodes get zero acceleration. Spring and contact forces are computed for all springs and
nodes at once with vectorized NumPy operations.

**Stiffness matrix.** Implicit Euler needs K = ∂F/∂q. Each spring or active contact couples particles i and j through
a 3 × 3 block G, which enters K as +G on the diagonal blocks and −G off the diagonal. With u the unit vector along the
link and ℓ its length:

```math
G_{\text{spring}} = -k\left[u u^\top + \left(1 - \frac{L_0}{\ell}\right)\left(I - u u^\top\right)\right], \qquad G_{\text{contact}} = k_c\left[\frac{R - d}{d}\left(I - u u^\top\right) - u u^\top\right]
```

K is assembled as a sparse matrix on the free degrees of freedom. Newton's method starts from vₙ₊₁ = vₙ, solves
(M − h²K)δ = −r with a sparse direct solver until max|δ| < 10⁻¹⁰ m/s, and converges in 2–4 iterations. One implicit
step costs about 10 ms, an explicit step about 0.15 ms. For the stability limit, ω\_max is the square root of the
largest eigenvalue of M^(−1/2)(−K)M^(−1/2), computed with a sparse eigensolver (Lanczos).

**Verification.** `tests.py` runs 13 checks, and all pass. Forces match −∇V and K matches ∂F/∂q to finite differences
(relative differences 2.5 × 10⁻⁸ and 6.6 × 10⁻⁹). On a single oscillator with hω = 0.1, the Euler energy factors after
50 steps are exactly (1.01)^±50, the Störmer–Verlet error stays below h²ω²/4, and the measured orders are 0.99, 1.01
and 2.00. On the trampoline the dent stays symmetric to within 6 × 10⁻¹³ m and the border never moves.

## 5. Evaluation

Every run simulates 1.2 s: the ball falls, hits the sheet at 0.32 s, rebounds to about 0.47 m and lands again at about
1.1 s. All runs are undamped except in Section 5.5.

### 5.1 Theory check on a single oscillator

On one mass on a spring (ω = 1, h = 0.1, 300 steps) the energies match the linear analysis exactly: explicit Euler ends
at 19.79 = (1.01)³⁰⁰ times its starting energy, implicit Euler at 0.0505 = (1.01)⁻³⁰⁰, and Störmer–Verlet at 0.9976,
inside its h²ω²/4 band (Figure 1).

![Figure 1: one mass on a spring, phase space and energy for the three schemes](figures/e0_oscillator.png)

*Figure 1. One mass on a spring. Left: phase space; explicit Euler spirals out, implicit Euler spirals in,
Störmer–Verlet stays on a closed curve. Right: energy, with the theoretical factors dotted.*

### 5.2 Energy at equal time step

At h = 10⁻⁴ s the three schemes separate clearly (Figure 2, Videos 1 and 2):

- **Störmer–Verlet.** The energy is constant in free flight and jumps by at most 6.1 × 10⁻⁴ J (0.06%) while the ball
  touches the sheet.
- **Explicit Euler.** The energy grows from the first step: gravity sets the sheet vibrating, and every vibration gains
  a factor (1 + h²ω²) per step. The error passes the ball's energy at 0.21 s.
- **Implicit Euler.** The energy falls slowly in flight and sharply at each impact, to −0.115 J (11.7%) at 1.2 s. An
  impact excites fast sheet vibrations, which implicit Euler damps at the rate hω² (25 s⁻¹ at ω = 500 rad/s).

![Figure 2: total energy change of the three schemes at h = 1e-4 s](figures/e1_energy_same_h.png)

*Figure 2. Change of total energy at h = 10⁻⁴ s. Left: all three schemes (symmetric log scale). Right: Störmer–Verlet
and implicit Euler (linear scale). Grey bands: the ball touches the sheet.*

![Video 1: Störmer–Verlet, energy changes form but the total stays constant](movies/rec1_verlet_energy.gif)

*Video 1. Störmer–Verlet: energy moves from height to motion to stretch and back, but the total stays flat at 0.
([MP4](movies/rec1_verlet_energy.mp4))*

![Video 2: the same time step for all three schemes](movies/rec2_three_methods_same_h.gif)

*Video 2. The same time step for all three schemes: Störmer–Verlet stays at 0, explicit Euler shoots up and explodes,
implicit Euler slowly loses energy. ([MP4](movies/rec2_three_methods_same_h.mp4))*

### 5.3 Time step, stability and cost

We ran all three schemes on one grid of 20 time steps, from 1 µs to 5 ms. Figure 3 shows the energy over time for some
of them.

- **Störmer–Verlet** has the smallest error at every step. The error shrinks roughly as h² (6.7 × 10⁻⁸ J at 1 µs,
  6.1 × 10⁻⁴ J at 0.1 ms), but at larger steps the non-smooth contact force makes the impact jumps irregular (0.15 J at
  0.4 ms). It is stable up to 0.5 ms; at 0.6–1 ms the energy blows up during the impact, and from 1.2 ms the run
  explodes (Video 4). Theory predicts 2/ω\_max = 0.65 ms with the ball pressed in (ω\_max = 3061 rad/s), against
  1.44 ms for the flat sheet, so the contact stiffness sets the step.
- **Explicit Euler** survives the 1.2 s only at h = 1 and 2 µs (errors of 3.4% and 14.6% of the ball's energy). At 5
  and 10 µs the energy is ruined, and from 20 µs the run explodes. A smaller step only delays the blow-up (Video 3).
- **Implicit Euler** never explodes, but it loses energy: 54% at 2 ms and still 2.0% at 1 µs. The loss shrinks far
  more slowly than h (local slopes 0.15–0.8), because the fast sheet vibrations lose all their energy unless
  hω\_max²T ≪ 1. At 5 ms the ball moves about 15 mm per step and passes through the sheet: unconditional stability
  does not guarantee a meaningful result.

![Figure 3: total energy change for several time steps, per scheme](figures/e2_energy_vs_h.png)

*Figure 3. Change of total energy for several time steps. Left: Störmer–Verlet. Middle: explicit Euler (symmetric log
scale). Right: implicit Euler.*

![Video 3: explicit Euler with a 10× smaller step](movies/rec3_explicit_euler_smaller_h.gif)

*Video 3. Explicit Euler with a 10× smaller step only explodes later. ([MP4](movies/rec3_explicit_euler_smaller_h.mp4))*

![Video 4: Störmer–Verlet at 0.5, 0.6 and 1.2 ms](movies/rec4_verlet_stability_limit.gif)

*Video 4. Störmer–Verlet at 0.5 ms is fine; at 0.6 ms it goes unstable; at 1.2 ms it explodes.
([MP4](movies/rec4_verlet_stability_limit.mp4))*

![Video 5: about the same computer time for each scheme](movies/rec6_same_cost.gif)

*Video 5. About the same computer time for each scheme (5–10 s): Störmer–Verlet bounces back to 0.47 m, explicit Euler
explodes in the first impact, implicit Euler reaches only 0.34 m. ([MP4](movies/rec6_same_cost.mp4))*

### 5.4 Motion

At h = 10⁻⁴ s the ball rebounds to 0.474 m with Störmer–Verlet and to 0.458 m with implicit Euler (Figure 4). Explicit
Euler leaves the correct path at 0.27 s, before the impact, because the sheet's exploding vibrations hit the ball. With
implicit Euler the rebound drops to 0.427, 0.394 and 0.339 m at h = 0.5, 1 and 2 ms (Video 6). Even Störmer–Verlet does
not bring the ball back to 0.5 m: about 5% of the energy stays in the vibrating sheet, which is physical.

![Figure 4: height of the ball over time](figures/e5_motion.png)

*Figure 4. Height of the bottom of the ball. Top: all three schemes at h = 10⁻⁴ s. Bottom: implicit Euler for growing h
against Störmer–Verlet.*

![Video 6: implicit Euler with growing time steps](movies/rec5_implicit_euler_bigger_h.gif)

*Video 6. Implicit Euler: the ball bounces lower as h grows, and at 5 ms it falls through the sheet.
([MP4](movies/rec5_implicit_euler_bigger_h.mp4))*

### 5.5 Physical versus numerical dissipation

To add real friction, every particle gets a drag force F = −γmv, so the energy falls at the rate dE/dt = −2γT. With
γ = 0.5 s⁻¹, Störmer–Verlet loses 0.3915 J by 1.2 s at h = 0.1 ms and 0.3917 J at 0.05 ms: the loss does not depend
on h, so it belongs to the model. Implicit Euler without drag loses a similar 0.115–0.534 J, but the amount depends on
h. One run cannot tell the two apart; refining h can (Figure 5).

![Figure 5: physical versus numerical dissipation](figures/e6_physical_vs_numerical.png)

*Figure 5. Left: physical drag with Störmer–Verlet; the curves for h = 0.1 ms (solid) and 0.05 ms (dashed) coincide.
Right: numerical dissipation of implicit Euler without drag, for several h.*

## 6. Conclusion

For an undamped trampoline, Störmer–Verlet is the right choice. It is explicit, second order and needs one force
evaluation per step, its energy error stays bounded, and for a given accuracy it is by far the cheapest. Its one
requirement is h < 2/ω\_max, set here by the contact stiffness (0.5 ms measured, 0.65 ms predicted).

Explicit Euler gains energy at every step, by exactly (1 + h²ω²) per mode, and needs h ≤ 2 µs just to survive one
bounce.

Implicit Euler never explodes, but each step costs about 70 times an explicit one, and it adds numerical dissipation.
This loss is as large as realistic friction and depends on h, so it can be mistaken for physics; refining h separates
the two. It also still needs a step small enough to resolve the contact.

**Limitations.** The penalty contact is not smooth and sets the time step, contact is checked only at the nodes, and
the springs model stretching but not bending. Smooth or constraint-based contact, smaller steps during impacts, or the
implicit midpoint rule (symplectic and unconditionally stable for linear problems) could address this.

## 7. Code and how to run it

The zip file contains the code, all figures, the numbers behind them and the videos. The same files are at
[github.com/almothana05/trampoline-simulation](https://github.com/almothana05/trampoline-simulation).

| File | What it does |
| --- | --- |
| `model.py` | The physics: grid, springs, ball, forces, energies, stiffness matrix |
| `integrators.py` | The three time integration schemes |
| `oscillator.py` | One mass on one spring, with a known exact answer (Section 5.1) |
| `simulate.py` | The time-stepping loop that records each run |
| `tests.py` | The 13 verification checks (Section 4) |
| `experiments.py` | Every experiment, figure and video |
| `plots.py`, `animate.py` | Plotting and video helpers |
| `day1_demo.py` | A first demo (Störmer–Verlet only) |
| `figures/`, `movies/`, `results/` | The figures, the videos (`.gif` and `.mp4`) and the numbers behind every experiment |

You need Python 3 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
python tests.py          # about 30 s: ends with "13 of 13 checks passed"
python experiments.py    # about 8 min: every figure, video and number except the time-step grid of Section 5.3
python experiments.py e7 # recomputes the grid's numbers from the saved runs in results/e7_grid/
```

Single experiments run on their own too, e.g. `python experiments.py e1 e5`. Without the saved runs, `e7` takes about
2 hours (implicit Euler at 1 µs is 1.2 million Newton solves). The MP4 videos need `pip install imageio-ffmpeg`.
