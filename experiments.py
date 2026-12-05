"""
experiments.py -- every experiment for the report
==================================================

Run everything:      python experiments.py          (takes about 6-8 minutes)
Run only some:       python experiments.py e1 e4

Pictures go to figures/, movies to movies/, numbers to results/.

  E0  one mass on a spring: the three methods side by side (the theory, visible)
  E1  trampoline, SAME time step for all three methods: energy
  E2  trampoline, several time steps per method: how the energy error depends on h
  E3  order of accuracy (one mass on a spring)
  E4  stability: which time steps are safe?
  E5  motion of the ball and the sheet
  E6  physical damping vs numerical damping, and the ball coming to rest
  movies  GIF animations
  recordings  slow-motion GIFs with a live energy/height graph (python experiments.py recordings)
  E7  ONE common grid of time steps (1 µs ... 5 ms, including every h used in E2/E4) for
      all three methods: energy error,
      cost vs accuracy, bounce height. Slow (~2 h the first time), so it only runs when
      asked for: python experiments.py e7

All main experiments simulate T = 1.2 s: the ball falls, bounces once,
and lands a second time.
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

import plots
from animate import animate, animate_with_graph
from integrators import explicit_euler, implicit_euler, stormer_verlet
from model import Params, Trampoline
from oscillator import Oscillator
from simulate import run

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
MOV = os.path.join(HERE, "movies")
RES = os.path.join(HERE, "results")
for folder in (FIG, MOV, RES):
    os.makedirs(folder, exist_ok=True)

T = 1.2                                   # simulated time [s]
METHODS = [stormer_verlet, explicit_euler, implicit_euler]
NAME = {"stormer_verlet": "Störmer–Verlet", "explicit_euler": "Explicit Euler",
        "implicit_euler": "Implicit Euler"}
COLOR = {"stormer_verlet": "tab:blue", "explicit_euler": "tab:red", "implicit_euler": "tab:green"}

MODEL = Trampoline()
DROP_E = MODEL.p.ball_mass * MODEL.p.g * MODEL.p.drop_height   # energy the falling ball brings (~0.98 J)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
_cache = {}


def sim(step, h, t_end=T, damping=0.0):
    """Run (or reuse) one trampoline simulation."""
    key = (step.__name__, h, t_end, damping)
    if key not in _cache:
        print(f"    running {NAME[step.__name__]:15s} h = {h:<7g} T = {t_end} s"
              + (f" damping = {damping}" if damping else ""), flush=True)
        _cache[key] = run(Trampoline(Params(damping=damping)), step, h, t_end)
    return _cache[key]


def dH(res):
    """Change of total energy since t = 0 [J]."""
    return res.energy["total"] - res.energy["total"][0]


def max_error(res):
    """Largest |energy change|; infinite if the run exploded."""
    e = np.abs(dH(res))
    return np.inf if res.blew_up or not np.all(np.isfinite(e)) else e.max()


def fell_through(res, model=MODEL):
    """True if the ball's centre ever got below the centre of the sheet,
    i.e. the time step was too big for the contact force to stop the ball."""
    zb = res.positions[:, model.ball, 2]
    zc = res.positions[:, model.center_node, 2]
    return bool(np.any(zb < zc))


def time_over(res, limit):
    """First time |energy change| exceeds `limit` (None if never)."""
    e = dH(res)
    bad = np.nonzero(~np.isfinite(e) | (np.abs(e) > limit))[0]
    return res.times[bad[0]] if len(bad) else None


def shade_contact(ax, label=True):
    """Grey bands where the ball touches the sheet (from the Verlet reference run)."""
    ref = sim(stormer_verlet, 1e-4)
    touching = (ref.energy["contact"] > 0).astype(int)
    edges = np.diff(touching)
    starts = list(ref.times[1:][edges == 1])
    ends = list(ref.times[1:][edges == -1])
    if len(ends) < len(starts):
        ends.append(ref.times[-1])
    for k, (a, b) in enumerate(zip(starts, ends)):
        ax.axvspan(a, b, color="0.88", zorder=0,
                   label="ball touches sheet" if (label and k == 0) else None)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    saved figures/{name}")


class Notes:
    """Collects the numbers of one experiment, prints them and saves them in results/."""

    def __init__(self, name):
        self.path = os.path.join(RES, f"{name}.txt")
        self.lines = []

    def __call__(self, text):
        print("    " + text)
        self.lines.append(text)

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


# ----------------------------------------------------------------------
# E0: the three methods on one mass on a spring
# ----------------------------------------------------------------------
def e0():
    note = Notes("e0_oscillator")
    osc = Oscillator()                      # w = 1, starts at x = 1, at rest
    h, t_end = 0.1, 30.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    th = np.linspace(0, 2 * np.pi, 300)
    ax1.plot(np.cos(th), np.sin(th), "k--", lw=1.5, label="exact solution (circle)")

    for step in METHODS:
        r = run(osc, step, h, t_end, record_dt=h)
        x, v = r.positions[:, 0, 0], r.velocities[:, 0, 0]
        ratio = r.energy["total"] / r.energy["total"][0]
        ax1.plot(x, v, color=COLOR[step.__name__], lw=1.2, label=NAME[step.__name__])
        ax2.plot(r.times, ratio, color=COLOR[step.__name__], lw=2, label=NAME[step.__name__])
        note(f"{NAME[step.__name__]}: energy after {t_end:g} time units = {ratio[-1]:.4f} x start")

    n = np.arange(0, round(t_end / h) + 1)
    ax2.plot(n * h, (1 + h * h) ** n, "k:", lw=1.5, label="theory: (1 + h²ω²)ⁿ and (1 + h²ω²)⁻ⁿ")
    ax2.plot(n * h, (1 + h * h) ** -n, "k:", lw=1.5)
    ax1.set(xlabel="position x", ylabel="velocity v",
            title="Phase space: Explicit Euler spirals OUT, Implicit Euler spirals IN")
    ax1.set_aspect("equal")
    ax1.legend(fontsize=8, loc="upper right")
    ax2.set_yscale("log")
    ax2.set(xlabel="time", ylabel="energy / starting energy  (log scale)",
            title=f"Energy  (one mass on a spring, ω = 1, h = {h})")
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    save(fig, "e0_oscillator.png")
    note.save()


# ----------------------------------------------------------------------
# E1: trampoline, same h for all three methods
# ----------------------------------------------------------------------
def e1():
    note = Notes("e1_same_h")
    h = 1e-4
    runs = [sim(step, h) for step in METHODS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for r in runs:
        ax1.plot(r.times, dH(r), color=COLOR[r.method], lw=2, label=NAME[r.method])
    ax1.set_yscale("symlog", linthresh=1e-2)
    ax1.set(xlabel="time [s]", ylabel="total energy change [J]  (symlog scale)",
            title=f"All three methods, h = {h:g} s")
    for r in (runs[0], runs[2]):
        ax2.plot(r.times, dH(r), color=COLOR[r.method], lw=2, label=NAME[r.method])
    ax2.set(xlabel="time [s]", ylabel="total energy change [J]",
            title="Zoom: Verlet vs Implicit Euler (normal scale)")
    for ax in (ax1, ax2):
        shade_contact(ax)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xlim(0, T)
    save(fig, "e1_energy_same_h.png")

    plots.plot_energy(runs[0], os.path.join(FIG, "e1_verlet_energy_components.png"))
    print("    saved figures/e1_verlet_energy_components.png")

    for r in runs:
        t_bad = time_over(r, DROP_E)
        note(f"{NAME[r.method]} (h = {h:g}): largest |energy change| before blow-up = "
             f"{np.nanmax(np.abs(dH(r))):.3g} J; energy change at end = {dH(r)[-1]:+.3g} J; "
             f"error > ball energy at t = {t_bad}; stopped early (exploded): {r.blew_up} "
             f"at t = {r.times[-1]:.3f} s; runtime {r.runtime:.1f} s")
    note.save()


# ----------------------------------------------------------------------
# E2: energy error vs time step
# ----------------------------------------------------------------------
HS = {
    "stormer_verlet": [5e-5, 1e-4, 2e-4, 4e-4],
    "explicit_euler": [1e-5, 2e-5, 5e-5, 1e-4],
    "implicit_euler": [1e-4, 2e-4, 5e-4, 1e-3, 2e-3],
}


def e2():
    note = Notes("e2_energy_vs_h")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, step in zip(axes, METHODS):
        hs = HS[step.__name__]
        shades = plt.cm.viridis(np.linspace(0, 0.85, len(hs)))
        for h, c in zip(hs, shades):
            r = sim(step, h)
            ax.plot(r.times, dH(r), color=c, lw=1.6, label=f"h = {h:g} s")
        if step is explicit_euler:
            ax.set_yscale("symlog", linthresh=1e-3)
        ax.set(xlabel="time [s]", ylabel="total energy change [J]", title=NAME[step.__name__])
        shade_contact(ax)
        ax.set_xlim(0, T)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    save(fig, "e2_energy_vs_h.png")

    # one summary picture: size of the energy error vs h (log-log)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    hv = np.array(HS["stormer_verlet"])
    ev = np.array([max_error(sim(stormer_verlet, h)) for h in hv])
    hi = np.array(HS["implicit_euler"])
    ei = np.array([-dH(sim(implicit_euler, h))[-1] for h in hi])
    he = np.array(HS["explicit_euler"])
    ee = np.array([dH(sim(explicit_euler, h))[np.searchsorted(sim(explicit_euler, h).times, 0.2)]
                   for h in he])
    ax.loglog(hv, ev, "o-", color=COLOR["stormer_verlet"], label="Verlet: largest |energy error| in 1.2 s")
    ax.loglog(hi, ei, "s-", color=COLOR["implicit_euler"], label="Implicit Euler: energy LOST by 1.2 s")
    ax.loglog(he, ee, "^-", color=COLOR["explicit_euler"], label="Explicit Euler: energy GAINED by 0.2 s")
    href = np.array([1e-5, 2e-3])
    ax.loglog(href, ev[0] * (href / hv[0]) ** 2, "k:", lw=1, label="slope 2 (error ∝ h²)")
    ax.loglog(href, ei[0] * (href / hi[0]) ** 1, "k--", lw=1, label="slope 1 (error ∝ h)")
    ax.set(xlabel="time step h [s]", ylabel="energy error [J]",
           title="How the energy error depends on the time step")
    ax.set_ylim(1e-6, 10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    save(fig, "e2_error_vs_h.png")

    def local_slopes(hs, es):
        """Slope between neighbouring points on the log-log plot."""
        return ", ".join(f"{np.log(es[k + 1] / es[k]) / np.log(hs[k + 1] / hs[k]):.2f}"
                         for k in range(len(hs) - 1))

    for h, e in zip(hv, ev):
        note(f"Verlet h = {h:g}: largest |energy error| = {e:.3e} J ({100 * e / DROP_E:.3f}% of ball energy)")
    for h, e in zip(hi, ei):
        note(f"Implicit Euler h = {h:g}: energy lost by T = {e:.3e} J ({100 * e / DROP_E:.1f}% of ball energy)")
    for h, e in zip(he, ee):
        note(f"Explicit Euler h = {h:g}: energy gained by t = 0.2 s = {e:.3e} J")
    note(f"Slopes between neighbouring h (log-log): Verlet {local_slopes(hv, ev)}; "
         f"Implicit Euler {local_slopes(hi, ei)}; Explicit Euler {local_slopes(he, ee)}")
    note("Note: the trampoline does not follow the clean slopes of the single oscillator. "
         "Verlet's energy jumps only at impacts (contact force is not smooth); Implicit Euler removes "
         "ALL the energy of the fastest sheet vibrations even at small h, so its loss shrinks slower than h.")
    note.save()


# ----------------------------------------------------------------------
# E3: order of accuracy (one mass on a spring, exact answer known)
# ----------------------------------------------------------------------
def e3():
    note = Notes("e3_order")
    osc = Oscillator()
    t_end = 10.0
    hs = np.array([0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625])
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for step in METHODS:
        errs = []
        for h in hs:
            X, V = osc.initial_state()
            for _ in range(round(t_end / h)):
                X, V = step(osc, X, V, h)
            xe, ve = osc.exact(t_end)
            errs.append(np.hypot(X[0, 0] - xe, V[0, 0] - ve))
        errs = np.array(errs)
        slope = np.polyfit(np.log(hs[2:]), np.log(errs[2:]), 1)[0]
        ax.loglog(hs, errs, "o-", color=COLOR[step.__name__], label=f"{NAME[step.__name__]} (slope {slope:.2f})")
        note(f"{NAME[step.__name__]}: errors {', '.join(f'{e:.2e}' for e in errs)}; fitted order {slope:.2f}")
    ax.loglog(hs, 0.5 * hs, "k--", lw=1, label="slope 1")
    ax.loglog(hs, 0.05 * hs**2, "k:", lw=1, label="slope 2")
    ax.set(xlabel="time step h", ylabel=f"error at t = {t_end:g}",
           title="Order of accuracy: halve h -> Euler error halves, Verlet error /4")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    save(fig, "e3_order.png")
    note.save()


# ----------------------------------------------------------------------
# E4: stability
# ----------------------------------------------------------------------
def omega_max(model, X):
    """Fastest vibration frequency of the system at positions X [rad/s].
    = square root of the largest eigenvalue of M^-1/2 (-K) M^-1/2."""
    free = np.flatnonzero(np.repeat(model.free, 3))
    K = model.stiffness_matrix(X)[free][:, free]
    s = sp.diags(1 / np.sqrt(np.repeat(model.mass, 3)[free]))
    lam = eigsh(s @ (-K) @ s, k=1, which="LA", return_eigenvectors=False)[0]
    return np.sqrt(lam)


def e4():
    note = Notes("e4_stability")
    ref = sim(stormer_verlet, 1e-4)
    X0, _ = MODEL.initial_state()
    deepest = np.argmax(ref.energy["contact"])
    w_flat, w_contact = omega_max(MODEL, X0), omega_max(MODEL, ref.positions[deepest])
    h_flat, h_contact = 2 / w_flat, 2 / w_contact
    note(f"Fastest vibration, flat sheet:        w_max = {w_flat:.0f} rad/s -> Verlet limit 2/w = {h_flat:.2e} s")
    note(f"Fastest vibration, ball pressed in:   w_max = {w_contact:.0f} rad/s -> Verlet limit 2/w = {h_contact:.2e} s")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # (a) Verlet
    hv = [2e-4, 3e-4, 4e-4, 5e-4, 6e-4, 7e-4, 8e-4, 1e-3, 1.2e-3, 1.4e-3, 1.6e-3]
    TOP = 1e7   # where we draw runs that exploded completely
    for h in hv:
        r = sim(stormer_verlet, h)
        err = max_error(r)
        stable = np.isfinite(err) and err < DROP_E
        y = err if np.isfinite(err) else TOP
        ax1.plot(h, y, "o" if stable else "X", ms=9,
                 color=COLOR["stormer_verlet"] if stable else "tab:red")
        note(f"Verlet h = {h:g}: largest |energy error| = {err:.3g} J -> {'stable' if stable else 'UNSTABLE'}"
             + (f" (exploded at t = {r.times[-1]:.3f} s)" if r.blew_up else ""))
    ax1.axvline(h_contact, color="k", ls="--", lw=1, label=f"theory limit during contact ({h_contact * 1e3:.2f} ms)")
    ax1.axvline(h_flat, color="k", ls=":", lw=1, label=f"theory limit without contact ({h_flat * 1e3:.2f} ms)")
    ax1.axhline(DROP_E, color="0.5", lw=1, label="energy of the falling ball")
    ax1.plot([], [], "o", color=COLOR["stormer_verlet"], label="stable")
    ax1.plot([], [], "X", color="tab:red", label="unstable")
    ax1.text(1.3e-3, TOP * 0.25, "exploded", ha="center", va="top", fontsize=8, color="tab:red")
    ax1.set(xscale="log", yscale="log", ylim=(1e-3, TOP * 5), xlabel="time step h [ms]",
            ylabel="largest |energy error| [J]", title="Störmer–Verlet: stable only below 2/ω_max")
    ticks = [2e-4, 3e-4, 5e-4, 7e-4, 1e-3, 1.6e-3]
    ax1.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax1.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t * 1e3:g}" for t in ticks]))
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.legend(fontsize=7, loc="upper left")

    # (b) Explicit Euler
    he = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4]
    tb = []
    for h in he:
        t_bad = time_over(sim(explicit_euler, h), DROP_E)
        tb.append(t_bad if t_bad is not None else np.nan)
        note(f"Explicit Euler h = {h:g}: energy error passes the ball's energy at t = {t_bad} s")
    ax2.semilogx(he, tb, "^-", color=COLOR["explicit_euler"], ms=8)
    ax2.axhline(0.324, color="0.5", ls="--", lw=1, label="ball first touches the sheet (0.32 s)")
    ax2.set(xlabel="time step h [s]", ylabel="time until the simulation is ruined [s]",
            title="Explicit Euler: unstable for EVERY h\n(smaller h only delays the explosion)")
    ax2.set_ylim(0, T)
    ax2.legend(fontsize=8)

    # (c) Implicit Euler
    hi = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3]
    good_h, good_lost = [], []
    for h in hi:
        r = sim(implicit_euler, h)
        lost = -dH(r)[-1] / DROP_E * 100
        through = fell_through(r)
        note(f"Implicit Euler h = {h:g}: finite = {np.isfinite(dH(r)).all()}, "
             f"energy lost by T = {lost:.1f}% of the ball's energy"
             + ("  -> BALL FELL THROUGH THE SHEET (contact not resolved; energy meaningless)" if through else ""))
        if through:
            ax3.plot(h, 95, "X", color="tab:red", ms=11)
            ax3.annotate("ball fell\nthrough the sheet", (h, 95), xytext=(-12, -40),
                         textcoords="offset points", ha="right", fontsize=8, color="tab:red")
        else:
            good_h.append(h)
            good_lost.append(lost)
    ax3.semilogx(good_h, good_lost, "s-", color=COLOR["implicit_euler"], ms=8)
    ax3.set(ylim=(0, 105), xlabel="time step h [s]", ylabel="energy lost by t = 1.2 s [% of ball energy]",
            title="Implicit Euler: never explodes\n(but loses more energy as h grows)")

    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3, which="both")
    save(fig, "e4_stability.png")
    note.save()


# ----------------------------------------------------------------------
# E5: motion
# ----------------------------------------------------------------------
def bounce_height(res, model=MODEL):
    """Highest point of the ball's bottom during the first bounce (0.45 s - 1.0 s)."""
    zb = res.positions[:, model.ball, 2] - model.p.ball_radius
    window = (res.times > 0.45) & (res.times < 1.0)
    return zb[window].max() if window.any() and np.isfinite(zb[window]).all() else np.nan


def e5():
    note = Notes("e5_motion")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9))
    h = 1e-4
    for step in METHODS:
        r = sim(step, h)
        zb = r.positions[:, MODEL.ball, 2] - MODEL.p.ball_radius
        ax1.plot(r.times, zb, color=COLOR[step.__name__], lw=2, label=f"ball, {NAME[step.__name__]}")
        if step is explicit_euler:
            t_bad = time_over(r, DROP_E)
            ax1.axvline(t_bad, color=COLOR["explicit_euler"], ls=":", lw=1.5,
                        label=f"Explicit Euler ruined (t = {t_bad:.2f} s)")
    ref = sim(stormer_verlet, h)
    ax1.plot(ref.times, ref.positions[:, MODEL.center_node, 2], color="0.4", lw=1,
             label="sheet centre, Verlet")
    ax1.set(ylim=(-0.25, 0.6), xlabel="time [s]", ylabel="height [m]",
            title=f"Bottom of the ball, same time step h = {h:g} s")
    ax1.legend(fontsize=8, loc="upper right")

    zb = ref.positions[:, MODEL.ball, 2] - MODEL.p.ball_radius
    ax2.plot(ref.times, zb, "k", lw=2.5, label=f"Verlet h = {h:g} s (reference)")
    note(f"Bounce height, Verlet h = {h:g}: {bounce_height(ref):.3f} m (dropped from {MODEL.p.drop_height} m)")
    hs = [1e-4, 5e-4, 1e-3, 2e-3]
    for hh, c in zip(hs, plt.cm.Greens(np.linspace(0.45, 1.0, len(hs)))):
        r = sim(implicit_euler, hh)
        ax2.plot(r.times, r.positions[:, MODEL.ball, 2] - MODEL.p.ball_radius, color=c, lw=1.8,
                 label=f"Implicit Euler h = {hh:g} s")
        note(f"Bounce height, Implicit Euler h = {hh:g}: {bounce_height(r):.3f} m")
    for hh in [2e-4, 4e-4]:
        note(f"Bounce height, Verlet h = {hh:g}: {bounce_height(sim(stormer_verlet, hh)):.3f} m")
    ax2.set(ylim=(-0.25, 0.6), xlabel="time [s]", ylabel="height [m]",
            title="Implicit Euler: the bigger h, the lower the bounce (numerical damping)")
    ax2.legend(fontsize=8, loc="upper right")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.set_xlim(0, T)
    save(fig, "e5_motion.png")
    note.save()


# ----------------------------------------------------------------------
# E6: physical vs numerical damping, ball coming to rest
# ----------------------------------------------------------------------
def e6():
    note = Notes("e6_damping")
    gamma = 0.5
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for hh, ls in [(1e-4, "-"), (5e-5, "--")]:
        r = sim(stormer_verlet, hh, damping=gamma)
        ax1.plot(r.times, dH(r), color="tab:purple", ls=ls, lw=2,
                 label=f"Verlet + drag γ = {gamma} 1/s, h = {hh:g} s")
        note(f"PHYSICAL: Verlet with drag gamma = {gamma}, h = {hh:g}: energy change at T = {dH(r)[-1]:+.4f} J")
    r0 = sim(stormer_verlet, 1e-4)
    ax1.plot(r0.times, dH(r0), color=COLOR["stormer_verlet"], lw=1.5, label="Verlet, no drag")
    ax1.set(xlabel="time [s]", ylabel="total energy change [J]",
            title="PHYSICAL damping: same loss for both h\n(it belongs to the model)")

    hs = [2e-3, 1e-3, 5e-4, 2e-4, 1e-4]
    for hh, c in zip(hs, plt.cm.Greens(np.linspace(1.0, 0.4, len(hs)))):
        r = sim(implicit_euler, hh)
        ax2.plot(r.times, dH(r), color=c, lw=2, label=f"Implicit Euler, no drag, h = {hh:g} s")
        note(f"NUMERICAL: Implicit Euler (no drag), h = {hh:g}: energy change at T = {dH(r)[-1]:+.4f} J")
    ax2.set(xlabel="time [s]",
            title="NUMERICAL damping: shrinks as h -> 0\n(it belongs to the method, not the physics)")
    for ax in (ax1, ax2):
        shade_contact(ax)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
        ax.set_xlim(0, T)
    save(fig, "e6_physical_vs_numerical.png")

    # the ball comes to rest (stronger drag, longer time)
    gamma_rest, t_rest = 2.0, 4.0
    r = sim(stormer_verlet, 1e-4, t_end=t_rest, damping=gamma_rest)
    zb = r.positions[:, MODEL.ball, 2] - MODEL.p.ball_radius
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.plot(r.times, zb, color="tomato", lw=2, label="bottom of the ball")
    ax1.plot(r.times, r.positions[:, MODEL.center_node, 2], color="0.4", lw=1.2, label="sheet centre")
    ax1.set(ylabel="height [m]", title=f"With drag (γ = {gamma_rest} 1/s) the ball comes to rest")
    ax1.legend(fontsize=8)
    ax2.plot(r.times, r.energy["kinetic"], color="tab:orange", lw=1.5, label="kinetic energy")
    ax2.plot(r.times, dH(r), "k", lw=2, label="total energy change")
    ax2.set(xlabel="time [s]", ylabel="energy [J]")
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    save(fig, "e6_ball_comes_to_rest.png")
    last = r.times > t_rest - 0.5
    note(f"Ball at rest: in the last 0.5 s the ball bottom stays between {zb[last].min():.4f} and "
         f"{zb[last].max():.4f} m; kinetic energy at end {r.energy['kinetic'][-1]:.2e} J")
    note.save()


# ----------------------------------------------------------------------
# Movies
# ----------------------------------------------------------------------
def movies():
    h_cmp = 5e-4
    print("    making movies (about a minute)...", flush=True)
    animate(MODEL, [sim(stormer_verlet, 1e-4)], ["Störmer–Verlet, h = 0.0001 s"],
            os.path.join(MOV, "trampoline_verlet.gif"))
    runs = [sim(step, h_cmp) for step in METHODS]
    animate(MODEL, runs, [f"{NAME[r.method]}, h = {h_cmp:g} s" for r in runs],
            os.path.join(MOV, "compare_methods.gif"))
    damped = Trampoline(Params(damping=2.0))
    animate(damped, [sim(stormer_verlet, 1e-4, t_end=4.0, damping=2.0)],
            ["Verlet + drag (γ = 2 1/s): the ball comes to rest"],
            os.path.join(MOV, "ball_comes_to_rest.gif"))
    print("    saved movies/trampoline_verlet.gif, compare_methods.gif, ball_comes_to_rest.gif")


def recordings():
    """Slow-motion movies with a live graph under the 3D view (one per finding)."""
    print("    making recordings (about 5 minutes)...", flush=True)
    ms = lambda h: f"h = {h * 1e3:g} ms"

    def make(name, runs, labels, **kw):
        animate_with_graph(MODEL, runs, labels, os.path.join(MOV, name), **kw)
        print(f"    saved movies/{name}", flush=True)

    r = sim(stormer_verlet, 1e-4)
    make("rec1_verlet_energy.gif", [r], [f"Störmer–Verlet, {ms(1e-4)}"], graph="components",
         title="Energy changes form, but the TOTAL stays constant")

    runs = [sim(step, 1e-4) for step in METHODS]
    make("rec2_three_methods_same_h.gif", runs, [NAME[r.method] for r in runs], graph="energy",
         colors=[COLOR[r.method] for r in runs], ylim=(-0.3, 1.0), t_end=T,
         title=f"Same time step ({ms(1e-4)}) for all three methods")

    hs = [1e-4, 5e-5, 1e-5]
    make("rec3_explicit_euler_smaller_h.gif", [sim(explicit_euler, h) for h in hs],
         [f"Explicit Euler, {ms(h)}" for h in hs], graph="energy",
         colors=["#fc8d59", "#d7301f", "#7f0000"], ylim=(-0.3, 1.0), t_end=T,
         title="Explicit Euler: a smaller time step only DELAYS the explosion")

    hs = [5e-4, 6e-4, 1.2e-3]
    make("rec4_verlet_stability_limit.gif", [sim(stormer_verlet, h) for h in hs],
         [f"Störmer–Verlet, {ms(h)}" for h in hs], graph="energy",
         colors=["#6baed6", "#2171b5", "#08306b"], ylim=(-0.5, 2.0), t_end=T,
         title="Störmer–Verlet: safe up to h ≈ 0.5 ms, unstable above that")

    hs = [1e-4, 1e-3, 5e-3]
    make("rec5_implicit_euler_bigger_h.gif", [sim(implicit_euler, h) for h in hs],
         [f"Implicit Euler, {ms(h)}" for h in hs], graph="height",
         colors=["#74c476", "#238b45", "#00441b"], ylim=(-0.3, 0.65), t_end=T,
         title="Implicit Euler: bigger time step = lower bounce; at 5 ms the ball falls through")

    rec6_same_cost()


def rec6_same_cost():
    """One recording: each method gets about the same computer time (5-10 s in E7)."""
    runs = [sim(stormer_verlet, 1e-4), sim(explicit_euler, 2e-5), sim(implicit_euler, 2e-3)]
    labels = ["Störmer–Verlet, h = 0.1 ms", "Explicit Euler, h = 0.02 ms", "Implicit Euler, h = 2 ms"]
    animate_with_graph(MODEL, runs, labels, os.path.join(MOV, "rec6_same_cost.gif"), graph="height",
                       colors=[COLOR[r.method] for r in runs], ylim=(-0.3, 0.65), t_end=T,
                       title="About the same computer time for each (5-10 s): only Verlet gets the bounce right")
    print("    saved movies/rec6_same_cost.gif", flush=True)


# ----------------------------------------------------------------------
# E7: ONE common grid of time steps for all three methods
# ----------------------------------------------------------------------
# Every method runs at every h, from 1 microsecond to 5 milliseconds. This is slow the first
# time (about 2 hours: Implicit Euler at 1 us is 1.2 million Newton solves), so every run is
# saved in results/e7_grid/ as soon as it finishes. Running e7 again only does the missing runs
# and then redraws the figure from the saved files.
MAIN = [1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3]
# plus every other h that E2/E4 used, so the grid is dense where Verlet goes from accurate (0.2 ms)
# through its 0.4 ms bump to unstable (0.6 ms and up)
EXTRA = [3e-4, 4e-4, 6e-4, 7e-4, 8e-4, 1.2e-3, 1.4e-3, 1.6e-3]
GRID = sorted(MAIN + EXTRA)
GRID_DIR = os.path.join(RES, "e7_grid")
STEP = {s.__name__: s for s in METHODS}


def _hlabel(h):
    """1e-6 -> '1 µs', 2e-3 -> '2 ms'."""
    return f"{h * 1e6:g} µs" if h < 1e-3 else f"{h * 1e3:g} ms"


def _grid_file(method, h):
    tag = f"{h:.0e}" if float(f"{h:.0e}") == h else f"{h:.1e}"     # 1e-03, but 1.2e-03
    return os.path.join(GRID_DIR, f"{method}_h{tag}.npz")


def _grid_run(task):
    """Run ONE (method, h) pair and save what E7 needs. Called in a separate process."""
    method, h = task
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = run(Trampoline(), STEP[method], h, T)
    newton_warnings = sum("Newton" in str(w.message) for w in caught)
    np.savez(_grid_file(method, h), times=r.times, dH=dH(r),
             ball_z=r.positions[:, MODEL.ball, 2], blew_up=r.blew_up, runtime=r.runtime,
             fell_through=fell_through(r), newton_warnings=newton_warnings)
    return method, h, r.runtime


def _grid_summary(d):
    """Status, largest |energy error| [J] and bounce height [m] of one saved run.

    status: 'exploded'     numbers became infinite / the run was stopped
            'fell through' the ball passed through the sheet (contact not resolved)
            'ruined'       energy error bigger than the energy the ball brings
            'ok'           everything else
    """
    e = np.abs(d["dH"])
    err = e.max() if (np.all(np.isfinite(e)) and not d["blew_up"]) else np.inf
    if not np.isfinite(err):
        status = "exploded"
    elif d["fell_through"]:
        status = "fell through"
    elif err > DROP_E:
        status = "ruined"
    else:
        status = "ok"
    after = d["times"] > 0.5                         # after the first bounce
    bounce = (d["ball_z"][after] - MODEL.p.ball_radius).max() if status == "ok" else np.nan
    return status, err, bounce


def e7_run():
    """Do every (method, h) run of the grid that is not saved yet, several at a time."""
    os.makedirs(GRID_DIR, exist_ok=True)
    todo = [(s.__name__, h) for s in METHODS for h in GRID if not os.path.exists(_grid_file(s.__name__, h))]
    if not todo:
        return
    # longest first: an Implicit Euler step costs ~30 explicit ones, and small h = many steps
    cost = {"explicit_euler": 1, "stormer_verlet": 2, "implicit_euler": 30}
    todo.sort(key=lambda t: cost[t[0]] / t[1], reverse=True)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"                        # one core per run, so runtimes are comparable
    workers = max(1, min(len(todo), (os.cpu_count() or 2) // 2 - 1))
    print(f"    {len(todo)} runs to do, {workers} at a time "
          f"(the slowest, Implicit Euler at 1 µs, takes 1-2 hours)", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_grid_run, t) for t in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            method, h, rt = fut.result()
            print(f"    [{k}/{len(todo)}] {NAME[method]:15s} h = {_hlabel(h):7s} done in {rt:7.1f} s", flush=True)


def e7_plot():
    """Figure + numbers from whatever grid runs are saved (missing ones are skipped)."""
    note = Notes("e7_grid")
    rows = {}
    for s in METHODS:
        for h in GRID:
            f = _grid_file(s.__name__, h)
            if os.path.exists(f):
                with np.load(f) as d:
                    d = {k: d[k] for k in d.files}
                rows[s.__name__, h] = (*_grid_summary(d), float(d["runtime"]), int(d["newton_warnings"]))
    missing = len(METHODS) * len(GRID) - len(rows)
    if missing:
        note(f"WARNING: {missing} of {len(METHODS) * len(GRID)} runs are not done yet; they are left out.")

    # Verlet's theoretical stability limit while the ball presses into the sheet (as in E4)
    ref = sim(stormer_verlet, 1e-4)
    h_contact = 2 / omega_max(MODEL, ref.positions[np.argmax(ref.energy["contact"])])

    TOP = 1e6                                       # failed runs above this are drawn at TOP
    ROW = {"explicit_euler": 1, "stormer_verlet": 5, "implicit_euler": 25}   # exploded runs: one row per method
    MARK = {"stormer_verlet": "o", "explicit_euler": "^", "implicit_euler": "s"}
    OFFSET = {"stormer_verlet": (4, 3), "explicit_euler": (4, -10), "implicit_euler": (4, 3)}
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 5.5))
    for s in METHODS:
        m, c = s.__name__, COLOR[s.__name__]
        got = [(h, *rows[m, h]) for h in GRID if (m, h) in rows]
        ok = [g for g in got if g[1] == "ok"]
        bad = [g for g in got if g[1] != "ok"]
        if ok:
            h_ok, err_ok, b_ok, rt_ok = (np.array([g[i] for g in ok]) for i in (0, 2, 3, 4))
            ax1.loglog(h_ok, err_ok, MARK[m] + "-", color=c, ms=6, label=NAME[m])
            ax2.loglog(rt_ok, err_ok, MARK[m] + "-", color=c, ms=6, label=NAME[m])
            for h, e, rt in zip(h_ok, err_ok, rt_ok):
                # label only the 1-2-5 steps (or it gets crowded), plus Verlet's 0.4 ms bump
                if h in MAIN or (m == "stormer_verlet" and h == 4e-4):
                    ax2.annotate(_hlabel(h), (rt, e), textcoords="offset points", xytext=OFFSET[m],
                                 fontsize=6.5, color=c)
            ax3.semilogx(h_ok, b_ok, MARK[m] + "-", color=c, ms=6, label=NAME[m])
        first_fall = True
        for h, status, err, _, _, _ in bad:
            y = TOP * ROW[m] if not np.isfinite(err) else min(err, TOP)
            ax1.plot(h, y, "X", color=c, ms=9, mec="k", mew=0.6)
            if status == "fell through" and first_fall:
                first_fall = False
                ax1.annotate("ball fell\nthrough", (h, y), textcoords="offset points",
                             xytext=(-8, 8), ha="right", fontsize=7, color=c)
    ax1.text(1.1e-6, TOP * 5, "exploded (energy → ∞) →", fontsize=7, va="center", color="0.3")
    ax1.plot([], [], "X", color="0.6", mec="k", mew=0.6, ms=9, label="failed (exploded / ruined / fell through)")
    ax1.axhline(DROP_E, color="0.5", lw=1, label="energy of the falling ball")
    ax1.axvline(h_contact, color="k", ls="--", lw=1, label=f"Verlet limit 2/ω_max ({h_contact * 1e3:.2f} ms)")
    href = np.array([GRID[0], 1e-3])
    for m, p, ls in (("stormer_verlet", 2, ":"), ("implicit_euler", 1, "-.")):
        if (m, GRID[0]) in rows and rows[m, GRID[0]][0] == "ok":
            e0 = rows[m, GRID[0]][1]
            ax1.loglog(href, e0 * (href / GRID[0]) ** p, "k" + ls, lw=0.8,
                       label=f"slope {p} (error ∝ {'h²' if p == 2 else 'h'})")
    ax1.set(xlabel="time step h [s]", ylabel="largest |energy error| in 1.2 s [J]", ylim=(1e-9, TOP * 100),
            title="Energy error vs time step (same h for all three)")
    ax1.legend(fontsize=7, loc="lower right")
    ax1.grid(alpha=0.3, which="both")

    ax2.set(xlabel="computer time for 1.2 s of motion [s]", ylabel="largest |energy error| [J]",
            title="Cost vs accuracy (work-precision)\nlower-left is better; failed runs left out")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, which="both")

    ax3.axhline(MODEL.p.drop_height, color="0.5", ls=":", lw=1, label="drop height (no energy lost)")
    ax3.set(xlabel="time step h [s]", ylabel="bounce height after the first impact [m]",
            title="What the simulation predicts\n(failed runs left out)")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3, which="both")
    save(fig, "e7_grid.png")

    for s in METHODS:
        m = s.__name__
        note(f"--- {NAME[m]}")
        for h in GRID:
            if (m, h) not in rows:
                continue
            status, err, bounce, rt, nw = rows[m, h]
            note(f"h = {_hlabel(h):7s}: {status:12s} largest |energy error| = {err:.3e} J "
                 f"({100 * err / DROP_E:.3g}% of ball energy); bounce = {bounce:.3f} m; runtime {rt:.1f} s"
                 + (f"; Newton warnings {nw}" if nw else ""))
        ok = [(h, rows[m, h][1]) for h in GRID if (m, h) in rows and rows[m, h][0] == "ok"]
        if len(ok) > 1:
            slopes = ", ".join(f"{np.log(e2 / e1) / np.log(h2 / h1):.2f}" for (h1, e1), (h2, e2) in zip(ok, ok[1:]))
            note(f"local log-log slopes of the energy error (between neighbouring h): {slopes}")
    note("Runtimes were measured with several runs in parallel, one CPU core each.")
    note.save()


def e7():
    e7_run()
    e7_plot()


ALL = {"e0": e0, "e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "movies": movies,
       "recordings": recordings, "e7": e7}
SLOW = {"e7"}   # not part of a plain "python experiments.py"; run it with "python experiments.py e7"

if __name__ == "__main__":
    chosen = sys.argv[1:] or [k for k in ALL if k not in SLOW]
    for name in chosen:
        print(f"=== {name} ===", flush=True)
        ALL[name]()
    print("done")
