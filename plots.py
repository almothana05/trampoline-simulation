"""
plots.py -- turn simulation results into pictures
=================================================
Every function saves a PNG file, so no window pops up.
"""

import matplotlib

matplotlib.use("Agg")  # draw straight into files, no window needed
import matplotlib.pyplot as plt
import numpy as np


def plot_motion(model, result, path):
    """Height of the ball and of the centre of the sheet over time."""
    t = result.times
    ball_bottom = result.positions[:, model.ball, 2] - model.p.ball_radius
    centre = result.positions[:, model.center_node, 2]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, ball_bottom, label="bottom of the ball")
    ax.plot(t, centre, label="centre of the sheet")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set(xlabel="time [s]", ylabel="height z [m]",
           title=f"Motion  ({result.method}, h = {result.h:g} s)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_energy(result, path):
    """Top: how each kind of energy changes. Bottom: zoom on the total."""
    t, E = result.times, result.energy
    total_change = E["total"] - E["total"][0]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    for key in ["kinetic", "spring", "gravity", "contact"]:
        top.plot(t, E[key] - E[key][0], label=key)
    top.plot(t, total_change, "k", lw=2, label="TOTAL")
    top.set(ylabel="change since t = 0 [J]",
            title="Energy moves between forms, but the TOTAL should stay at 0")
    top.legend(ncol=5, fontsize=8)
    top.grid(alpha=0.3)

    bottom.plot(t, total_change, "k")
    bottom.set(xlabel="time [s]", ylabel="total change [J]",
               title="Zoom on the total: any change here is the integrator's error")
    bottom.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _draw_scene(ax, model, X, title):
    """Draw the sheet as a coloured surface and the ball as a red sphere."""
    N = model.p.N
    half = model.p.side / 2
    # Clip to the drawing box, so an exploded simulation doesn't draw all over the page
    sheet = X[: model.n_nodes].reshape(N, N, 3)
    sx = np.clip(sheet[..., 0], -half, half)
    sy = np.clip(sheet[..., 1], -half, half)
    sz = np.clip(sheet[..., 2], -0.3, 0.7)
    # matplotlib's 3D sorting would hide the ball "behind" the sheet while it sits in the
    # dent, so we fix the drawing order ourselves: sheet first, ball on top.
    ax.computed_zorder = False
    ax.plot_surface(sx, sy, sz, cmap="viridis", vmin=-0.15, vmax=0.0,
                    edgecolor="k", linewidth=0.2, alpha=0.9, zorder=1)

    cx, cy, cz = X[model.ball]
    if abs(cx) < half and abs(cy) < half and -0.3 < cz < 0.7:   # draw the ball only if it is in the box
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, np.pi, 15))
        r = model.p.ball_radius
        ax.plot_surface(cx + r * np.cos(u) * np.sin(v),
                        cy + r * np.sin(u) * np.sin(v),
                        cz + r * np.cos(v), color="tomato", linewidth=0, zorder=2)

    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_zlim(-0.3, 0.7)
    ax.set_box_aspect((1, 1, 1))   # same scale on every axis, so nothing looks stretched
    ax.view_init(elev=20, azim=-60)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(title)


def plot_snapshots(model, result, sample_indices, path):
    """3D pictures of the trampoline at a few chosen moments."""
    fig = plt.figure(figsize=(6 * len(sample_indices), 6))
    for k, s in enumerate(sample_indices):
        ax = fig.add_subplot(1, len(sample_indices), k + 1, projection="3d")
        _draw_scene(ax, model, result.positions[s], f"t = {result.times[s]:.2f} s")
    fig.savefig(path, dpi=120, bbox_inches="tight")  # "tight" = don't cut off titles
    plt.close(fig)
