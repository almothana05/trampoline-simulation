"""
animate.py -- make GIF movies of the trampoline
================================================

    animate(model, [result1, result2], ["label 1", "label 2"], "movie.gif")

One 3D panel per result, side by side, all showing the same moment in time.
If a simulation's energy explodes, its panel freezes and says "BLEW UP".
"""

import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from plots import _draw_scene


def save_mp4_copy(gif_path):
    """Also save an .mp4 video next to the GIF (plays everywhere, e.g. phones, PowerPoint).
    Needs:  pip install imageio-ffmpeg   (without it, only the GIF is made)."""
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    mp4_path = os.path.splitext(gif_path)[0] + ".mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", gif_path,
                    "-r", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", mp4_path], check=True)
    return mp4_path


def _blow_up_time(model, res):
    """First time the total energy is off by more than the falling ball's
    energy, i.e. the result is clearly garbage. None if that never happens."""
    drop_energy = model.p.ball_mass * model.p.g * model.p.drop_height
    change = np.abs(res.energy["total"] - res.energy["total"][0])
    bad = np.nonzero(~np.isfinite(change) | (change > drop_energy))[0]
    return res.times[bad[0]] if len(bad) else None


def animate(model, results, labels, path, t_end=None, fps=25, dpi=70):
    t_end = t_end if t_end is not None else max(r.times[-1] for r in results)
    frame_times = np.arange(0.0, t_end + 1e-9, 1.0 / fps)
    blow_ups = [_blow_up_time(model, r) for r in results]

    fig = plt.figure(figsize=(5 * len(results), 5))
    axes = [fig.add_subplot(1, len(results), k + 1, projection="3d") for k in range(len(results))]

    def draw(frame):
        t = frame_times[frame]
        for ax, res, label, t_bad in zip(axes, results, labels, blow_ups):
            ax.cla()
            exploded = t_bad is not None and t >= t_bad
            t_show = min(t, t_bad) if exploded else t          # freeze at the blow-up moment
            s = min(np.searchsorted(res.times, t_show), len(res.times) - 1)
            title = f"{label}\nt = {t:.2f} s"
            if exploded:
                title += f"   BLEW UP at {t_bad:.2f} s"
            _draw_scene(ax, model, res.positions[s], title)

    anim = FuncAnimation(fig, draw, frames=len(frame_times))
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    save_mp4_copy(path)


# ----------------------------------------------------------------------
# Recordings: 3D view on top, a graph that draws itself underneath
# ----------------------------------------------------------------------
def _energy_change(res):
    return res.energy["total"] - res.energy["total"][0]


def _curves(model, results, labels, colors, graph):
    """What to draw in the graph: a list of (label, times, values, colour, line width)."""
    if graph == "components":           # one run, split into its energy forms
        E = results[0].energy
        t = results[0].times
        change = lambda key: E[key] - E[key][0]
        return [("movement (kinetic)", t, change("kinetic"), "tab:orange", 1.5),
                ("height (gravity)", t, change("gravity"), "tab:purple", 1.5),
                ("stretch (springs + contact)", t, change("spring") + change("contact"), "tab:cyan", 1.5),
                ("TOTAL", t, _energy_change(results[0]), "k", 2.8)]
    if graph == "energy":                # one curve per run: how far the total energy has drifted
        return [(lab, r.times, _energy_change(r), c, 2) for r, lab, c in zip(results, labels, colors)]
    if graph == "height":                # one curve per run: height of the bottom of the ball
        return [(lab, r.times, r.positions[:, model.ball, 2] - model.p.ball_radius, c, 2)
                for r, lab, c in zip(results, labels, colors)]
    raise ValueError(graph)


YLABEL = {"components": "change of energy [J]",
          "energy": "total energy change [J]\n(0 = perfect)",
          "height": "bottom of ball [m]"}


def _status(model, res, s):
    """One line under each 3D panel: the energy error now, coloured by how bad it is."""
    d = _energy_change(res)[s]
    drop_energy = model.p.ball_mass * model.p.g * model.p.drop_height
    text = f"energy error {d:+.4f} J" if abs(d) < 100 else f"energy error {d:+.1e} J"
    colour = "black" if abs(d) < 0.05 * drop_energy else ("darkorange" if abs(d) < drop_energy else "red")
    if res.positions[s, model.ball, 2] < res.positions[s, model.center_node, 2]:
        text, colour = "the ball fell THROUGH the sheet!", "red"
    return text, colour


def animate_with_graph(model, results, labels, path, graph="energy", colors=None, title="",
                       ylim=None, t_end=None, slow=4, fps=25, dpi=65, hold=2.0, still_at=None):
    """Movie with one 3D panel per run on top and a graph underneath that is drawn
    as the movie plays (a dotted line marks "now").

    graph = "energy"      total energy change of each run (0 = perfect)
            "components"  one run: kinetic, gravity and spring energy, and their TOTAL
            "height"      height of the ball for each run
    slow  = 4 means slow motion: 1 s of simulation lasts 4 s in the movie.
    hold  = seconds the last frame stays on screen before the GIF loops.
    still_at = a time t: save a single picture (PNG) of that moment instead of a movie.

    A run that exploded freezes at its last good moment and says EXPLODED.
    """
    n = len(results)
    colors = colors or [f"C{k}" for k in range(n)]
    t_end = t_end if t_end is not None else max(r.times[-1] for r in results)

    fig = plt.figure(figsize=(max(6.5, 4.3 * n), 7.2))
    grid = fig.add_gridspec(2, n, height_ratios=[2.3, 1], left=0.1, right=0.97,
                            top=0.86, bottom=0.08, hspace=0.2, wspace=0.02)
    axes3d = [fig.add_subplot(grid[0, k], projection="3d") for k in range(n)]
    graph_ax = fig.add_subplot(grid[1, :])

    # --- the graph: lines start empty and grow frame by frame ---
    curves = _curves(model, results, labels, colors, graph)
    lines = [graph_ax.plot([], [], color=c, lw=w, label=lab)[0] for lab, _, _, c, w in curves]
    if ylim is None:                     # automatic: fit every finite value, plus a margin
        finite = np.concatenate([v[np.isfinite(v)] for _, _, v, _, _ in curves])
        lo, hi = finite.min(), finite.max()
        pad = 0.1 * (hi - lo) + 1e-3
        ylim = (lo - pad, hi + pad)
    off_chart = []                       # "off the chart" labels for curves that leave the graph
    for k, (lab, t, v, c, _) in enumerate(curves):
        out = np.nonzero(~np.isfinite(v) | (v > ylim[1]) | (v < ylim[0]))[0]
        t_out = t[out[0]] if len(out) else None
        up = t_out is not None and not (np.isfinite(v[out[0]]) and v[out[0]] < ylim[0])
        step = 0.12 * (ylim[1] - ylim[0]) * k          # stagger the labels so they never overlap
        txt = graph_ax.text(t_out or 0, ylim[1] - step if up else ylim[0] + step,
                            "↑ off the chart" if up else "↓ off the chart",
                            color=c, fontsize=8, ha="left", va="top" if up else "bottom", visible=False)
        off_chart.append((t_out, txt))
    if graph == "height":
        graph_ax.axhline(model.p.drop_height, color="0.5", ls="--", lw=1)
        graph_ax.text(0.005, model.p.drop_height, " dropped from here", color="0.4", fontsize=8, va="bottom")
        graph_ax.axhline(0, color="0.5", lw=0.8)
    else:
        graph_ax.axhline(0, color="0.5", lw=0.8)
    now = graph_ax.axvline(0, color="0.3", lw=1, ls=":")
    graph_ax.set_xlim(0, t_end)
    graph_ax.set_ylim(*ylim)
    graph_ax.set_xlabel("time t [s]")
    graph_ax.set_ylabel(YLABEL[graph], fontsize=9)
    graph_ax.grid(alpha=0.3)
    graph_ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8,
                    ncol=len(curves), frameon=False)

    if title:
        fig.suptitle(title, fontsize=12, y=0.99)
    clock = fig.text(0.5, 0.935, "", ha="center", fontsize=10)

    def draw(t):
        clock.set_text(f"t = {t:.2f} s     (slow motion {slow}×)")
        for ax, res, label, col in zip(axes3d, results, labels, colors):
            ax.cla()
            exploded = res.blew_up and t > res.times[-1]
            s = len(res.times) - 1 if exploded else min(np.searchsorted(res.times, t), len(res.times) - 1)
            _draw_scene(ax, model, res.positions[s], "")
            ax.set_title(label, color=col if graph != "components" else "black", fontsize=11, pad=0)
            text, colour = (f"EXPLODED at t = {res.times[-1]:.2f} s", "red") if exploded \
                else _status(model, res, s)
            ax.text2D(0.5, 0.97, text, transform=ax.transAxes, ha="center", color=colour,
                      fontsize=10, fontweight="bold")
        for line, (_, tc, v, _, _) in zip(lines, curves):
            k = np.searchsorted(tc, t, side="right")
            line.set_data(tc[:k], v[:k])
        for t_out, txt in off_chart:
            txt.set_visible(t_out is not None and t >= t_out)
        now.set_xdata([t, t])

    if still_at is not None:
        draw(still_at)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        return

    frame_times = np.arange(0.0, t_end + 1e-9, 1.0 / (fps * slow))
    frame_times = np.concatenate([frame_times, np.full(int(hold * fps), frame_times[-1])])
    anim = FuncAnimation(fig, lambda f: draw(frame_times[f]), frames=len(frame_times))
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    save_mp4_copy(path)
