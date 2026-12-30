"""Optional plots for demo.py --plots. Works without a graphical display."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLUE, RUST, TEAL, PURPLE, INK = "#154F89", "#BE4614", "#007D70", "#864592", "#263D54"
plt.rcParams.update({"font.size": 10, "legend.fontsize": 9, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlepad": 10, "lines.linewidth": 2,
                     "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .2,
                     "axes.labelcolor": INK})


def panels(height=3.1):
    return plt.subplots(1, 2, figsize=(8.6, height), layout="constrained")


def save(fig, name):
    path = Path("plots") / (name + ".png")
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    print(f"   Saved {path}")


def release(grid, wave, fit, fixed, s, centre, kernel):
    near = grid.s <= .08
    fig, axes = panels()
    for ax, key, title in zip(axes, ["centre", "radius"], ["Central amplitude", "Rms width"]):
        for tr, name, col, line in [(wave, "NLS", BLUE, "-"), (fit, "RONS", RUST, "--")]:
            value = getattr(tr, key)
            ax.plot(grid.s[near], 100*(value[near]/value[0]-1), line, color=col, label=name)
        ax.axhline(0, color=INK, lw=.7)
        ax.set(title=title, xlabel="Time  s", ylabel="Change from release (%)")
        ax.legend()
    save(fig, "01_release")

    fig, (ax, bx) = panels()
    ax.plot(s, kernel[:, 0, 0].real, color=BLUE, label="Real part")
    ax.plot(s, kernel[:, 0, 0].imag, "--", color=RUST, label="Imaginary part")
    ax.set(title="Response to one emission", xlabel="Delay  τ", ylabel="First kernel entry")
    ax.legend()
    bx.plot(grid.s, wave.centre, color=BLUE, label="NLS")
    bx.plot(grid.s, fixed.centre, color=TEAL, ls="--", label="Two shapes · field")
    bx.plot(s[::160], np.abs(centre[::160]), "o", color=INK, markersize=4,
            markerfacecolor="none", label="Two shapes · history")
    bx.set(title="Two calculations of one model", xlabel="Time  s", ylabel="Central modulus")
    bx.legend()
    save(fig, "02_memory")


def directions(z, g, kept, lost, remaining):
    fig, (ax, bx) = panels(3.95)
    core = np.abs(z) < 2.1
    ax.plot(z[core], (kept+lost)[core], color=BLUE, label="Nonuniform motion")
    ax.plot(z[core], kept[core], "--", color=RUST, label="Carried by the probe")
    ax.set(title="Before changing frame", xlabel="Core coordinate  z", ylabel="Field velocity / i")
    bx.plot(z[core], remaining[core], color=TEAL, label="Second input, modulo g")
    bx.plot(z[core][::6], lost[core][::6], "o", ms=4, markerfacecolor="none",
            color=INK, label="Residual at release")
    bx.plot(z[core], (g*g*remaining)[core], ":", color=PURPLE, label="Corresponding emission")
    bx.set(title="After changing frame", xlabel="Core coordinate  z", ylabel="Shape")
    for axis in (ax, bx):
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.24), borderaxespad=0)
    save(fig, "03_directions")


def ordering(s, runs):
    fig, axes = panels()
    for ax, p in zip(axes, ("gaussian", "sech")):
        old, new = (runs[p, "chirp", t]["E"] for t in (0, 1))
        ax.plot(s, 100*old, color=RUST, ls="--", label="Original pair")
        ax.plot(s, 100*new, color=TEAL, label="New pair (B)")
        ax.set(title="Gaussian" if p == "gaussian" else "Hyperbolic secant",
               xlabel="Time  s", ylabel="Complex-field error (%)", xlim=(0, s[-1]))
        flips = np.flatnonzero((old[:-1] > new[:-1]) & (old[1:] <= new[1:]))
        if flips.size:
            j = flips[0] + 1
            ax.axvline(s[j], lw=1, ls=":", color=INK)
            ax.text(s[j]+.08, .68, f"First sample\ns = {s[j]:.3f}",
                    transform=ax.get_xaxis_transform(), fontsize=9, color=INK)
        ax.legend(loc="upper left", fontsize=8.5, handlelength=1.8)
    save(fig, "04_ordering")


def parts(s, runs, values):
    fig, axes = panels()
    for ax, key, title in zip(axes, ["modulus", "phase"], ["Modulus error", "Phase contribution"]):
        for t in values:
            color, line = {0: (RUST, "--"), 1: (TEAL, "-")}.get(t, (PURPLE, "-."))
            run = runs["gaussian", "chirp", t]
            ax.plot(s, 100*run[key], color=color, ls=line, label=f"θ = {t:g}")
        ax.set(title=title, xlabel="Time  s", ylabel="Relative contribution (%)", xlim=(0, s[-1]))
        ax.legend(loc="upper left")
    save(fig, "05_gaussian_theta")
