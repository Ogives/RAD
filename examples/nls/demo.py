"""Before You Evolve an Ansatz | experiments for Parts I and II.

    python demo.py
    python demo.py theta --theta 0.25
    python demo.py custom
    python demo.py --plots

Run from examples/nls. Only --plots imports Matplotlib.
"""
import argparse

# The dense operations have just one or two columns. Avoid a thread pool
# per small product when the user has not chosen a BLAS thread count.
if __name__ == "__main__":
    import os
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from diagnostics import audit, field_parts, gaussian_test, launch_limit
from memory import fixed_history
from moving import predict
from reference import Grid, nls, rons
from shapes import Pair, release


def my_direction(z, g, d, beta, theta):
    """Edit this return line, then run python demo.py custom.

    Try z**2*g. Which change gives the same space for a sech packet?
    """
    return g**3


ALPHA = 2.56
PACKETS = ("gaussian", "sech")
ROWS = [("scale", 0), ("scale", 1), ("chirp", 0), ("chirp", 1)]


def launch(plots):
    """One release, two detectors, and a second use for the missing function."""
    grid = Grid(L=32, n=2048, ds=.0005, stop=.6, stride=10)
    wave = nls(grid, "gaussian", ALPHA)
    fit = rons(grid, "gaussian", ALPHA)
    kept, lost, share, crest, width = gaussian_test(grid.y, ALPHA)

    print("\n1. Can the packet grow taller while it spreads?")
    print("   At s = 0.05         centre change    rms width change")
    k = np.argmin(abs(grid.s - .05))
    for name, tr in [("NLS", wave), ("Gaussian RONS", fit)]:
        print(f"   {name:17} {tr.centre[k]/tr.centre[0]-1:+11.4%}"
              f" {tr.radius[k]/tr.radius[0]-1:+18.4%}")
    width[np.abs(width) < 1e-12] = 0.    # suppress signed round-off in the table
    print("\n   Motion              norm share    crest accel.    moment accel.")
    for j, name in enumerate(("Quadratic phase", "Residual")):
        fraction = (share, 1-share)[j]
        print(f"   {name:16} {fraction:12.2%} {crest[j]:+14.3f} {width[j]:+16.3f}")
    print("   The residual reverses the crest acceleration and leaves the")
    print("   second moment unchanged to this order. Keep that function.")

    print("\n2. Do two fixed source shapes give the same answer via field and history?")
    pair = Pair("gaussian", ALPHA)
    fixed = predict(grid, pair, mode="fixed")
    s, centre, kernel = fixed_history(ALPHA, stop=grid.stop, steps=2400)
    samples = np.rint(grid.s/s[1]).astype(int)
    np.testing.assert_allclose(s[samples], grid.s, atol=1e-14)
    gap = np.max(abs(fixed.centre - abs(centre[samples])))
    error = np.max(abs(fixed.centre - wave.centre))
    print(f"   Maximum centre difference, history vs fixed field model   {gap:.3g}")
    print(f"   Maximum centre difference, fixed field model vs NLS       {error:.3g}")

    print("\n3. What should the second input do in a moving frame?")
    z = grid.y
    g, d, beta, _ = release(z, "gaussian", ALPHA)
    d_beta = d - beta*z*z*g
    remaining = d_beta - g*(g @ d_beta)/(g @ g)
    print("   Remove the part of d_beta along g, then compare with step 1.")
    print(f"   Max absolute difference from the residual   {max(abs(remaining-lost)):.2e}")
    if plots:
        plots.release(grid, wave, fit, fixed, s, centre, kernel)
        plots.directions(z, g, kept, lost, remaining)


def trial(reference, pair, mode):
    """A prediction from the model's own field, then a separate audit on NLS."""
    forecast = predict(reference.grid, pair, mode)
    E, modulus, phase = field_parts(reference, forecast)
    source = audit(reference, pair, mode)
    return dict(E=E, modulus=modulus, phase=phase, D=source.distance,
                coefficient=source.coefficient, total=source.total)


def table(grid, runs, plots):
    print("\n4. Change the probe and input separately (Table 4, s = 3).")
    print("   E = free field error. D = best source distance on the NLS wave.")
    print("   Packet      Probe    Pair        E          D       E/s^2 at release")
    for packet in PACKETS:
        for mode, t in ROWS:
            run = runs[packet, mode, t]
            limit = launch_limit(Pair(packet, ALPHA, t), mode)
            name = "new" if t else "old"
            print(f"   {packet:11} {mode:8} {name:4} {run['E'][-1]:10.2%}"
                  f" {run['D'][-1]:10.2%} {limit:15.6f}")
    old, new = (runs["sech", "chirp", t]["E"] for t in (0, 1))
    flips = np.flatnonzero((old[:-1] > new[:-1]) & (old[1:] <= new[1:]))
    if flips.size:
        j = flips[0]
        print(f"   The sech ordering changes between samples at s = {grid.s[j]:g}"
              f" and {grid.s[j+1]:g}.")
    if plots:
        plots.ordering(grid.s, runs)


def half_correction(grid, runs, values, plots):
    print("\n5. Keep the chirped probe. Try d_theta = d - theta*beta*z**2*g.")
    print("   Percentages at s = 3. The intermediate input is an extra trial.")
    for p in PACKETS:
        print(f"\n   {p} | on the NLS wave           | on the free forecast")
        print("   theta        D     coeff    total      modulus   phase        E")
        for t in values:
            run = runs[p, "chirp", t]
            measures = ("D", "coefficient", "total", "modulus", "phase", "E")
            a, b, c, m, h, e = [run[key][-1] for key in measures]
            print(f"   {t:<6g} {a:8.2%} {b:8.2%} {c:8.2%}    {m:8.2%} {h:8.2%} {e:8.2%}")
    print("\n   Within each group the first two contributions add in quadrature.")
    print("   Would a detector that sees only the modulus rank the inputs the same way?")
    if plots:
        plots.parts(grid.s, runs, values)


def custom(refs, runs):
    print("\n6. Edit my_direction() at the top of demo.py. Keep the chirped probe.")
    print("   Packet       Rank    E/s^2 at release      My D      My E     Old E")
    for p in PACKETS:
        pair = Pair(p, ALPHA, rule=my_direction)
        run = trial(refs[p], pair, "chirp")
        limit = launch_limit(pair, "chirp")
        old = runs[p, "chirp", 0]["E"][-1]
        print(f"   {p:11} {pair.rank:5} {limit:18.6f}  {run['D'][-1]:9.2%}"
              f" {run['E'][-1]:9.2%} {old:9.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", nargs="?", default="all",
                        choices=["all", "launch", "table", "theta", "custom"])
    parser.add_argument("--theta", type=float, default=.5,
                        help="trial input between theta=0 and 1 (default 0.5)")
    parser.add_argument("--plots", action="store_true",
                        help="save the selected figures to plots/ (requires Matplotlib)")
    args = parser.parse_args()
    if not 0 <= args.theta <= 1:
        parser.error("choose --theta between 0 and 1")
    if args.plots and args.experiment == "custom":
        parser.error("custom prints a comparison table only")
    plots = None
    if args.plots:
        try:
            import figures as plots
        except ModuleNotFoundError as exc:
            if exc.name != "matplotlib":
                raise
            parser.error("install matplotlib for --plots, or omit the flag")

    def selected(name):
        return args.experiment in ("all", name)

    print(f"Before You Evolve an Ansatz    alpha = {ALPHA}", flush=True)
    if selected("launch"):
        launch(plots)
    if args.experiment == "launch":
        return

    grid = Grid()
    values = tuple(dict.fromkeys((0., args.theta, 1.)))
    choices = list(ROWS) if selected("table") else [("chirp", 0)]
    if selected("theta"):
        choices.extend(("chirp", t) for t in values if ("chirp", t) not in choices)

    refs, runs = {}, {}
    for packet in PACKETS:
        print(f"\nComputing {packet} forecasts ...", flush=True)
        refs[packet] = nls(grid, packet, ALPHA)
        for mode, t in choices:
            pair = Pair(packet, ALPHA, t)
            runs[packet, mode, t] = trial(refs[packet], pair, mode)

    if selected("table"):
        table(grid, runs, plots)
    if selected("theta"):
        half_correction(grid, runs, values, plots)
    if selected("custom"):
        custom(refs, runs)


if __name__ == "__main__":
    main()
