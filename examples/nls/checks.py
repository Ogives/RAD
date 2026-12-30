"""Run the published controls from a terminal with NumPy and SciPy alone.

The targets below are the rounded entries of Table 4. Intermediate theta
values are new exercises, kept separate from these regression checks.
"""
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
from shapes import Pair


# Rows in reading order. Each entry gives E, D in percentage points.
TABLE4 = {
    "gaussian": [(6.62, 9.71), (12.94, 14.91), (11.13, 21.79), (.77, 4.21)],
    "sech": [(.74, .32), (2.01, .42), (.49, .19), (1.92, .87)],
}
CONTROLS = [("scale", 0), ("scale", 1), ("chirp", 0), ("chirp", 1)]


def check_table(grid, alpha):
    print("Table 4 at s = 3                  E (%)      D (%)    E/s^2 at release")
    for packet, targets in TABLE4.items():
        exact = nls(grid, packet, alpha)
        for (mode, theta), target in zip(CONTROLS, targets):
            pair = Pair(packet, alpha, theta)
            free = predict(grid, pair, mode)
            E = field_parts(exact, free)[0]
            D = audit(exact, pair, mode).distance
            limit = launch_limit(pair, mode)
            print(f"{packet:9} {mode:6}  theta={theta}   {100*E[-1]:10.5f}"
                  f" {100*D[-1]:10.5f}    {limit:.6f}")
            np.testing.assert_allclose(100*np.array([E[-1], D[-1]]), target,
                                       rtol=0, atol=.005)
            np.testing.assert_allclose(free.mass/free.mass[0], 1, rtol=0, atol=1e-8)
            if (mode, theta) in (("scale", 0), ("chirp", 1)):
                np.testing.assert_allclose(limit, 0., atol=1e-10)


def check_special_cases(grid):
    # For the exact sech soliton the two launch directions coincide.
    soliton = Pair("sech", 2., 1)
    np.testing.assert_equal(soliton.rank, 1)
    reference = nls(grid, "sech", 2.)
    exact = np.exp(1j*grid.s[:, None])*reference.w[0]
    np.testing.assert_allclose(rons(grid, "sech", 2.).w, exact, atol=1e-10)
    np.testing.assert_allclose(predict(grid, soliton).w, exact, atol=1e-6)
    # For the Gaussian at beta = 0, both choices of second input agree.
    critical = 4*np.sqrt(2.)
    old = Pair("gaussian", critical, 0).inputs(grid.y)
    new = Pair("gaussian", critical, 1).inputs(grid.y)
    np.testing.assert_allclose(old, new, atol=1e-11)


def check_release_and_memory(grid, alpha):
    packet = "gaussian"
    kept, lost, share, crest, width = gaussian_test(grid.y, alpha)
    np.testing.assert_allclose(kept @ lost, 0, atol=1e-11)
    np.testing.assert_allclose(share, .8603, rtol=0, atol=.00005)
    np.testing.assert_allclose([crest.sum(), width.sum(), width[1]],
                               [4*alpha-8, 8-np.sqrt(2)*alpha, 0.], atol=1e-12)
    actual, projected = nls(grid, packet, alpha), rons(grid, packet, alpha)
    i = np.argmin(abs(grid.s - .05))
    np.testing.assert_equal(bool(actual.centre[i] > 1 > projected.centre[i]), True)
    np.testing.assert_equal(bool(actual.radius[i] > actual.radius[0]), True)
    fixed = predict(grid, Pair(packet, alpha), "fixed")
    s, centre, K = fixed_history(alpha, steps=2400)
    np.testing.assert_allclose(K[:, 0, 0], np.sqrt(2/3)/np.sqrt(1+6j*s),
                               rtol=0, atol=2e-14)
    np.testing.assert_allclose(s[::20], grid.s, atol=1e-14)
    gap = np.max(np.abs(np.abs(centre[::20]) - fixed.centre))
    np.testing.assert_allclose(gap, 0., atol=3.3e-7)
    print(f"Max fixed-pair centre difference over 121 samples = {gap:.4g}")


if __name__ == "__main__":
    early = Grid(L=32, n=2048, ds=.0005, stop=.6, stride=10)
    check_release_and_memory(early, 2.56)
    check_special_cases(early)
    check_table(Grid(), 2.56)
    print("All checks passed.")
