"""Fixed, dilating and chirped probes for Eq. (32) of the tutorial.

The solver advances the field with exact free Fourier propagation between
nonlinear kicks. Only the interaction has a prescribed rank. See memory.py
for an independent calculation using just the past fixed Gaussian emissions.
"""
import numpy as np

from reference import Trace
from shapes import profile, release


def probe_root(y, w, packet, mode, guess):
    """Continue Re Z = c or Z = c, starting from guess = (log ell, b).

    The Jacobian comes from differentiating the ratio of overlaps. The
    quadrature spacing and a common normalisation cancel in that ratio.
    """
    if mode == "fixed":
        return np.zeros(2)
    if mode not in ("scale", "chirp"):
        raise ValueError("Use 'fixed', 'scale' or 'chirp'.")
    x, b = guess
    if mode == "scale":
        b = 0.
    c = .25 if packet == "gaussian" else np.pi**2/12
    for _ in range(18):
        ell = np.exp(x)
        z = y/ell
        t = z*z
        weight = profile(z, packet)*w
        if mode == "chirp":
            weight *= np.exp(-1j*b*y*y)
        denom = weight.sum()
        if abs(denom) < 1e-12:
            raise RuntimeError("Vanishing probe overlap. Inspect the wave.")
        Z = (weight @ t)/denom
        err = Z - c
        if (abs(err) if mode == "chirp" else abs(err.real)) < 5e-13:
            return np.array([x, b])
        slope = 2*t if packet == "gaussian" else z*np.tanh(z)
        X = weight @ ((t-Z)*slope)/denom - 2*Z
        if mode == "scale":
            if abs(X.real) < 1e-12:
                raise RuntimeError("Singular scale condition.")
            dx, db = -err.real/X.real, 0.
        else:
            Y = -1j*ell**2*(weight @ ((t-Z)*t))/denom
            jac = np.array([[X.real, Y.real], [X.imag, Y.imag]])
            dx, db = np.linalg.solve(jac, [-err.real, -err.imag])
        # Limit a Newton update to stay on the local branch.
        x += np.clip(dx, -.12, .12)
        b += np.clip(db, -.3, .3)
    raise RuntimeError("Probe root lost. Reduce the step or inspect the overlap.")


def kick(w, pair, B, ell, grid):
    """Integrate a frozen frame in its coefficient space by RK4."""
    adj = grid.dy*B.conj().T
    a = adj @ w
    gram = adj @ B
    dt = grid.ds

    def source(v):
        return (1j*pair.alpha/ell)*pair.cubic(v)

    # If w changes by B dz, its readout changes by (B†B) dz.
    k1 = source(a)
    k2 = source(a + (.5*dt)*(gram @ k1))
    k3 = source(a + (.5*dt)*(gram @ k2))
    k4 = source(a + dt*(gram @ k3))
    return w + B @ ((dt/6)*(k1 + 2*k2 + 2*k3 + k4))


def predict(grid, pair, mode="chirp"):
    """Free forecast. The probe sees only the model's own field."""
    y = grid.y
    g, _, beta, _ = release(y, pair.packet, pair.alpha)
    w = g.astype(complex)
    saved = [w]
    previous = np.array([0., -grid.ds*beta if mode == "chirp" else 0.])
    current = np.zeros(2)
    B = pair.emission(y)
    ell = 1.
    for step in range(1, grid.steps + 1):
        if mode != "fixed":
            # Both derivatives at release are known. Thereafter extrapolate
            # the probe, never the wave, to the middle of this step.
            x, b = 1.5*current - .5*previous
            ell = np.exp(x)
            B = pair.emission(y, ell, b)
        w = grid.disperse(w)
        w = kick(w, pair, B, ell, grid)
        w = grid.disperse(w)
        if step % grid.stride == 0:
            saved.append(w)
        if mode != "fixed":
            guess = 2*current - previous
            previous, current = current, probe_root(y, w, pair.packet, mode, guess)
    return Trace(grid, np.array(saved))
