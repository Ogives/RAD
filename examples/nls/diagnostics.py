"""What the ansatz cannot express, measured separately from forecast error.

Only this module uses an NLS trajectory to diagnose a chosen source space.
All errors are fractions, including those in launch_limit.
"""
from dataclasses import dataclass
import numpy as np

from moving import probe_root
from shapes import release


def gaussian_test(z, alpha):
    """Equations (8)–(10). Return two motions, the share, and two readouts."""
    g, d, beta, c = release(z, "gaussian", alpha)
    mean = (g @ d)/(g @ g)
    kept = beta*(z*z - c)*g
    lost = d - mean*g - kept
    share = (kept @ kept)/((kept @ kept) + (lost @ lost))
    # First entry from the fitted part, second from the omitted part.
    crest = np.array([-2*beta, alpha*(4 - np.sqrt(2))])
    width = 4*np.array([kept, lost]) @ ((4*z*z - 1)*g)/(g @ g)
    return kept, lost, share, crest, width


def launch_limit(pair, mode):
    """The limit of E(s)/s² in Eq. (61), before any time stepping."""
    if mode not in ("fixed", "scale", "chirp"):
        raise ValueError("Use 'fixed', 'scale' or 'chirp'.")
    dz = 1/128
    z = np.arange(-4096, 4096)*dz
    g, d, beta, _ = release(z, pair.packet, pair.alpha)
    target = d - (beta*z*z*g if mode == "chirp" else 0.)
    Q = pair.inputs(z)
    projected = Q @ (Q.T @ (g*g*target)*dz)
    return pair.alpha*np.linalg.norm(g*g*(target - projected))/(2*np.linalg.norm(g))


def field_parts(reference, forecast):
    """Split E² into modulus and local phase terms without unwrapping phases."""
    if reference.grid != forecast.grid:
        raise ValueError("Use a common grid and sampling interval.")
    u, w = reference.w, forecast.w
    denom = np.linalg.norm(u[0])
    E = np.linalg.norm(u - w, axis=1)/denom
    modulus = np.linalg.norm(np.abs(u) - np.abs(w), axis=1)/denom
    phase = np.sqrt(np.maximum(0., E**2 - modulus**2))
    return E, modulus, phase


@dataclass
class Audit:
    distance: np.ndarray
    coefficient: np.ndarray
    total: np.ndarray


def audit(reference, pair, mode):
    """Give the chosen space the exact input wave at every saved time.

    Compare the true cubic F to its best ordinary L² output fit and to the
    prescribed coefficient rule on that same wave. The two residuals are
    orthogonal. No predicted field enters the calculation.
    """
    grid = reference.grid
    frame = np.zeros(2)
    rows = []
    for w in reference.w:
        frame = probe_root(grid.y, w, pair.packet, mode, frame)
        ell, b = np.exp(frame[0]), frame[1]
        B = pair.emission(grid.y, ell, b)
        adj = B.conj().T*grid.dy
        F = np.abs(w)**2*w
        fit = B @ np.linalg.solve(adj @ B, adj @ F)
        model = B @ pair.cubic(adj @ w)/ell
        rows.append(np.linalg.norm([F - fit, fit - model, F - model], axis=1)
                    / np.linalg.norm(F))
    D, coefficient, total = np.array(rows).T
    np.testing.assert_allclose(D**2 + coefficient**2, total**2, atol=1e-12)
    return Audit(D, coefficient, total)
