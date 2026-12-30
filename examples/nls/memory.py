"""The fixed Gaussian pair via its analytic memory kernel, §9 and Appendix C.

No spatial mesh, Fourier solver or saved trajectory is used here. A term
(a, j, c) represents c*y**(2*j)*exp(-a*y**2). Only j = 0, 1 are needed.
The time history is integrated numerically. Direct summation is quadratic
in the number of time steps.
"""
from itertools import product
from math import gamma
import numpy as np


def _integral(*functions):
    """Integral of a product of Gaussian polynomials on the real line."""
    total = 0.
    for terms in product(*functions):
        a, j, c = zip(*terms)
        power = sum(j) + .5
        total += np.prod(c)*gamma(power)/sum(a)**power
    return total


def _overlap(left, right, tau):
    """<left, G(tau) right>. Differentiate sqrt(pi/Z) for the y² factors."""
    total = 0.
    for (a, j, u), (b, k, v) in product(left, right):
        Z = a + b + 4j*a*b*tau
        A, B = 1 + 4j*b*tau, 1 + 4j*a*tau
        factor = 1.
        if j and k:
            factor = .75*A*B/Z**2 - 2j*tau/Z
        elif j:
            factor = .5*A/Z
        elif k:
            factor = .5*B/Z
        total += u*v*np.sqrt(np.pi/Z)*factor
    return total


def _centre(right, tau):
    """Read the freely propagated emission at y = 0."""
    total = 0.
    for a, j, c in right:
        Z = 1 + 4j*a*tau
        total += c/np.sqrt(Z)*(2j*tau/Z if j else 1.)
    return total


def fixed_history(alpha=2.56, stop=.6, steps=600):
    """Return times, complex centre values, and K[delay, read, emit]."""
    if alpha <= 0 or steps < 1 or stop <= 0:
        raise ValueError("Use positive alpha, stop and steps.")
    s = np.linspace(0., stop, steps + 1)
    ds = s[1]
    g = [(1, 0, 1.)]
    h = [(2, 0, 1.)]
    d = [(1, 1, 4.), (1, 0, -2.), (3, 0, alpha)]
    raw = [g, d]
    gram = np.array([[_integral(u, h, v) for v in raw] for u in raw])
    T = np.linalg.inv(np.linalg.cholesky(gram).T)
    Q = [[(a, j, c*T[i, k]) for i, f in enumerate(raw) for a, j, c in f]
         for k in range(2)]
    B = [[(a + 2, j, c) for a, j, c in f] for f in Q]
    tensor = np.array([_integral(*f) for f in product(Q, repeat=4)]).reshape((2,)*4)

    def emit(a):
        return 1j*alpha*np.einsum("ijkl,j,k,l->i", tensor, a, a.conj(), a)

    K = np.array([[_overlap(u, v, s) for v in B] for u in B]).transpose(2, 0, 1)
    free = np.array([_overlap(u, g, s) for u in B]).T
    read = np.array([_centre(v, s) for v in B]).T
    centre = _centre(g, s)
    history = np.zeros((steps + 1, 2), complex)
    history[0] = .5*emit(free[0])  # left endpoint of every trapezoid sum
    for m in range(1, steps + 1):
        past = free[m] + ds*np.einsum("tij,tj->i", K[m:0:-1], history[:m])
        a = past.copy()
        # The new endpoint also radiates. Iterate its half-weight contribution.
        for _ in range(30):
            updated = past + .5*ds*(K[0] @ emit(a))
            diff = np.max(np.abs(updated - a))
            a = updated
            if diff < 3e-15:
                break
        else:
            raise RuntimeError("Endpoint iteration failed. Try more time steps.")
        history[m] = emit(a)
        centre[m] += ds*(np.einsum("ti,ti->", read[m:0:-1], history[:m])
                         + .5*(read[0] @ history[m]))
    return s, centre, K
