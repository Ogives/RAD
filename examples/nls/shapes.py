"""The two choices in a source model (tutorial §§9, 12).

1. Choose the inputs Q. Edit second_input below or supply your own callable.
2. With h = g**2, emit through B = h Q. The moving frame is applied last.

All arrays of shapes have one row per spatial point, one column per shape.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np


def profile(z, packet):
    if packet == "gaussian":
        return np.exp(-z*z)
    if packet == "sech":
        t = np.exp(-np.abs(z))
        return 2*t/(1 + t*t)
    raise ValueError("packet must be 'gaussian' or 'sech'")


def release(z, packet, alpha):
    """Return g, d = g'' + alpha*g**3, the initial chirp rate beta, and <z²>."""
    g = profile(z, packet)
    if packet == "gaussian":
        d = (4*z*z - 2)*g + alpha*g**3
        return g, d, 4 - alpha/np.sqrt(2), 1/4
    d = g + (alpha - 2)*g**3
    return g, d, -15*(alpha - 2)/np.pi**4, np.pi**2/12


def second_input(z, g, d, beta, theta):
    """Change this line to test a real, even, localised second input.

    theta = 0 retains the laboratory direction. theta = 1 subtracts the
    motion carried by the chirped frame. This choice is independent of
    whether the probe is actually chirped (Table 4).
    """
    return d - theta*beta*z**2*g


@dataclass(frozen=True)
class Pair:
    """Build the reference-frame columns and the cubic overlap tensor once."""
    packet: str
    alpha: float = 2.56
    theta: float = 0.
    rule: Callable = second_input

    def __post_init__(self):
        if self.alpha <= 0 or not np.isfinite([self.alpha, self.theta]).all():
            raise ValueError("Use finite theta and finite alpha > 0.")
        # Fixed quadrature in z, independent of the field grid in y.
        dz = 1/128
        z = np.arange(-4096, 4096)*dz
        raw = self._raw(z)
        h = raw[:, 0]**2
        if not np.allclose(self._raw(-z), raw, rtol=1e-9, atol=1e-11):
            raise ValueError("The centred probe assumes an even input.")
        # Weighted Gram-Schmidt. At the exact sech soliton d = g, beta = 0.
        # Keep one column when the second supplies no independent direction.
        inner = lambda u, v: dz*np.dot(h*u, v)
        g, v = raw.T
        norm = np.sqrt(inner(g, g))
        first = np.array([1/norm, 0.])
        q1 = g/norm
        coeff = inner(q1, v)
        remainder = v - coeff*q1
        size = np.sqrt(inner(remainder, remainder))
        transform = first[:, None]
        if size > 1e-11*max(norm, np.sqrt(inner(v, v))):
            second = (np.array([0., 1.]) - coeff*first)/size
            transform = np.column_stack([first, second])

        Q = raw @ transform
        if not np.allclose(Q.T @ (h[:, None]*Q)*dz, np.eye(Q.shape[1]),
                           rtol=1e-9, atol=1e-10):
            raise ValueError("Ill-conditioned pair. Rescale the second input.")
        C = dz*np.einsum("ni,nj,nk,nl->ijkl", Q, Q, Q, Q)
        object.__setattr__(self, "_transform", transform)
        object.__setattr__(self, "tensor", C)

    def _raw(self, z):
        g, d, beta, _ = release(z, self.packet, self.alpha)
        v = np.asarray(self.rule(z, g, d, beta, self.theta))
        if v.shape != g.shape or not np.isrealobj(v) or not np.isfinite(v).all():
            raise ValueError("Return a finite real array on the supplied grid.")
        return np.column_stack([g, v])

    @property
    def rank(self):
        return self._transform.shape[1]

    def inputs(self, z):
        return self._raw(z) @ self._transform

    def emission(self, y, ell=1., b=0.):
        """B_s = D_(ell,b) h Q. The extra 1/ell in Eq. (32) enters later."""
        raw = self._raw(y/ell)
        B = raw[:, :1]**2 * (raw @ self._transform) / np.sqrt(ell)
        if b == 0:
            return B
        return np.exp(1j*b*y*y)[:, None]*B

    def cubic(self, a):
        """Q†(|Qa|² Qa) in reference coordinates."""
        return np.einsum("ijkl,j,k,l->i", self.tensor, a, a.conj(), a)
