"""Two independent comparators for w_s = i (w_yy + alpha |w|² w).

All fields use the dimensionless variables of Before You Evolve an Ansatz.
Only the initial packet and the grid are shared with the source models.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.integrate import solve_ivp

from shapes import profile


@dataclass(frozen=True)
class Grid:
    """Periodic interval [-L, L), n points, and one saved field per stride."""
    L: float = 64.
    n: int = 2048
    ds: float = .0025
    stop: float = 3.
    stride: int = 10

    def __post_init__(self):
        if self.n < 16 or self.n % 2 or min(self.L, self.ds, self.stop, self.stride) <= 0:
            raise ValueError("Use even n >= 16 and positive grid parameters.")
        if self.steps % self.stride or not np.isclose(self.steps*self.ds, self.stop):
            raise ValueError("stop must be a multiple of ds*stride.")

    @property
    def steps(self):
        return round(self.stop/self.ds)

    @property
    def dy(self):
        return 2*self.L/self.n

    @cached_property
    def y(self):
        return self.dy*np.arange(-self.n//2, self.n//2)

    @cached_property
    def s(self):
        return self.ds*np.arange(0, self.steps + 1, self.stride)

    @cached_property
    def half(self):
        k = 2*np.pi*np.fft.fftfreq(self.n, self.dy)
        return np.exp(-.5j*self.ds*k**2)

    def disperse(self, w):
        return np.fft.ifft(self.half*np.fft.fft(w))


@dataclass
class Trace:
    """Saved fields w[sample, point]. The time coordinate is grid.s."""
    grid: Grid
    w: np.ndarray

    @property
    def centre(self):
        return np.abs(self.w[:, self.grid.n//2])

    @property
    def mass(self):
        return self.grid.dy*np.sum(np.abs(self.w)**2, axis=1)

    @property
    def radius(self):
        return np.sqrt(self.grid.dy*np.sum(np.abs(self.grid.y*self.w)**2, axis=1)
                       / self.mass)


def nls(grid, packet, alpha):
    """Strang splitting. Both subflows are exact on the periodic grid."""
    w = profile(grid.y, packet).astype(complex)
    saved = [w]
    for step in range(1, grid.steps + 1):
        w = grid.disperse(w)
        w *= np.exp(1j*alpha*grid.ds*np.abs(w)**2)
        w = grid.disperse(w)
        if step % grid.stride == 0:
            saved.append(w)
    return Trace(grid, np.array(saved))


def rons(grid, packet, alpha):
    """Mass- and energy-constrained RONS, Appendix D. No field data enter."""
    g = profile(grid.y, packet)
    if packet == "gaussian":
        mu, var, k, r, J = .25, .125, 1., 1/np.sqrt(2), .5
    else:
        mu, var, k, r, J = np.pi**2/12, np.pi**4/45, 1/3, 2/3, 1/12 + np.pi**2/36

    def velocity(s, state):
        ell, b, phi = state
        dl = 4*b*ell
        if packet == "gaussian":
            db = -4*b*b + 4/ell**4 - alpha/(np.sqrt(2)*ell**3)
        else:
            db = -4*b*b - 15*(alpha/ell - 2/ell**2)/(np.pi**4*ell**2)
            # Project onto the energy contour in the induced metric.
            grad = np.array([-2*k/ell**3 + 8*b*b*ell*mu + alpha*r/(2*ell**2),
                             8*b*ell**2*mu])
            normal = grad*np.array([ell**2/J, 1/(var*ell**4)])
            denom = grad @ normal
            rates = np.array([dl, db])
            if denom > 1e-27:
                dl, db = rates - normal*(grad @ rates)/denom
        dphi = -k/ell**2 + alpha*r/ell - (4*b*b + db)*ell**2*mu
        return dl, db, dphi

    sol = solve_ivp(velocity, (0., grid.stop), (1., 0., 0.), t_eval=grid.s,
                    method="DOP853", rtol=2e-12, atol=2e-14, max_step=.03)
    if not sol.success:
        raise RuntimeError(sol.message)
    ell, b, phi = sol.y[:, :, None]
    w = profile(grid.y/ell, packet)*np.exp(1j*(phi + b*grid.y**2))/np.sqrt(ell)
    assert np.allclose(w[0], g)
    return Trace(grid, w)
