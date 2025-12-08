# src/euler_heat.py

import numpy as np
from typing import Callable, Tuple


class EulerHeat1D:
    """
    Explicit Euler (forward-time, central-space) solver for the 1D heat equation

        u_t = alpha * u_xx  on x ∈ (0, L), t ∈ (0, T)

    with Dirichlet boundary conditions (possibly time-dependent):

        u(0, t) = g0(t),   u(L, t) = gL(t)

    Parameters
    ----------
    alpha : float
        Diffusion coefficient.
    L : float
        Length of spatial domain.
    T : float
        Final time.
    Nx : int
        Number of spatial grid points (including boundaries).
    dt : float, optional
        Time step. If None, chosen automatically to satisfy stability condition.
    cfl_factor : float
        Safety factor in the stability condition dt <= cfl_factor * dx^2 / alpha.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        L: float = 1.0,
        T: float = 1.0,
        Nx: int = 101,
        dt: float = None,
        cfl_factor: float = 0.4,
    ):
        self.alpha = alpha
        self.L = L
        self.T = T
        self.Nx = Nx

        self.x = np.linspace(0.0, L, Nx)
        self.dx = self.x[1] - self.x[0]

        if dt is None:
            # Stable dt from CFL: dt <= dx^2 / (2*alpha)
            self.dt = cfl_factor * self.dx**2 / alpha
        else:
            self.dt = dt

        self.Nt = int(np.round(T / self.dt))
        self.t = np.linspace(0.0, self.Nt * self.dt, self.Nt + 1)

        # Diffusion number r = alpha * dt / dx^2
        self.r = self.alpha * self.dt / (self.dx**2)
        if self.r > 0.5:
            print(
                f"[Warning] Explicit Euler may be unstable: r = {self.r:.3f} > 0.5. "
                "Consider reducing dt or increasing Nx."
            )

    def solve(
        self,
        u0_func: Callable[[np.ndarray], np.ndarray],
        g0_func: Callable[[float], float] = lambda t: 0.0,
        gL_func: Callable[[float], float] = lambda t: 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve the heat equation with given initial and boundary conditions.

        Parameters
        ----------
        u0_func : callable
            Initial condition u(x, 0). Takes array x -> array u0(x).
        g0_func : callable, optional
            Boundary condition at x=0: u(0, t).
        gL_func : callable, optional
            Boundary condition at x=L: u(L, t).

        Returns
        -------
        t : ndarray, shape (Nt+1,)
            Time grid.
        x : ndarray, shape (Nx,)
            Spatial grid.
        U : ndarray, shape (Nt+1, Nx)
            Numerical solution, U[n, j] ≈ u(x_j, t_n).
        """
        U = np.zeros((self.Nt + 1, self.Nx), dtype=float)

        # Initial condition at t=0
        U[0, :] = u0_func(self.x)

        # Enforce boundaries at all times (for clarity)
        U[0, 0] = g0_func(self.t[0])
        U[0, -1] = gL_func(self.t[0])

        # Time stepping
        for n in range(self.Nt):
            tn = self.t[n + 1]  # time at n+1 for BCs
            # Interior points: j = 1 .. Nx-2
            U[n + 1, 1:-1] = (
                U[n, 1:-1]
                + self.r
                * (U[n, 0:-2] - 2.0 * U[n, 1:-1] + U[n, 2:])
            )

            # Boundary conditions
            U[n + 1, 0] = g0_func(tn)
            U[n + 1, -1] = gL_func(tn)

        return self.t, self.x, U
