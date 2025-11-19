# ===========================================================
# Code/src/explicit_solver.py
# Explicit finite-difference solver for the 1D heat equation
# with configurable Dirichlet boundary values and consistent initial condition
# ===========================================================

"""
Forward-Euler (explicit) finite-difference solver for:

    ∂u/∂t = ∂²u/∂x² ,    x ∈ [0 , 1],   t ≥ 0

Boundary conditions:
    u(0,t) = bc_left
    u(1,t) = bc_right

Initial condition automatically adjusted:
    u(x,0) = sin(pi*x) + linear shift to match BCs
"""

import numpy as np


def solve_explicit(nx=201, alpha=0.49, T=0.5,
                   bc_left=0.0, bc_right=0.0):
    """
    Solve 1D heat equation using an explicit forward-Euler scheme
    with Dirichlet boundary conditions and initial condition
    consistent with the boundaries.

    Parameters
    ----------
    nx : int, optional
        Number of spatial grid points (including boundaries). Default=201.
    alpha : float, optional
        Stability coefficient α = Δt/Δx². Must satisfy α ≤ 0.5. Default=0.49.
    T : float, optional
        Final simulation time. Default=0.5.
    bc_left : float, optional
        Dirichlet value at x=0. Default=0.0.
    bc_right : float, optional
        Dirichlet value at x=1. Default=0.0.

    Returns
    -------
    x : ndarray
        Spatial grid.
    t_vec : ndarray
        Time vector.
    u_history : ndarray
        Temperature field at all time steps.
    """

    # --- Stability check ---
    if alpha > 0.5:
        raise ValueError("alpha > 0.5 → explicit scheme becomes unstable.")

    # --- Spatial & temporal discretization ---
    dx = 1.0 / (nx - 1)
    dt = alpha * dx * dx
    nt = int(np.ceil(T / dt)) + 1
    dt = T / (nt - 1)

    # --- Spatial grid ---
    x = np.linspace(0, 1, nx)

    # --- Initial condition adjusted to match BCs ---
    u = np.sin(np.pi * x) + bc_left + (bc_right - bc_left) * x

    # --- Allocate storage for full solution ---
    u_history = np.zeros((nt, nx))
    u_history[0] = u.copy()
    t_vec = np.linspace(0, T, nt)

    # ------------------------------------------------------------------
    # Time-stepping loop
    # ------------------------------------------------------------------
    for n in range(1, nt):
        # Interior update
        u[1:-1] = u[1:-1] + alpha * (u[2:] - 2*u[1:-1] + u[:-2])

        # Apply Dirichlet boundary conditions
        u[0] = bc_left
        u[-1] = bc_right

        # Save current state
        u_history[n] = u.copy()

    return x, t_vec, u_history
