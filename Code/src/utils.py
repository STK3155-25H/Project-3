# ===========================================================
# Code/src/utils.py
# Utility functions for analytical solutions, I/O, and plotting
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


# ------------------------------------------------------------------
# Analytical reference solution with configurable Dirichlet BCs
# ------------------------------------------------------------------
def analytical_solution(x, t, bc_left=0.0, bc_right=0.0):
    """
    Compute the exact analytical solution for the 1D heat equation
    with homogeneous or shifted Dirichlet boundary conditions.

    The base solution assumes u(x,0) = sin(pi*x) and homogeneous BCs.
    For non-zero boundaries, the solution is shifted linearly:

        u(x,t) = sin(pi * x) * exp(-pi^2 * t) + bc_left + (bc_right - bc_left) * x

    Parameters
    ----------
    x : float or ndarray
        Spatial coordinate(s)
    t : float
        Time
    bc_left : float, optional
        Dirichlet value at x=0. Default = 0.0
    bc_right : float, optional
        Dirichlet value at x=1. Default = 0.0

    Returns
    -------
    float or ndarray
        Temperature value(s) at position(s) x and time t
    """
    base = np.sin(np.pi * x) * np.exp(-np.pi**2 * t)
    linear_shift = bc_left + (bc_right - bc_left) * x
    return base + linear_shift


# ------------------------------------------------------------------
# Directory & file management
# ------------------------------------------------------------------
def create_directory(path):
    """
    Create directory if it does not already exist.
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def save_to_csv(data, filepath):
    """
    Save a dictionary of 1D arrays into a CSV file.
    All arrays must have the same length.
    """
    lengths = {len(v) for v in data.values()}
    if len(lengths) != 1:
        raise ValueError("All input arrays must have the same length to save as CSV.")

    df = pd.DataFrame(data)
    filepath = Path(filepath)
    create_directory(filepath.parent)
    df.to_csv(filepath, index=False)
    print(f"[INFO] Saved CSV → {filepath}")


def load_from_csv(filepath):
    """
    Load dataset from a CSV file into a pandas DataFrame.
    """
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded CSV → {filepath} ({len(df)} rows)")
    return df


# ------------------------------------------------------------------
# Plotting utilities
# ------------------------------------------------------------------
def plot_comparison(x, t1, t2, u_explicit1, u_explicit2, u_pinn1, u_pinn2,
                    save_path=None, bc_left=0.0, bc_right=0.0):
    """
    Generate a comparison plot of analytical solution, explicit
    numerical solution, and PINN predictions at two times.
    """
    plt.figure(figsize=(11, 7))

    # Time t1
    plt.plot(x, analytical_solution(x, t1, bc_left, bc_right), 'k--', lw=2.5,
             label=f'Analytical (t={t1})')
    plt.plot(x, u_explicit1, 'bo', markersize=5, markevery=8, alpha=0.8,
             label=f'Explicit (t={t1})')
    plt.plot(x, u_pinn1, 'b-', lw=3, label=f'PINN (t={t1})')

    # Time t2
    plt.plot(x, analytical_solution(x, t2, bc_left, bc_right), 'k:', lw=2.5,
             label=f'Analytical (t={t2})')
    plt.plot(x, u_explicit2, 'ro', markersize=5, markevery=8, alpha=0.8,
             label=f'Explicit (t={t2})')
    plt.plot(x, u_pinn2, 'r-', lw=3, label=f'PINN (t={t2})')

    plt.xlabel('x', fontsize=15)
    plt.ylabel('u(x,t)', fontsize=15)
    plt.title('1D Heat Equation: Explicit Scheme vs PINN', fontsize=16, pad=20)
    plt.legend(fontsize=11, loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        create_directory(save_path.parent)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[INFO] Plot saved → {save_path}")
    else:
        plt.show()

    plt.close()


def plot_training_history(history_csv, save_path=None):
    """
    Plot training loss evolution from a CSV file.
    """
    df = pd.read_csv(history_csv)
    plt.figure(figsize=(9, 6))
    for col in df.columns:
        if col != 'epoch':
            plt.plot(df['epoch'], df[col], label=col.replace('_', ' ').title())

    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.title('PINN Training Loss Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[INFO] Training history plot saved → {save_path}")
    else:
        plt.show()

    plt.close()
