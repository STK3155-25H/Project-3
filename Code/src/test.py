"""
test_heat1d_pinn_optimized.py

Test and visualization script for the Optimized Heat1D PINN.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt

# -------------------------------------------------------------------------
# IMPORT YOUR Heat1D CLASS
# -------------------------------------------------------------------------
# Ensure this matches the filename where you saved the optimized code.
# e.g., if you saved the previous code as 'fast_pinn.py':
# from fast_pinn import Heat1D 
from Heat1D import Heat1D 

def main():
    # ---------------------------------------------------------------------
    # Problem setup: u_t = u_xx on [0,1] x [0,1]
    # IC: u(x,0) = sin(pi x)
    # BC: u(0,t) = 0, u(1,t) = 0
    # Exact solution: u(x,t) = exp(-pi^2 t) * sin(pi x)
    # ---------------------------------------------------------------------
    L = 1.0
    T = 1.0
    alpha = 1.0

    # Instantiate model
    model = Heat1D(
        alpha=alpha,
        L=L,
        T=T,
        hidden_width=64, # Increased slightly for better results
        hidden_depth=4,
        seed=42,
    )

    # ---------------------------------------------------------------------
    # Sampling points
    # ---------------------------------------------------------------------
    # 1) Collocation points in interior of domain
    N_f = 10_000
    X_f = model.sample_interior(N_f=N_f)

    # 2) Initial condition: u(x,0) = sin(pi x)
    def u0(x_np: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x_np)

    N_ic = 500
    # CHANGE 1: Argument renamed to 'u0_func'
    X_ic, u_ic = model.sample_initial(N_ic=N_ic, u0_func=u0)

    # 3) Boundary conditions: u(0,t)=0, u(1,t)=0
    def g0(t_np: np.ndarray) -> np.ndarray:
        return np.zeros_like(t_np)

    def gL(t_np: np.ndarray) -> np.ndarray:
        return np.zeros_like(t_np)

    N_bc = 500
    # CHANGE 2: Arguments renamed to 'g0_func' and 'gL_func'
    X_bc, u_bc = model.sample_boundary(N_bc=N_bc, g0_func=g0, gL_func=gL)

    # Combine all BC/IC into one set
    X_b = np.vstack([X_ic, X_bc])
    u_b = np.vstack([u_ic, u_bc])

    # ---------------------------------------------------------------------
    # Train the model
    # ---------------------------------------------------------------------
    print("Training Heat1D PINN (Optimized)...")
    
    # CHANGE 3: Added use_amp=True for GTX 1650 optimization
    # Note: The optimized fit returns an empty dict to save memory/speed, 
    # so we don't capture 'scores' for plotting history.
    model.fit(
        X_f=X_f,
        X_b=X_b,
        u_b=u_b,
        bc_weight=1.0,  
        optimizer_cls=torch.optim.Adam,
        optimizer_params={"lr": 1e-3},
        epochs=2000,      
        batches=10,
        use_amp=False
    )

    # ---------------------------------------------------------------------
    # Evaluate solution on a grid and compare with exact solution
    # ---------------------------------------------------------------------
    Nx = 100
    Nt = 100
    x_test = np.linspace(0, L, Nx)
    t_test = np.linspace(0, T, Nt)

    # Build grid of (x,t) pairs: outer loop on t, inner loop on x
    X_grid = np.array([[x, t] for t in t_test for x in x_test])  # (Nt*Nx, 2)

    # CHANGE 4: Use 'predict' instead of 'predict_proba'
    u_pred_flat = model.predict(X_grid)        # shape (Nt*Nx, 1)
    u_pred = u_pred_flat.reshape(Nt, Nx)       # reshape to (Nt, Nx)

    # Exact solution
    u_exact = np.zeros_like(u_pred)
    for i, t in enumerate(t_test):
        u_exact[i, :] = np.exp(-(np.pi**2) * t) * np.sin(np.pi * x_test)

    # ---------------------------------------------------------------------
    # 1) Line plots at selected time snapshots
    # ---------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    times_to_plot = [0.0, 0.25, 0.5, 0.75, 1.0]

    for t_val in times_to_plot:
        # find closest index in t_test
        idx = (np.abs(t_test - t_val)).argmin()
        ax2.plot(
            x_test,
            u_exact[idx, :],
            "--",
            alpha=0.7,
            label=f"Exact t={t_test[idx]:.2f}",
        )
        ax2.plot(
            x_test,
            u_pred[idx, :],
            "-",
            label=f"PINN t={t_test[idx]:.2f}",
        )

    ax2.set_xlabel("x")
    ax2.set_ylabel("u(x,t)")
    ax2.set_title("Heat equation solution at selected times")
    ax2.legend(loc="upper right", fontsize=8, ncol=2)
    ax2.grid(True)
    

    # ---------------------------------------------------------------------
    # 2) Heatmaps for exact vs predicted
    # ---------------------------------------------------------------------
    X_mesh, T_mesh = np.meshgrid(x_test, t_test)

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    im1 = ax3a.pcolormesh(X_mesh, T_mesh, u_exact, shading="auto", cmap="inferno")
    ax3a.set_title("Exact solution")
    ax3a.set_xlabel("x")
    ax3a.set_ylabel("t")
    fig3.colorbar(im1, ax=ax3a, label="u(x,t)")

    im2 = ax3b.pcolormesh(X_mesh, T_mesh, u_pred, shading="auto", cmap="inferno")
    ax3b.set_title("PINN solution")
    ax3b.set_xlabel("x")
    fig3.colorbar(im2, ax=ax3b, label="u(x,t)")
    

    fig3.suptitle("Heat equation: exact vs PINN")

    # ---------------------------------------------------------------------
    # Print global max error and show plots
    # ---------------------------------------------------------------------
    max_error = np.max(np.abs(u_pred - u_exact))
    print(f"Max absolute error on grid: {max_error:.3e}")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()