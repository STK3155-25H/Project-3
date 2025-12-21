# pinn_vs_euler.py

import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from src.Heat1D import Heat1D           # adatta se il modulo ha nome diverso
from src.Euler import EulerHeat1D  # la classe EulerHeat1D definita prima


def main():
    # -------------------------------------------------------------
    # Setup problema test
    # -------------------------------------------------------------
    alpha = 1.0
    L = 1.0
    T = 0.5

    def u_exact(x, t):
        """
        Soluzione analitica:
        u(x,t) = exp(-alpha * pi^2 * t) * sin(pi * x)
        x e t possono essere array broadcastabili.
        """
        return np.exp(-alpha * (np.pi ** 2) * t) * np.sin(np.pi * x)

    u0_func = lambda x: np.sin(np.pi * x)
    # BC omogenee (ritorna array della stessa shape di t)
    g0_func = lambda t: np.zeros_like(t)
    gL_func = lambda t: np.zeros_like(t)

    # Cartella di output
    out_dir = os.path.join("output", "pinn_vs_euler")
    os.makedirs(out_dir, exist_ok=True)

    # -------------------------------------------------------------
    # 1. Euler FD
    # -------------------------------------------------------------
    euler_solver = EulerHeat1D(alpha=alpha, L=L, T=T, Nx=101, dt=None)
    t, x, U_euler = euler_solver.solve(
        u0_func=u0_func,
        g0_func=g0_func,
        gL_func=gL_func,
    )

    Nt = len(t)
    Nx = len(x)

    # -------------------------------------------------------------
    # 2. PINN (Heat1D)
    # -------------------------------------------------------------
    pinn_model = Heat1D(
        alpha=alpha,
        L=L,
        T=T,
        hidden_width=50,
        hidden_depth=3,
        seed=1234,
    )

    # Campionamento punti interni / condizioni
    N_f = 10_000
    X_f = pinn_model.sample_interior(N_f)

    N_ic = 200
    X_ic, u_ic = pinn_model.sample_initial(N_ic, u0_func)

    N_bc = 200
    X_bc, u_bc = pinn_model.sample_boundary(N_bc, g0_func, gL_func)

    # Unisco IC + BC
    X_b = np.vstack([X_ic, X_bc])
    u_b = np.vstack([u_ic, u_bc])

    pinn_model.fit(
        X_f=X_f,
        X_b=X_b,
        u_b=u_b,
        bc_weight=1.0,
        optimizer_cls=torch.optim.Adam,
        optimizer_params={"lr": 1e-3},
        epochs=5000,
        batches=40,
        use_amp=False,
    )

    # -------------------------------------------------------------
    # 3. Griglia (x,t) comune + soluzione analitica
    # -------------------------------------------------------------
    # Griglia 2D: T_grid[n,j] = t_n, X_grid[n,j] = x_j
    T_grid, X_grid = np.meshgrid(t, x, indexing="ij")  # shape (Nt, Nx)

    U_exact_grid = u_exact(X_grid, T_grid)  # shape (Nt, Nx)

    # -------------------------------------------------------------
    # 4. Soluzione PINN su tutta la griglia
    # -------------------------------------------------------------
    XT_flat = np.column_stack([X_grid.ravel(), T_grid.ravel()])  # (Nt*Nx, 2)
    XT_torch = torch.as_tensor(
        XT_flat, dtype=torch.float32, device=pinn_model.device
    )

    with torch.no_grad():
        U_pinn_flat = pinn_model.forward(XT_torch).cpu().numpy().ravel()

    U_pinn_grid = U_pinn_flat.reshape(Nt, Nx)

    # -------------------------------------------------------------
    # 5. Errori puntuali e MSE 2D
    # -------------------------------------------------------------
    # Euler già su griglia (Nt, Nx)
    U_euler_grid = U_euler  # stessa shape (Nt, Nx)

    err_euler_grid = U_euler_grid - U_exact_grid
    err_pinn_grid = U_pinn_grid - U_exact_grid

    mse_euler_grid = err_euler_grid ** 2
    mse_pinn_grid = err_pinn_grid ** 2

    # MSE medi su x per ciascun istante t (come prima)
    mse_euler_time = mse_euler_grid.mean(axis=1)  # shape (Nt,)
    mse_pinn_time = mse_pinn_grid.mean(axis=1)    # shape (Nt,)

    # -------------------------------------------------------------
    # 6. Salvataggio CSV
    # -------------------------------------------------------------
    # MSE vs time
    mse_time_mat = np.column_stack([t, mse_euler_time, mse_pinn_time])
    np.savetxt(
        os.path.join(out_dir, "mse_vs_time.csv"),
        mse_time_mat,
        delimiter=",",
        header="t,mse_euler,mse_pinn",
        comments="",
    )

    # Heatmap MSE 2D (righe = t, colonne = x)
    np.savetxt(
        os.path.join(out_dir, "mse_euler_grid.csv"),
        mse_euler_grid,
        delimiter=",",
    )
    np.savetxt(
        os.path.join(out_dir, "mse_pinn_grid.csv"),
        mse_pinn_grid,
        delimiter=",",
    )

    # (opzionale) salvi anche i vettori x e t per riferimento
    np.savetxt(os.path.join(out_dir, "x_grid.csv"), x, delimiter=",")
    np.savetxt(os.path.join(out_dir, "t_grid.csv"), t, delimiter=",")

    # -------------------------------------------------------------
    # 7. Plot MSE vs time
    # -------------------------------------------------------------

    plt.figure(figsize=(8, 5))
    
    # First axis for Euler
    fig, ax1 = plt.subplots(figsize=(8,5))
    ax1.plot(t, mse_euler_time, color='blue', linewidth=2, label='Euler FD')
    ax1.set_xlabel("Time t")
    ax1.set_ylabel("Euler MSE", color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True)

    # Second axis for PINN
    ax2 = ax1.twinx()
    ax2.plot(t, mse_pinn_time, color='red', linewidth=2, label='PINN')
    ax2.set_ylabel("PINN MSE", color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    # Title
    plt.title("MSE vs Time: Euler vs PINN (1D Heat Equation)")

    # Optional: combined legend
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mse_vs_time_dual_axis.png"), dpi=300)
    plt.show()

    # -------------------------------------------------------------
    # 8. Heatmap MSE Euler
    # -------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    im1 = plt.imshow(
        mse_euler_grid,
        extent=[x.min(), x.max(), t.min(), t.max()],
        origin="lower",
        aspect="auto",
    )
    plt.colorbar(im1, label="MSE")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("Euler FD MSE Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mse_euler_heatmap.png"), dpi=300)

    # -------------------------------------------------------------
    # 9. Heatmap MSE PINN
    # -------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    im2 = plt.imshow(
        mse_pinn_grid,
        extent=[x.min(), x.max(), t.min(), t.max()],
        origin="lower",
        aspect="auto",
    )
    plt.colorbar(im2, label="MSE")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("PINN MSE Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mse_pinn_heatmap.png"), dpi=300)

    # Se vuoi anche vedere le figure a schermo:
    # plt.show()


if __name__ == "__main__":
    main()
