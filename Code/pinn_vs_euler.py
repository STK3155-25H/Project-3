# experiment_pinn_vs_euler_heat.py

import numpy as np
import torch
import matplotlib.pyplot as plt

from src import Heat1D           # adjust if Heat1D is in another module
from src import EulerHeat1D  # the class above


def main():
    # -------------------------------------------------------------
    # Problem setup: u_t = alpha u_xx, u(0,t)=u(1,t)=0, u(x,0)=sin(pi x)
    # Analytical solution: u(x,t) = exp(-alpha*pi^2*t) * sin(pi*x)
    # -------------------------------------------------------------
    alpha = 1.0
    L = 1.0
    T = 0.5

    def u_exact(x, t):
        """Analytical solution evaluated on arrays x, scalar t."""
        return np.exp(-alpha * (np.pi**2) * t) * np.sin(np.pi * x)

    u0_func = lambda x: np.sin(np.pi * x)
    g0_func = lambda t: np.zeros_like(t)
    gL_func = lambda t: np.zeros_like(t)


    # -------------------------------------------------------------
    # 1. Euler FD solver
    # -------------------------------------------------------------
    euler_solver = EulerHeat1D(alpha=alpha, L=L, T=T, Nx=101, dt=None)
    t_euler, x_euler, U_euler = euler_solver.solve(
        u0_func=u0_func,
        g0_func=g0_func,
        gL_func=gL_func,
    )

    # -------------------------------------------------------------
    # 2. PINN solver (Heat1D wrapper you already have)
    # -------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pinn_model = Heat1D(
        alpha=alpha,
        L=L,
        T=T,
        hidden_width=50,
        hidden_depth=3,
        seed=1234,
    )

    # Interior PDE points
    N_f = 10_000
    X_f = pinn_model.sample_interior(N_f)

    # Initial condition points (t=0)
    N_ic = 200
    X_ic, u_ic = pinn_model.sample_initial(N_ic, u0_func)

    # Boundary condition points (x=0 and x=L, for 0 < t < T)
    N_bc = 200
    X_bc, u_bc = pinn_model.sample_boundary(N_bc, g0_func, gL_func)

    # Combine all boundary-type constraints (IC + BC)
    X_b = np.vstack([X_ic, X_bc])
    u_b = np.vstack([u_ic, u_bc])

    # Train PINN
    pinn_model.fit(
        X_f=X_f,
        X_b=X_b,
        u_b=u_b,
        bc_weight=1.0,
        optimizer_cls=torch.optim.Adam,
        optimizer_params={"lr": 1e-3},
        epochs=5000,
        batches=10,
        use_amp=False,
    )

    # -------------------------------------------------------------
    # 3. Evaluate Euler, PINN, and exact solution on same (x,t) mesh
    # -------------------------------------------------------------
    # Use Euler grid as reference
    x = x_euler
    t = t_euler
    Nt = len(t)
    Nx = len(x)

    mse_euler = np.zeros(Nt)
    mse_pinn = np.zeros(Nt)

    for n, tn in enumerate(t):
        # Analytical solution at this time
        u_ex = u_exact(x, tn)

        # Euler solution at this time
        u_eul = U_euler[n, :]

        # PINN solution at this time
        X_eval = np.column_stack([x, tn * np.ones_like(x)])
        X_t = torch.as_tensor(X_eval, dtype=torch.float32, device=pinn_model.device)

        with torch.no_grad():
            u_pinn_t = pinn_model.forward(X_t).cpu().numpy().ravel()

        # MSE over the spatial grid
        mse_euler[n] = np.mean((u_eul - u_ex) ** 2)
        mse_pinn[n] = np.mean((u_pinn_t - u_ex) ** 2)

    # -------------------------------------------------------------
    # 4. Plot MSE vs time
    # -------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(t, mse_euler, label="Euler FD", linewidth=2)
    plt.plot(t, mse_pinn, label="PINN", linewidth=2)
    plt.xlabel("Time t")
    plt.ylabel("MSE over spatial grid")
    plt.title("MSE vs Time: Euler vs PINN (1D Heat Equation)")
    plt.legend()
    plt.grid(True)
    # Optional: comment/uncomment if you want log scale on y
    # plt.yscale("log")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
