# experiment_bc_weight_heat.py

import os
import json
from datetime import datetime

import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

from src import Heat1D  # Assumes Heat1D is exposed from src/__init__.py

# -------------------------------------------------------------
# Utility: analytic solution and validation grid
# -------------------------------------------------------------
def analytic_solution(x, t, alpha=1.0):
    """
    Exact solution for u_t = alpha u_xx with:
      u(x,0) = sin(pi x), u(0,t)=u(1,t)=0
    u(x,t) = exp(-alpha * pi^2 * t) * sin(pi x)
    """
    return np.exp(-alpha * (np.pi ** 2) * t) * np.sin(np.pi * x)


def generate_validation_grid(N=2000, alpha=1.0):
    """
    Generates a dense grid of (x, t) and returns:
      X_val  : (N, 2) array of (x,t)
      u_true : (N, 1) array of analytic solution
    """
    n_side = int(np.sqrt(N))
    x = np.linspace(0.0, 1.0, n_side)
    t = np.linspace(0.0, 1.0, n_side)
    X, T = np.meshgrid(x, t)
    X_flat = X.flatten().reshape(-1, 1)
    T_flat = T.flatten().reshape(-1, 1)

    X_val = np.hstack([X_flat, T_flat])
    u_true = analytic_solution(X_flat, T_flat, alpha=alpha)
    return X_val, u_true.reshape(-1, 1)


# -------------------------------------------------------------
# Training routine that tracks PDE, BC, and total loss per epoch
# -------------------------------------------------------------
def train_pinn_bc_weight(
    model,
    X_f,
    X_b,
    u_b,
    bc_weight=1.0,
    epochs=2000,
    batches=10,
    lr=1e-3,
):
    """
    Custom training loop for PINN where we track:
      - total loss (PDE + bc_weight * BC)
      - PDE loss
      - BC loss
    per epoch.

    Returns a dict with lists:
      history = {"total": [...], "pde": [...], "bc": [...]}
    """
    device = model.device
    mse = nn.MSELoss()

    X_f_t = torch.as_tensor(X_f, dtype=torch.float32, device=device)
    X_b_t = torch.as_tensor(X_b, dtype=torch.float32, device=device)
    u_b_t = torch.as_tensor(u_b, dtype=torch.float32, device=device)
    if u_b_t.ndim == 1:
        u_b_t = u_b_t.view(-1, 1)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_f = X_f_t.size(0)
    batch_size = max(1, n_f // batches)

    history = {"total": [], "pde": [], "bc": []}

    for e in range(epochs):
        # Shuffle interior points
        perm = torch.randperm(n_f, device=device)
        X_f_shuffled = X_f_t[perm]

        epoch_pde = 0.0
        epoch_bc = 0.0
        epoch_total = 0.0
        batch_count = 0

        for i in range(0, n_f, batch_size):
            X_batch = X_f_shuffled[i : i + batch_size]
            X_batch.requires_grad_(True)

            optimizer.zero_grad()

            # PDE residual
            residual = model._default_pde_func(X_batch)
            zeros = torch.zeros_like(residual)
            loss_pde = mse(residual, zeros)

            # Boundary condition loss (evaluated on full BC set every batch)
            u_b_pred = model.forward(X_b_t)
            loss_bc = mse(u_b_pred, u_b_t)

            loss = loss_pde + bc_weight * loss_bc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_pde += loss_pde.item()
            epoch_bc += loss_bc.item()
            epoch_total += loss.item()
            batch_count += 1

        # Average over batches for this epoch
        epoch_pde /= batch_count
        epoch_bc /= batch_count
        epoch_total /= batch_count

        history["pde"].append(epoch_pde)
        history["bc"].append(epoch_bc)
        history["total"].append(epoch_total)

        if (e + 1) % 100 == 0 or e == 0:
            print(
                f"Epoch {e+1}/{epochs} | "
                f"PDE: {epoch_pde:.4e} | BC: {epoch_bc:.4e} | Total: {epoch_total:.4e}"
            )

    return history


# -------------------------------------------------------------
# Main experiment: vary bc_weight
# -------------------------------------------------------------
def main():
    # ----------------- Global experiment settings -----------------
    SEED = 314
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    alpha = 0.2
    L = 1.0
    T_final = 1.0

    # Architecture fixed for this experiment
    hidden_width = 50
    hidden_depth = 3

    # Data sizes
    N_f = 5000         # interior collocation points
    N_ic = 500         # initial condition points (t=0)
    N_bc_time = 500    # boundary points in time (x=0 and x=L -> 2*N_bc_time BC points)

    # Training hyperparameters
    epochs = 2000
    batches = 10
    lr = 1e-3

    # Weights for BC term to test
    bc_weights = [0.1, 1.0, 10.0, 50.0]

    # Output directories
    BASE_DIR = "Models_BCWeight_Heat"
    OUTPUT_DIR = "Output_BCWeight_Heat"
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_model_dir = os.path.join(BASE_DIR, run_name)
    run_output_dir = os.path.join(OUTPUT_DIR, run_name)
    os.makedirs(run_model_dir, exist_ok=True)
    os.makedirs(run_output_dir, exist_ok=True)

    # Save config
    config = {
        "SEED": SEED,
        "alpha": alpha,
        "L": L,
        "T_final": T_final,
        "hidden_width": hidden_width,
        "hidden_depth": hidden_depth,
        "N_f": N_f,
        "N_ic": N_ic,
        "N_bc_time": N_bc_time,
        "epochs": epochs,
        "batches": batches,
        "lr": lr,
        "bc_weights": bc_weights,
    }
    with open(os.path.join(run_model_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    # Validation grid for interior error
    X_val, u_val_true = generate_validation_grid(N=2000, alpha=alpha)

    # Store final metrics vs bc_weight
    summary_rows = []

    for bw in bc_weights:
        print("\n" + "=" * 70)
        print(f"Training PINN with bc_weight = {bw}")
        print("=" * 70)

        # Instantiate model
        model = Heat1D(
            alpha=alpha,
            L=L,
            T=T_final,
            hidden_width=hidden_width,
            hidden_depth=hidden_depth,
            seed=SEED,
        )

        # Generate interior points
        X_f = model.sample_interior(N_f)

        # Initial condition: u(x,0) = sin(pi x)
        def ic_func(x):
            return np.sin(np.pi * x)

        # Boundary conditions: homogeneous Dirichlet
        def bc_func(t):
            return np.zeros_like(t)

        # Sample IC and BC
        X_ic, u_ic = model.sample_initial(N_ic, ic_func)
        X_bc, u_bc = model.sample_boundary(N_bc_time, bc_func, bc_func)

        # Combine into a single BC+IC dataset
        X_b = np.vstack([X_ic, X_bc])
        u_b = np.vstack([u_ic, u_bc])

        # Train with tracking
        history = train_pinn_bc_weight(
            model=model,
            X_f=X_f,
            X_b=X_b,
            u_b=u_b,
            bc_weight=bw,
            epochs=epochs,
            batches=batches,
            lr=lr,
        )

        # Save per-epoch loss history to CSV
        import pandas as pd

        df_hist = pd.DataFrame(
            {
                "epoch": np.arange(1, epochs + 1),
                "total_loss": history["total"],
                "pde_loss": history["pde"],
                "bc_loss": history["bc"],
            }
        )
        csv_loss_path = os.path.join(
            run_output_dir, f"loss_history_bc_weight_{bw}.csv"
        )
        df_hist.to_csv(csv_loss_path, index=False)

        # Compute validation interior MSE vs analytic solution
        with torch.no_grad():
            X_val_t = torch.as_tensor(
                X_val, dtype=torch.float32, device=model.device
            )
            u_pred = model.forward(X_val_t).cpu().numpy()

        interior_mse = np.mean((u_pred - u_val_true) ** 2)

        # Compute BC/IC error on a fresh validation BC set
        N_bc_val = 1000
        X_ic_val, u_ic_val = model.sample_initial(N_bc_val // 2, ic_func)
        X_bc_val, u_bc_val = model.sample_boundary(
            N_bc_val // 2, bc_func, bc_func
        )
        X_b_val = np.vstack([X_ic_val, X_bc_val])
        u_b_val = np.vstack([u_ic_val, u_bc_val])
        u_b_val_true = u_b_val  # BC and IC are exact from functions

        with torch.no_grad():
            X_b_val_t = torch.as_tensor(
                X_b_val, dtype=torch.float32, device=model.device
            )
            u_b_pred_val = model.forward(X_b_val_t).cpu().numpy()

        bc_mse = np.mean((u_b_pred_val - u_b_val_true) ** 2)

        print(
            f"bc_weight={bw} | Interior MSE: {interior_mse:.4e} | BC/IC MSE: {bc_mse:.4e}"
        )

        summary_rows.append(
            {
                "bc_weight": bw,
                "final_total_loss": history["total"][-1],
                "final_pde_loss": history["pde"][-1],
                "final_bc_loss": history["bc"][-1],
                "interior_val_mse": interior_mse,
                "bc_ic_val_mse": bc_mse,
            }
        )

        # Optional: simple plot of losses for this bc_weight
        plt.figure(figsize=(7, 4))
        plt.plot(df_hist["epoch"], df_hist["pde_loss"], label="PDE loss")
        plt.plot(df_hist["epoch"], df_hist["bc_loss"], label="BC loss")
        plt.plot(df_hist["epoch"], df_hist["total_loss"], label="Total loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Loss curves (bc_weight={bw})")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plot_path = os.path.join(
            run_output_dir, f"loss_curves_bc_weight_{bw}.png"
        )
        plt.savefig(plot_path)
        plt.close()

    # Save summary CSV
    import pandas as pd

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(
        os.path.join(run_output_dir, "bc_weight_summary.csv"),
        index=False,
    )

    print("\nExperiment completed. Data saved in:", run_output_dir)


if __name__ == "__main__":
    main()
