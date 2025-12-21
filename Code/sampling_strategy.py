# experiment_sampling_strategy_heat.py

import os
import json
from datetime import datetime

import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
import pandas as pd

from src import Heat1D  # Heat1D must be exposed in src/__init__.py


# -------------------------------------------------------------
# Analytic solution and grids
# -------------------------------------------------------------
def analytic_solution(x, t, alpha=1.0):
    """
    Exact solution for u_t = alpha u_xx with:
        u(x,0) = sin(pi x),  u(0,t)=u(1,t)=0
    """
    return np.exp(-alpha * (np.pi ** 2) * t) * np.sin(np.pi * x)


def make_xt_grid(L, T, n_x=101, n_t=101, alpha=1.0):
    x = np.linspace(0.0, L, n_x)
    t = np.linspace(0.0, T, n_t)
    X_grid, T_grid = np.meshgrid(x, t)
    X_flat = X_grid.flatten().reshape(-1, 1)
    T_flat = T_grid.flatten().reshape(-1, 1)
    X_in = np.hstack([X_flat, T_flat])
    u_true_grid = analytic_solution(X_grid, T_grid, alpha=alpha)
    return x, t, X_in, u_true_grid


def evaluate_model_on_grid(model, L, T, alpha, n_x=101, n_t=101):
    device = model.device
    x, t, X_in, u_true_grid = make_xt_grid(L, T, n_x=n_x, n_t=n_t, alpha=alpha)

    with torch.no_grad():
        X_t = torch.as_tensor(X_in, dtype=torch.float32, device=device)
        u_pred_flat = model.forward(X_t).cpu().numpy().reshape(len(t), len(x))

    error_grid = u_pred_flat - u_true_grid
    mse_vs_t = np.mean(error_grid ** 2, axis=1)
    global_mse = np.mean(error_grid ** 2)

    X_t_res = torch.tensor(X_in, dtype=torch.float32, device=device, requires_grad=True)
    residual_flat = model._default_pde_func(X_t_res)
    residual_grid = residual_flat.detach().cpu().numpy().reshape(len(t), len(x))

    return {
        "x": x,
        "t": t,
        "u_true_grid": u_true_grid,
        "u_pred_grid": u_pred_flat,
        "error_grid": error_grid,
        "mse_vs_t": mse_vs_t,
        "global_mse": global_mse,
        "residual_grid": residual_grid,
    }


# -------------------------------------------------------------
# Training loop (bc_weight fixed = 1)
# -------------------------------------------------------------
def train_pinn_sampling(
    model,
    X_f,
    X_b,
    u_b,
    epochs=2000,
    batches=10,
    lr=1e-3,
    bc_weight=1.0,
):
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

            residual = model._default_pde_func(X_batch)
            zeros = torch.zeros_like(residual)
            loss_pde = mse(residual, zeros)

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

        epoch_pde /= batch_count
        epoch_bc /= batch_count
        epoch_total /= batch_count

        history["pde"].append(epoch_pde)
        history["bc"].append(epoch_bc)
        history["total"].append(epoch_total)

        if (e + 1) % 200 == 0 or e == 0:
            print(
                f"Epoch {e+1}/{epochs} | "
                f"PDE: {epoch_pde:.4e} | BC: {epoch_bc:.4e} | Total: {epoch_total:.4e}"
            )

    return history


# -------------------------------------------------------------
# Main experiment: sampling strategies
# -------------------------------------------------------------
def main():
    SEED = 314
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    alpha = 0.2
    L = 1.0
    T_final = 1.0

    hidden_width = 50
    hidden_depth = 3

    epochs = 2000
    batches = 10
    lr = 1e-3
    bc_weight = 1.0

    # Different sampling strategies: (N_f, N_bc_total)
    sampling_strategies = [
        {"name": "interior_dominant", "N_f": 4000, "N_bc_total": 1000},
        {"name": "balanced",          "N_f": 2500, "N_bc_total": 2500},
        {"name": "boundary_dominant", "N_f": 1000, "N_bc_total": 4000},
    ]

    n_x_grid = 101
    n_t_grid = 101

    BASE_DIR = os.path.join("output", "sampling", "models")
    OUTPUT_DIR = os.path.join("output", "sampling", "results")
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_model_dir = os.path.join(BASE_DIR, run_name)
    run_output_dir = os.path.join(OUTPUT_DIR, run_name)
    os.makedirs(run_model_dir, exist_ok=True)
    os.makedirs(run_output_dir, exist_ok=True)

    config = {
        "SEED": SEED,
        "alpha": alpha,
        "L": L,
        "T_final": T_final,
        "hidden_width": hidden_width,
        "hidden_depth": hidden_depth,
        "epochs": epochs,
        "batches": batches,
        "lr": lr,
        "bc_weight": bc_weight,
        "sampling_strategies": sampling_strategies,
        "n_x_grid": n_x_grid,
        "n_t_grid": n_t_grid,
    }
    with open(os.path.join(run_model_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    summary_rows = []
    mse_vs_t_all = {}  # name -> (t, mse_vs_t)

    for strat in sampling_strategies:
        name = strat["name"]
        N_f = strat["N_f"]
        N_bc_total = strat["N_bc_total"]

        print("\n" + "=" * 80)
        print(f"Sampling strategy: {name}")
        print(f"  N_f = {N_f}, N_bc_total = {N_bc_total}")
        print("=" * 80)

        # Split BC into IC and spatial BC
        N_ic = N_bc_total // 2
        N_bc_time = N_bc_total - N_ic

        model = Heat1D(
            alpha=alpha,
            L=L,
            T=T_final,
            hidden_width=hidden_width,
            hidden_depth=hidden_depth,
            seed=SEED,
        )

        # Interior collocation
        X_f = model.sample_interior(N_f)

        # IC & BC
        def ic_func(x):
            return np.sin(np.pi * x)

        def bc_func(t):
            return np.zeros_like(t)

        X_ic, u_ic = model.sample_initial(N_ic, ic_func)
        X_bc, u_bc = model.sample_boundary(N_bc_time, bc_func, bc_func)
        X_b = np.vstack([X_ic, X_bc])
        u_b = np.vstack([u_ic, u_bc])

        # Train
        history = train_pinn_sampling(
            model=model,
            X_f=X_f,
            X_b=X_b,
            u_b=u_b,
            epochs=epochs,
            batches=batches,
            lr=lr,
            bc_weight=bc_weight,
        )

        # Save training history
        df_hist = pd.DataFrame(
            {
                "epoch": np.arange(1, epochs + 1),
                "total_loss": history["total"],
                "pde_loss": history["pde"],
                "bc_loss": history["bc"],
            }
        )
        df_hist.to_csv(
            os.path.join(run_output_dir, f"loss_history_sampling_{name}.csv"),
            index=False,
        )

        # Evaluate on grid
        eval_res = evaluate_model_on_grid(
            model,
            L=L,
            T=T_final,
            alpha=alpha,
            n_x=n_x_grid,
            n_t=n_t_grid,
        )

        x = eval_res["x"]
        t = eval_res["t"]
        error_grid = eval_res["error_grid"]
        mse_vs_t = eval_res["mse_vs_t"]
        global_mse = eval_res["global_mse"]
        residual_grid = eval_res["residual_grid"]

        mse_vs_t_all[name] = (t, mse_vs_t)

        # Save heatmaps as CSV
        df_err = pd.DataFrame(error_grid, index=t, columns=x)
        df_err.index.name = "t"
        df_err.columns.name = "x"
        df_err.to_csv(
            os.path.join(run_output_dir, f"error_grid_sampling_{name}.csv")
        )

        df_res = pd.DataFrame(residual_grid, index=t, columns=x)
        df_res.index.name = "t"
        df_res.columns.name = "x"
        df_res.to_csv(
            os.path.join(run_output_dir, f"residual_grid_sampling_{name}.csv")
        )

        # BC/IC validation
        N_bc_val = 1000
        X_ic_val, u_ic_val = model.sample_initial(N_bc_val // 2, ic_func)
        X_bc_val, u_bc_val = model.sample_boundary(N_bc_val // 2, bc_func, bc_func)
        X_b_val = np.vstack([X_ic_val, X_bc_val])
        u_b_val = np.vstack([u_ic_val, u_bc_val])

        with torch.no_grad():
            X_b_val_t = torch.as_tensor(
                X_b_val, dtype=torch.float32, device=model.device
            )
            u_b_pred_val = model.forward(X_b_val_t).cpu().numpy()

        bc_ic_mse = np.mean((u_b_pred_val - u_b_val) ** 2)

        print(
            f"{name} | Global interior MSE: {global_mse:.4e} | BC/IC MSE: {bc_ic_mse:.4e}"
        )

        summary_rows.append(
            {
                "strategy": name,
                "N_f": N_f,
                "N_bc_total": N_bc_total,
                "N_ic": N_ic,
                "N_bc_time": N_bc_time,
                "final_total_loss": history["total"][-1],
                "final_pde_loss": history["pde"][-1],
                "final_bc_loss": history["bc"][-1],
                "global_interior_mse": global_mse,
                "bc_ic_val_mse": bc_ic_mse,
            }
        )

        # --- Visualizations for this strategy ---

        # 1) Error heatmap
        plt.figure(figsize=(7, 5))
        vmax = np.max(np.abs(error_grid))
        im = plt.imshow(
            error_grid,
            extent=[x[0], x[-1], t[-1], t[0]],
            aspect="auto",
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
        )
        plt.colorbar(im, label="Error u_pred - u_true")
        plt.xlabel("x")
        plt.ylabel("t")
        plt.title(f"Error heatmap (sampling={name})")
        plt.tight_layout()
        plt.savefig(
            os.path.join(run_output_dir, f"error_heatmap_sampling_{name}.png")
        )
        plt.close()

        # 2) Residual heatmap
        res_sq = residual_grid ** 2
        res_log = np.log10(res_sq + 1e-20)
        plt.figure(figsize=(7, 5))
        im = plt.imshow(
            res_log,
            extent=[x[0], x[-1], t[-1], t[0]],
            aspect="auto",
            cmap="viridis",
        )
        plt.colorbar(im, label="log10(residual^2)")
        plt.xlabel("x")
        plt.ylabel("t")
        plt.title(f"PDE residual heatmap (sampling={name})")
        plt.tight_layout()
        plt.savefig(
            os.path.join(run_output_dir, f"residual_heatmap_sampling_{name}.png")
        )
        plt.close()

        # 3) MSE vs t curve
        plt.figure(figsize=(6, 4))
        plt.plot(t, mse_vs_t, lw=2)
        plt.xlabel("t")
        plt.ylabel("Spatial MSE")
        plt.title(f"MSE(t) (sampling={name})")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            os.path.join(run_output_dir, f"mse_vs_t_sampling_{name}.png")
        )
        plt.close()

    # ---- Aggregated visuals across strategies ----
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(
        os.path.join(run_output_dir, "sampling_summary.csv"), index=False
    )

    # 4) MSE(t) for all sampling strategies
    plt.figure(figsize=(7, 5))
    for name in mse_vs_t_all:
        t, mse_vs_t = mse_vs_t_all[name]
        plt.plot(t, mse_vs_t, lw=2, label=name)
    plt.xlabel("t")
    plt.ylabel("Spatial MSE")
    plt.title("MSE(t) for different sampling strategies")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(run_output_dir, "mse_vs_t_all_sampling.png")
    )
    plt.close()

    # 5) Bar plot of global interior / BC-IC MSE vs strategy
    x_pos = np.arange(len(df_summary))
    width = 0.35
    plt.figure(figsize=(7, 5))
    plt.bar(
        x_pos - width / 2,
        df_summary["global_interior_mse"],
        width,
        label="Interior MSE",
    )
    plt.bar(
        x_pos + width / 2,
        df_summary["bc_ic_val_mse"],
        width,
        label="BC/IC MSE",
    )
    plt.xticks(x_pos, df_summary["strategy"], rotation=20)
    plt.ylabel("MSE")
    plt.title("Global errors vs sampling strategy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(run_output_dir, "global_mse_vs_sampling.png")
    )
    plt.close()

    print("\nSampling experiment completed. All data & plots in:", run_output_dir)


if __name__ == "__main__":
    main()
