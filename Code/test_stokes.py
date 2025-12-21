"""
test_navier_stokes_anim.py
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from src import NavierStokes2D
import os

def main():
    # ---------------------------------------------------------
    # 1. Setup Domain & Physics
    # ---------------------------------------------------------
    # Lower nu = Higher Reynolds number = More chaotic/fluid-like
    # nu = 0.01 is Re=100 (Laminar but interesting vortex)
    nu = 0.01  
    model = NavierStokes2D(nu=nu, hidden_width=64, hidden_depth=6)

    # ---------------------------------------------------------
    # 2. Generate Data 
    # ---------------------------------------------------------
    print("Generating Lid-Driven Cavity data...")

    # Domain: Square box [0,1] x [0,1], Time [0,5]
    # We simulate longer time to see the vortex spin up from rest
    N_f = 20_000
    x = np.random.uniform(0, 1, (N_f, 1))
    y = np.random.uniform(0, 1, (N_f, 1))
    t = np.random.uniform(0, 5, (N_f, 1))
    X_f = np.hstack([x, y, t])

    # --- Initial Condition (t=0) ---
    # Start from REST (u=0, v=0). The moving lid will spin it up.
    N_ic = 1000
    X_ic = np.hstack([
        np.random.uniform(0, 1, (N_ic, 1)), # x
        np.random.uniform(0, 1, (N_ic, 1)), # y
        np.zeros((N_ic, 1))                 # t=0
    ])
    # Target: Stationary fluid
    Y_ic = np.zeros((N_ic, 3)) # u=0, v=0, p=0

    # --- Boundary Conditions (Walls) ---
    N_bc = 2000
    t_bc = np.random.uniform(0, 5, (N_bc, 1))
    
    # We pick which wall the point is on: 0=Left, 1=Right, 2=Bottom, 3=Top
    side = np.random.choice([0, 1, 2, 3], N_bc)
    
    x_b = np.zeros((N_bc, 1))
    y_b = np.zeros((N_bc, 1))
    u_b_val = np.zeros((N_bc, 1))
    v_b_val = np.zeros((N_bc, 1))
    p_b_val = np.zeros((N_bc, 1)) # We generally don't enforce p at walls in PINNs, but 0 helps stability

    # Left Wall (x=0) -> No slip (u=0, v=0)
    idx = (side == 0)
    x_b[idx] = 0.0
    y_b[idx] = np.random.uniform(0, 1, (sum(idx), 1))

    # Right Wall (x=1) -> No slip (u=0, v=0)
    idx = (side == 1)
    x_b[idx] = 1.0
    y_b[idx] = np.random.uniform(0, 1, (sum(idx), 1))

    # Bottom Wall (y=0) -> No slip (u=0, v=0)
    idx = (side == 2)
    y_b[idx] = 0.0
    x_b[idx] = np.random.uniform(0, 1, (sum(idx), 1))

    # --- TOP WALL (y=1) -> MOVING LID ---
    # This is the "perturbation" / forcing. 
    # u = 1.0 (moving right), v = 0
    idx = (side == 3)
    y_b[idx] = 1.0
    x_b[idx] = np.random.uniform(0, 1, (sum(idx), 1))
    u_b_val[idx] = 1.0  # <--- The Source of Energy!

    X_bound = np.hstack([x_b, y_b, t_bc])
    Y_bound = np.hstack([u_b_val, v_b_val, p_b_val])

    # Combine Data
    X_b = np.vstack([X_ic, X_bound])
    u_b = np.vstack([Y_ic, Y_bound])

    # ---------------------------------------------------------
    # 3. Train
    # ---------------------------------------------------------
    print("Training Lid-Driven Cavity...")
    model.fit(
        X_f=X_f,
        pde_func=model.pde_residual,
        X_b=X_b,
        u_b=u_b,
        bc_weight=20.0, # High weight to force the Lid movement
        optimizer_cls=torch.optim.Adam,
        optimizer_params={"lr": 1e-3},
        epochs=10000,   # Needs more epochs to propagate the wall motion inward
        batches=4,
        use_amp=False
    )

    # ---------------------------------------------------------
    # 4. Animation
    # ---------------------------------------------------------
    print("Creating animation...")
    res = 50
    x_vals = np.linspace(0, 1, res)
    y_vals = np.linspace(0, 1, res)
    X_grid, Y_grid = np.meshgrid(x_vals, y_vals)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.pcolormesh(X_grid, Y_grid, np.zeros_like(X_grid), cmap='jet', shading='auto', vmin=0, vmax=1.0)
    fig.colorbar(cax, ax=ax, label="Speed |V|")

    def update(frame):
        # We visualize time from 0 to 5
        t_current = frame * (5.0 / 50.0)
        
        x_flat = X_grid.flatten()
        y_flat = Y_grid.flatten()
        t_flat = np.full_like(x_flat, t_current)
        
        X_in = np.vstack([x_flat, y_flat, t_flat]).T
        u, v, p = model.predict_velocity(X_in)
        
        vel_mag = np.sqrt(u**2 + v**2).reshape(res, res)
        u_grid = u.reshape(res, res)
        v_grid = v.reshape(res, res)

        ax.clear()
        ax.set_title(f"Lid-Driven Cavity (t={t_current:.2f})")
        # Plot Speed
        cax = ax.pcolormesh(X_grid, Y_grid, vel_mag, cmap='jet', shading='auto', vmin=0, vmax=1.0)
        
        # Streamlines are better for vortices than quiver
        ax.streamplot(X_grid, Y_grid, u_grid, v_grid, color='white', density=1.0, linewidth=0.5, arrowsize=0.5)
        
        # Enforce limits
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        return cax,

    anim = FuncAnimation(fig, update, frames=50, interval=100)

    output_dir = os.path.join("output", "stokes")
    os.makedirs(output_dir, exist_ok=True)
    anim.save(os.path.join(output_dir, "lid_driven_cavity.gif"), writer='pillow', fps=15)
    print(f"Saved lid_driven_cavity.gif to {output_dir}")

if __name__ == "__main__":
    main()