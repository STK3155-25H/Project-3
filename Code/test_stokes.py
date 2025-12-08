"""
test_navier_stokes_anim.py
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from src.NavierStokes import NavierStokes2D

def main():
    # ---------------------------------------------------------
    # 1. Setup Domain & Physics
    # ---------------------------------------------------------
    nu = 0.01
    model = NavierStokes2D(nu=nu, hidden_width=64, hidden_depth=6)

    # ---------------------------------------------------------
    # 2. Generate Data (Collocation + Initial/Boundary)
    # ---------------------------------------------------------
    print("Generating training data...")
    
    # Domain limits: x=[-1,1], y=[-1,1], t=[0,1]
    N_f = 20_000
    x = np.random.uniform(-1, 1, (N_f, 1))
    y = np.random.uniform(-1, 1, (N_f, 1))
    t = np.random.uniform(0, 1, (N_f, 1))
    X_f = np.hstack([x, y, t])

    # Initial Condition (t=0) - Taylor-Green Vortex style
    # Exact solution for checking: u = -cos(x)sin(y)e^(-2*nu*t), v = sin(x)cos(y)e^(-2*nu*t)
    N_ic = 1000
    x_ic = np.random.uniform(-1, 1, (N_ic, 1))
    y_ic = np.random.uniform(-1, 1, (N_ic, 1))
    t_ic = np.zeros_like(x_ic)
    
    u_ic = -np.cos(np.pi * x_ic) * np.sin(np.pi * y_ic)
    v_ic =  np.sin(np.pi * x_ic) * np.cos(np.pi * y_ic)
    p_ic = np.zeros_like(u_ic) # Pressure is harder to pin down, usually 0 mean
    
    X_init = np.hstack([x_ic, y_ic, t_ic])
    # We provide [u, v, p] as targets
    Y_init = np.hstack([u_ic, v_ic, p_ic])

    # Boundary Conditions (Spatial walls at x=-1,1 and y=-1,1)
    # For this specific vortex, BCs are periodic or specific Dirichlet.
    # We will enforce Dirichlet from the exact solution to keep it stable.
    N_bc = 1000
    # Randomly sample boundaries
    side = np.random.choice([0, 1, 2, 3], N_bc)
    x_b = np.zeros((N_bc, 1))
    y_b = np.zeros((N_bc, 1))
    t_b = np.random.uniform(0, 1, (N_bc, 1))

    # Fill coords
    x_b[side==0] = -1; y_b[side==0] = np.random.uniform(-1,1,(sum(side==0),1)) # Left
    x_b[side==1] =  1; y_b[side==1] = np.random.uniform(-1,1,(sum(side==1),1)) # Right
    y_b[side==2] = -1; x_b[side==2] = np.random.uniform(-1,1,(sum(side==2),1)) # Bottom
    y_b[side==3] =  1; x_b[side==3] = np.random.uniform(-1,1,(sum(side==3),1)) # Top
    
    # Compute Exact BC values (Dirichlet)
    u_b_val = -np.cos(np.pi * x_b) * np.sin(np.pi * y_b) * np.exp(-2*nu*np.pi*np.pi*t_b)
    v_b_val =  np.sin(np.pi * x_b) * np.cos(np.pi * y_b) * np.exp(-2*nu*np.pi*np.pi*t_b)
    p_b_val = -0.25 * (np.cos(2*np.pi*x_b) + np.cos(2*np.pi*y_b)) * np.exp(-4*nu*np.pi*np.pi*t_b)

    X_bound = np.hstack([x_b, y_b, t_b])
    Y_bound = np.hstack([u_b_val, v_b_val, p_b_val])

    # Combine Data
    X_b = np.vstack([X_init, X_bound])
    u_b = np.vstack([Y_init, Y_bound]) # This contains [u, v, p]

    # ---------------------------------------------------------
    # 3. Train
    # ---------------------------------------------------------
    print("Training Navier-Stokes PINN...")
    # Using the custom residual function defined in the class
    model.fit(
        X_f=X_f,
        pde_func=model.pde_residual,
        X_b=X_b,
        u_b=u_b,
        bc_weight=5.0, # Stronger BC enforcement
        optimizer_cls=torch.optim.Adam,
        optimizer_params={"lr": 1e-3},
        epochs=3000, 
        batches=2, # Split into 2 batches
        use_amp=False # Keep False for NS (high order derivs unstable in fp16)
    )

    # ---------------------------------------------------------
    # 4. Animation
    # ---------------------------------------------------------
    print("Creating animation...")
    
    # Grid for visualization
    res = 50
    x_vals = np.linspace(-1, 1, res)
    y_vals = np.linspace(-1, 1, res)
    X_grid, Y_grid = np.meshgrid(x_vals, y_vals)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # Initial frame
    cax = ax.pcolormesh(X_grid, Y_grid, np.zeros_like(X_grid), cmap='jet', shading='auto', vmin=-1, vmax=1)
    fig.colorbar(cax, ax=ax, label="Velocity Magnitude")
    quiver = None

    def update(frame):
        nonlocal quiver
        t_current = frame / 50.0 # Time from 0.0 to 1.0
        
        # Prepare Input
        # flatten grid
        x_flat = X_grid.flatten()
        y_flat = Y_grid.flatten()
        t_flat = np.full_like(x_flat, t_current)
        
        X_in = np.vstack([x_flat, y_flat, t_flat]).T # Shape (N, 3)
        
        u, v, p = model.predict_velocity(X_in)
        
        # Velocity Magnitude
        vel_mag = np.sqrt(u**2 + v**2).reshape(res, res)
        u_grid = u.reshape(res, res)
        v_grid = v.reshape(res, res)

        ax.clear()
        ax.set_title(f"Navier-Stokes Flow (t={t_current:.2f})")
        cax = ax.pcolormesh(X_grid, Y_grid, vel_mag, cmap='jet', shading='auto', vmin=0, vmax=1.2)
        
        # Quiver plot (downsampled for clarity)
        skip = 4
        ax.quiver(X_grid[::skip, ::skip], Y_grid[::skip, ::skip], 
                  u_grid[::skip, ::skip], v_grid[::skip, ::skip], color='white', scale=20)
        
        return cax,

    # Generate 50 frames
    anim = FuncAnimation(fig, update, frames=50, interval=100)
    
    # Save
    save_path = "navier_stokes_2d.gif"
    print(f"Saving animation to {save_path}...")
    anim.save(save_path, writer='pillow', fps=15)
    plt.close()
    print("Done!")

if __name__ == "__main__":
    main()