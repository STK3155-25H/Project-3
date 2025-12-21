import numpy as np
import os
import pandas as pd
from datetime import datetime
import json
import torch
from torch import nn
import matplotlib.pyplot as plt
from tqdm import tqdm

# Import your specific classes
# Assumes your files are in a folder named 'src' or in the same root
from src import Heat1D

# Activation functions mapping
act_func_map = {
    'Tanh': nn.Tanh,
    'Sigmoid': nn.Sigmoid,
    'ReLU': nn.ReLU,
    'GELU': nn.GELU
}

# -------------------- USEFUL FUNCTIONS --------------------

def analytic_solution(x, t, alpha=1.0):
    """
    Exact solution for Heat Eq: u_t = alpha * u_xx
    IC: u(x,0) = sin(pi*x)
    BC: u(0,t) = 0, u(1,t) = 0
    Result: u(x,t) = e^(-alpha * pi^2 * t) * sin(pi*x)
    """
    return np.exp(-alpha * (np.pi**2) * t) * np.sin(np.pi * x)

def generate_validation_grid(N=2000, alpha=1.0):
    """Generates a dense grid to test the 'Clean' error against analytic solution."""
    x = np.linspace(0, 1, int(np.sqrt(N)))
    t = np.linspace(0, 1, int(np.sqrt(N)))
    X, T = np.meshgrid(x, t)
    X_flat = X.flatten().reshape(-1, 1)
    T_flat = T.flatten().reshape(-1, 1)
    
    # Input for model
    X_val = np.hstack((X_flat, T_flat))
    
    # Ground truth
    u_true = analytic_solution(X_flat, T_flat, alpha)
    return X_val, u_true

# -------------------- CUSTOM TRAINING WITH BATCHES & LAST N --------------------
def fit_pinn_with_tracking(model, X_f, X_b, u_b, epochs, batches, lr, last_n, X_val, u_val_clean):
    """
    This duplicates the logic of your PINN.fit but adds the Last N tracking.
    It respects batches and optimizer state.
    """
    model.train()
    
    # Prepare Data
    X_f_t = torch.as_tensor(X_f, dtype=torch.float32, device=model.device)
    has_bc = (X_b is not None and u_b is not None)
    
    if has_bc:
        X_b_t = torch.as_tensor(X_b, dtype=torch.float32, device=model.device)
        u_b_t = torch.as_tensor(u_b, dtype=torch.float32, device=model.device).view(-1, 1)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    
    n_f = X_f_t.size(0)
    batch_size = max(1, n_f // batches)
    
    mse_history_last_n = []
    
    # Training Loop
    # We use a simple progress bar or silent loop to avoid cluttering output during analysis
    for e in range(epochs):
        # Shuffle Collocation Points
        perm = torch.randperm(n_f, device=model.device)
        X_f_shuffled = X_f_t[perm]
        
        for i in range(0, n_f, batch_size):
            X_batch = X_f_shuffled[i : i + batch_size]
            X_batch.requires_grad_(True)
            
            optimizer.zero_grad()
            
            # 1. PDE Loss (Using the helper from your PINN class)
            residual = model._default_pde_func(X_batch)
            loss_pde = loss_fn(residual, torch.zeros_like(residual))
            loss = loss_pde
            
            # 2. BC Loss (Calculated every batch as per your original code)
            if has_bc:
                u_b_pred = model.forward(X_b_t)
                loss_bc = loss_fn(u_b_pred, u_b_t)
                loss += loss_bc # Weight is 1.0 here
            
            loss.backward()
            optimizer.step()
        
        # --- TRACKING LOGIC (LAST N) ---
        # Only calculate the expensive clean error if we are in the last N epochs
        if e >= (epochs - last_n):
            model.eval()
            with torch.no_grad():
                u_pred = model.predict(X_val)
                # Calculate Clean MSE vs Analytic Solution
                mse_clean = np.mean((u_pred - u_val_clean)**2)
                mse_history_last_n.append(mse_clean)
            model.train()

    # Return the average of the collected metrics
    if not mse_history_last_n:
        return np.nan
    return np.mean(mse_history_last_n)


# -------------------- RUN AND FOLDER MANAGEMENT --------------------
def newest_run_dir(base_dir="Models_Heat"):
    """Find last run directory."""
    if not os.path.exists(base_dir): return None
    runs = sorted([d for d in os.listdir(base_dir) if d.startswith("run_")])
    return runs[-1] if runs else None

def start_new_run(base_dir="Models_Heat", output_dir="Output_Complexity_Heat"):
    """Create a new run directory."""
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"run_{current_time}"
    os.makedirs(os.path.join(base_dir, run_dir), exist_ok=True)
    os.makedirs(os.path.join(output_dir, run_dir), exist_ok=True)
    return run_dir

def has_incomplete_work(run_dir, output_dir="Output_Complexity_Heat", activation_funcs=None):
    """Check if there are incomplete temp files with NaN."""
    if activation_funcs is None:
        return False
    for act in activation_funcs:
        # We only care about the clean error file for the heat equation
        temp_path = os.path.join(output_dir, run_dir, f"temp_heat_clean_{act}.csv")
        if os.path.exists(temp_path):
            df = pd.read_csv(temp_path, index_col='hidden_layers')
            if np.isnan(df.values).any():
                return True
    return False

# -------------------- MAIN SCRIPT --------------------
# Fixed and configurable parameters
SEED = int(os.environ.get("SEED", 314))
np.random.seed(SEED)
torch.manual_seed(SEED)

# Physics Params
ALPHA = 0.2
N_COLLOCATION = 2000
N_BOUNDARY = 500
NOISE_BC = 0.03  # Complexity factor: Noisy Boundary

# Training settings
epochs = 3000
batches = 10     
lr = 0.005
activation_names = ['Tanh', 'ReLU', 'GELU'] # Add others if needed
n_hidden_list = [1, 2, 3, 4, 5,6,7] 
n_perceptrons_list = [10, 20, 35, 50, 70]
LAST_N = 30     # <--- LAST N PARAMETER

# Base folders
BASE_DIR = os.path.join("output", "complexity", "models")
OUTPUT_DIR = os.path.join("output", "complexity", "results")
os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Decide if keep going or new run
last_run = newest_run_dir(BASE_DIR)
if last_run and has_incomplete_work(last_run, OUTPUT_DIR, activation_names):
    run_dir = last_run
    is_continuing = True
    print(f"Continuing existing run: {run_dir}")
else:
    run_dir = start_new_run(BASE_DIR, OUTPUT_DIR)
    is_continuing = False
    print(f"Starting new run: {run_dir}")

# Path config
config_path = os.path.join(BASE_DIR, run_dir, "config.json")

# Load or create config
if is_continuing and os.path.exists(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
    SEED = int(config['SEED'])
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    epochs = int(config['epochs'])
    batches = int(config['batches'])
    lr = float(config['lr'])
    activation_names = config['activation_names']
    n_hidden_list = list(config['n_hidden_list'])
    n_perceptrons_list = list(config['n_perceptrons_list'])
    NOISE_BC = float(config['NOISE_BC'])
    if 'LAST_N' in config:
        LAST_N = int(config['LAST_N'])
else:
    config = {
        'SEED': SEED,
        'epochs': epochs,
        'batches': batches,
        'lr': lr,
        'activation_names': activation_names,
        'n_hidden_list': n_hidden_list,
        'n_perceptrons_list': n_perceptrons_list,
        'NOISE_BC': NOISE_BC,
        'LAST_N': LAST_N
    }
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)

# Generate Validation Data (Clean/Analytic)
X_val, u_val_clean = generate_validation_grid(N=2000, alpha=ALPHA)

# -------------------- LOOP ON ACTIVATION --------------------
for act_name in activation_names:
    act_class = act_func_map[act_name]
    
    # Path for clean error (we mainly care about this for complexity analysis of PINNs)
    csv_clean = f"val_loss_data_clean_{act_name}.csv"
    csv_path_clean = os.path.join(OUTPUT_DIR, run_dir, csv_clean)
    temp_heat_path_clean = os.path.join(OUTPUT_DIR, run_dir, f"temp_heat_clean_{act_name}.csv")

    # Skip if already completed
    if os.path.exists(csv_path_clean):
        print(f"[{act_name}] already completed. Skipping.")
        continue

    # Load or create temporary heatmaps
    if os.path.exists(temp_heat_path_clean):
        df_temp_clean = pd.read_csv(temp_heat_path_clean, index_col='hidden_layers')
        heat_clean = df_temp_clean.values
    else:
        heat_clean = np.full((len(n_hidden_list), len(n_perceptrons_list)), np.nan, dtype=float)

    interrupted = False
    try:
        for i_h, n_hidden in enumerate(n_hidden_list):
            for j_w, width in enumerate(n_perceptrons_list):
                
                # Skip if already calculated
                if not np.isnan(heat_clean[i_h, j_w]):
                    continue
                
                print(f"[{act_name}] Depth: {n_hidden} Width: {width} | Avg Last {LAST_N}")

                # 1. Instantiate Heat1D Model
                model = Heat1D(
                    alpha=ALPHA,
                    hidden_width=width,
                    hidden_depth=n_hidden,
                    seed=SEED
                )

                # 2. Hot-swap Activation (Because Heat1D defaults to Tanh)
                new_layers = []
                for layer in model.net:
                    if isinstance(layer, nn.Linear):
                        new_layers.append(layer)
                    else:
                        new_layers.append(act_class())
                # Ensure output is identity
                if not isinstance(new_layers[-1], nn.Identity):
                    new_layers[-1] = nn.Identity()
                model.net = nn.Sequential(*new_layers)
                model.to(model.device)

                # 3. Generate Data (Collocation + Noisy Boundary)
                X_f = model.sample_interior(N_COLLOCATION)
                
                # Boundary Functions
                def ic_func(x): return np.sin(np.pi * x)
                def bc_func(t): return np.zeros_like(t)
                
                X_b, u_b = model.sample_boundary(N_BOUNDARY // 2, bc_func, bc_func)
                X_ic, u_ic = model.sample_initial(N_BOUNDARY // 2, ic_func)
                
                X_bc_total = np.vstack([X_b, X_ic])
                u_bc_total = np.vstack([u_b, u_ic])
                
                # Add Noise (Complexity part)
                u_bc_total += np.random.normal(0, NOISE_BC, u_bc_total.shape)

                # 4. Train using Custom Loop (replicating fit logic + LAST N tracking)
                avg_clean_error = fit_pinn_with_tracking(
                    model=model,
                    X_f=X_f,
                    X_b=X_bc_total,
                    u_b=u_bc_total,
                    epochs=epochs,
                    batches=batches,
                    lr=lr,
                    last_n=LAST_N,
                    X_val=X_val,
                    u_val_clean=u_val_clean
                )
                
                # Store Result
                heat_clean[i_h, j_w] = avg_clean_error

                # Save temp heatmap
                df_temp_clean = pd.DataFrame(heat_clean, index=n_hidden_list, columns=n_perceptrons_list)
                df_temp_clean.index.name = 'hidden_layers'
                df_temp_clean.columns.name = 'neurons_per_layer'
                df_temp_clean.to_csv(temp_heat_path_clean)
                
    except KeyboardInterrupt:
        print("\nInterrupted by user. Pausing.")
        interrupted = True
    
    # If not interrupted, finalizes
    if not interrupted:
        if not os.path.exists(csv_path_clean):
            df_clean = pd.DataFrame(heat_clean, index=n_hidden_list, columns=n_perceptrons_list)
            df_clean.index.name = 'hidden_layers'
            df_clean.columns.name = 'neurons_per_layer'
            df_clean.to_csv(csv_path_clean)
            
            if os.path.exists(temp_heat_path_clean):
                os.remove(temp_heat_path_clean)
            
            # Plot clean
            plt.figure(figsize=(10, 5))
            # Log scale because PINN errors vary by orders of magnitude
            im = plt.imshow(np.log10(heat_clean), aspect="auto", origin="upper", interpolation="nearest")
            plt.colorbar(im, label=f"Log10(MSE vs Analytic) - Avg Last {LAST_N}")
            plt.title(f"Heat Eq Complexity — {act_name} (Noise={NOISE_BC})")
            plt.xlabel("Neurons per hidden layer")
            plt.ylabel("Number of hidden layers")
            plt.xticks(ticks=np.arange(len(n_perceptrons_list)), labels=n_perceptrons_list, rotation=45)
            plt.yticks(ticks=np.arange(len(n_hidden_list)), labels=n_hidden_list)
            plt.tight_layout()
            plot_filename_clean = f"val_loss_heatmap_clean_{act_name}.png"
            plt.savefig(os.path.join(OUTPUT_DIR, run_dir, plot_filename_clean))
            plt.close()
    else:
        break

print("Done or paused. Resume will automatically continue from first missing cell.")