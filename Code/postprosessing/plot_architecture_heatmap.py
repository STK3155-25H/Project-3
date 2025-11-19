# Code/postprocessing/plot_architecture_heatmap.py
# FINAL – PERFECT SQUARE CELLS, NO SQUASHING, WORKS EVERY TIME

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from Code.src.utils import create_directory

# ------------------------------------------------------------------
# Safe fonts + two-column size
# ------------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Times", "Computer Modern", "DejaVu Serif"],
    "font.size": 5,
    "axes.labelsize": 5,
    "axes.titlesize": 5,
    "xtick.labelsize": 5,
    "ytick.labelsize": 5,
    "figure.figsize": (2.2, 1.8),   # square-ish figure for square cells
})

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
csv_path = Path(__file__).resolve().parents[1] / "outputs" / "pinn_loss_heatmap.csv"
df = pd.read_csv(csv_path)

layers = np.sort(df['n_layers'].unique())
nodes  = np.sort(df['n_nodes'].unique())

Z = np.zeros((len(layers), len(nodes)))
for _, row in df.iterrows():
    i = np.where(layers == row['n_layers'])[0][0]
    j = np.where(nodes == row['n_nodes'])[0][0]
    Z[i, j] = row['loss']

# ------------------------------------------------------------------
# Plot – PERFECT SQUARE CELLS (the correct way)
# ------------------------------------------------------------------
fig, ax = plt.subplots()

im = ax.imshow(
    Z,
    cmap='viridis',
    norm=LogNorm(vmin=np.nanmin(Z[Z>0]), vmax=np.nanmax(Z)),
    origin='lower',
    interpolation='nearest',
    aspect='equal'                 # ← forces square cells
)

# Force perfect square cells by setting limits in data units
ax.set_xlim(-0.5, len(nodes) - 0.5)
ax.set_ylim(-0.5, len(layers) - 0.5)

ax.set_xlabel('Neurons per layer')
ax.set_ylabel('Hidden layers')
ax.set_title('PINN Final Loss')

# Ticks at the center of each cell
ax.set_xticks(np.arange(len(nodes)))
ax.set_xticklabels(nodes, rotation=45)
ax.set_yticks(np.arange(len(layers)))
ax.set_yticklabels(layers)

# Colorbar
cbar = fig.colorbar(im, ax=ax, pad=0.03, format='%.1e')
cbar.set_label('Loss', rotation=90, labelpad=8)

# ------------------------------------------------------------------
# Save – perfect for two-column LaTeX
# ------------------------------------------------------------------
figures_dir = Path(__file__).resolve().parent / "figures"
create_directory(figures_dir)

png_path = figures_dir / "pinn_loss_heatmap.png"
plt.tight_layout(pad=0.5)
plt.savefig(png_path, dpi=400, bbox_inches='tight', facecolor='white')
plt.close()

print("heatmap saved!")
print(f"   → {png_path}")