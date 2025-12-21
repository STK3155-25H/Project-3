# Project 3: Solving the Diffusion Equation and Navier-Stokes

## Overview

This repository contains the implementation and report for Project 3 in the course FYS-STK3155 (Applied Data Analysis and Machine Learning) at the University of Oslo (UiO). The project focuses on solving the **1D Diffusion Equation** and the **2D Navier-Stokes Equation (Lid-Driven Cavity)** using Physics-Informed Neural Networks (PINNs) and comparing them with numerical methods like explicit finite difference schemes.

## Contributors

- Francesco Giuseppe Minisini
- Stan Daniels
- Teresa Ghirlandi

## Repository Structure

- **`Code/`**: Contains all source code and experiment scripts.
    - **`Code/src/`**: Core implementation of models (`Heat1D`, `NavierStokes2D`, `PINN`).
    - **`Code/bc_weight.py`**: Experiment analyzing the effect of boundary condition weights.
    - **`Code/complexity_analysis.py`**: Analysis of model complexity (depth/width) vs accuracy.
    - **`Code/pinn_vs_euler.py`**: Comparison between PINN and Euler explicit method.
    - **`Code/sampling_strategy.py`**: Study of different collocation point sampling strategies.
    - **`Code/test_stokes.py`**: Simulation of the 2D Lid-Driven Cavity flow.
- **`Report/`**: LaTeX source and compiled PDF of the project report.
- **`output/`**: (Generated) Directory where all experiment results, models, and plots are saved.
- **`Makefile`**: Automation script to run experiments.
- **`requirements.txt`**: Python dependencies.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/STK3155-25H/Project-3.git
   cd Project-3
   ```

2. Create a virtual environment (optional):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

You can run experiments using the provided `Makefile` from the **root directory**.

### Using Make
Run all experiments:
```bash
make all
```

Run specific experiments:
```bash
make bc_weight      # Run BC weight analysis
make complexity     # Run complexity analysis
make pinn_vs_euler  # Run PINN vs Euler comparison
make sampling       # Run sampling strategy analysis
make stokes         # Run Navier-Stokes simulation
```

Clean output directory:
```bash
make clean
```

### Manual Execution
If you don't have `make` installed, you can run the scripts directly using Python. The output will still be organized in the `output/` directory in the root.

```bash
python Code/bc_weight.py
python Code/complexity_analysis.py
python Code/pinn_vs_euler.py
# ... etc
```

## Experiments Description

- **`bc_weight.py`**: Investigates how changing the weight of the boundary condition term in the loss function affects convergence and accuracy.
- **`complexity_analysis.py`**: Grid search over neural network depth and width to analyze the trade-off between computational complexity and error.
- **`pinn_vs_euler.py`**: Direct comparison of the PINN solution against a standard Euler explicit finite difference solver for the Heat Equation.
- **`sampling_strategy.py`**: Tests different ratios of interior vs. boundary collocation points to find optimal sampling strategies.
- **`test_stokes.py`**: Solves the 2D Navier-Stokes equations for the Lid-Driven Cavity problem and generates a velocity magnitude animation.

## References

- Course materials from FYS-STK3155, University of Oslo.
- Project description: [Project 3 on Machine Learning](https://compphysics.github.io/MachineLearning/doc/Projects/2023/Project3/html/Project3.html) (adapted).

