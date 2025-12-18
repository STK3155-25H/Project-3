# Project 3: Solving the Diffusion Equation Using Numerical Methods and Neural Networks

## Overview

This repository contains the implementation and report for Project 3 in the course FYS-STK3155 (Applied Data Analysis and Machine Learning) at the University of Oslo (UiO), Autumn 2025. The project focuses on solving the one-dimensional diffusion equation using a traditional explicit finite difference scheme and modern machine learning techniques, specifically neural networks (such as Physics-Informed Neural Networks or similar approaches).

The diffusion equation models phenomena like heat transfer or particle diffusion. We compare the accuracy, efficiency, and limitations of classical numerical methods against neural network-based solvers.

## Contributors

- Francesco Giuseppe Minisini
- Stan Daniels
- Teresa Ghirlandi

## Repository Structure

- **`Code/`**: Directory containing Python code, including scripts and Jupyter notebooks for implementing the explicit scheme, neural network models, data generation, and visualizations.
- **`Report/`**: Directory with LaTeX source files for the project report, including figures, bibliography, and the compiled PDF (if available).
- **`.gitignore`**: Git ignore file to exclude unnecessary files (e.g., temporary files, virtual environments).
- **`requirements.txt`**: List of Python dependencies required to run the code.

## Installation

To set up the environment and run the code:

1. Clone the repository:
   ```
   git clone https://github.com/STK3155-25H/Project-3.git
   cd Project-3
   ```

2. Create a virtual environment (optional but recommended):
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

The project primarily uses Python libraries such as NumPy, SciPy, Matplotlib for numerical computations and visualizations, and potentially PyTorch or TensorFlow for neural networks (depending on the specific implementation).

## Usage

1. Navigate to the `Code/` directory.
2. Open and run the Jupyter notebooks (e.g., via `jupyter notebook`) or execute Python scripts directly.
   - Example: Run the explicit scheme simulation.
   - Train and evaluate the neural network model on the diffusion equation.
3. For the report, navigate to `Report/` and compile the LaTeX file (e.g., `pdflatex report.tex`) to generate the PDF.

Results include comparisons of solutions from both methods, error analysis, and discussions on hyperparameters.

## Project Objectives

- Implement an explicit finite difference method for the 1D diffusion equation.
- Develop a neural network to approximate the solution, possibly using loss functions that incorporate the PDE residuals.
- Analyze stability, accuracy, and computational cost.
- Visualize results and discuss findings in the report.

## References

- Course materials from FYS-STK3155, University of Oslo.
- Project description: [Project 3 on Machine Learning](https://compphysics.github.io/MachineLearning/doc/Projects/2023/Project3/html/Project3.html) (adapted for 2025).
- Relevant literature on PINNs (Physics-Informed Neural Networks) and numerical PDE solvers.

For any questions, contact the contributors via UiO email.

--- 

This project was submitted on December 18, 2025, meeting the course deadline.
