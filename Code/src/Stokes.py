import torch
import torch.nn as nn
import numpy as np
# Adjust import to match your filename (e.g., from PINN import PINN)
from PINN import PINN 

class NavierStokes2D(PINN):
    """
    2D Incompressible Navier-Stokes PINN.
    
    Inputs:  [x, y, t]
    Outputs: [u, v, p]
    """
    def __init__(self, nu=0.01, hidden_width=64, hidden_depth=6, seed=None):
        # 3 inputs (x,y,t) -> 3 outputs (u,v,p)
        dims = [3] + [hidden_width] * hidden_depth + [3]
        
        super().__init__(
            dimensions=tuple(dims),
            hidden_func=nn.Tanh(),
            output_func=nn.Identity(),
            seed=seed,
            equation=None, # We define a custom pde_func below
            derivative_spec=None # We handle derivatives manually
        )
        self.nu = nu # Kinematic viscosity

    def pde_residual(self, X, model):
        """
        Custom PDE function to handle the coupled system.
        Returns a concatenated residual of shape (N, 3).
        """
        # 1. Forward pass
        # Output shape (N, 3) -> split into u, v, p
        y_pred = model.forward(X)
        u = y_pred[:, 0:1]
        v = y_pred[:, 1:2]
        p = y_pred[:, 2:3]

        # 2. Compute first derivatives (gradients)
        # We need du/dx, du/dy, du/dt, etc.
        # grad_outputs must be ones of shape (N, 1)
        ones = torch.ones_like(u)
        
        # Gradients of u
        grads_u = torch.autograd.grad(u, X, grad_outputs=ones, create_graph=True)[0]
        u_x = grads_u[:, 0:1]
        u_y = grads_u[:, 1:2]
        u_t = grads_u[:, 2:3]

        # Gradients of v
        grads_v = torch.autograd.grad(v, X, grad_outputs=ones, create_graph=True)[0]
        v_x = grads_v[:, 0:1]
        v_y = grads_v[:, 1:2]
        v_t = grads_v[:, 2:3]

        # Gradients of p (only spatial needed)
        grads_p = torch.autograd.grad(p, X, grad_outputs=ones, create_graph=True)[0]
        p_x = grads_p[:, 0:1]
        p_y = grads_p[:, 1:2]

        # 3. Compute second derivatives (Laplacian)
        # u_xx
        u_xx = torch.autograd.grad(u_x, X, grad_outputs=ones, create_graph=True)[0][:, 0:1]
        # u_yy
        u_yy = torch.autograd.grad(u_y, X, grad_outputs=ones, create_graph=True)[0][:, 1:2]
        
        # v_xx
        v_xx = torch.autograd.grad(v_x, X, grad_outputs=ones, create_graph=True)[0][:, 0:1]
        # v_yy
        v_yy = torch.autograd.grad(v_y, X, grad_outputs=ones, create_graph=True)[0][:, 1:2]

        # 4. Formulate Physics Residuals
        
        # Continuity: u_x + v_y = 0
        res_continuity = u_x + v_y
        
        # Navier-Stokes X
        # u_t + u*u_x + v*u_y = -p_x + nu*(u_xx + u_yy)
        res_ns_x = u_t + (u * u_x) + (v * u_y) + p_x - self.nu * (u_xx + u_yy)
        
        # Navier-Stokes Y
        # v_t + u*v_x + v*v_y = -p_y + nu*(v_xx + v_yy)
        res_ns_y = v_t + (u * v_x) + (v * v_y) + p_y - self.nu * (v_xx + v_yy)

        # Concatenate residuals to minimize all 3 simultaneously
        # Shape: (N, 3)
        return torch.cat([res_continuity, res_ns_x, res_ns_y], dim=1)

    def predict_velocity(self, X_grid):
        """Helper to return u, v as numpy arrays"""
        self.eval()
        with torch.no_grad():
            X_t = torch.as_tensor(X_grid, dtype=torch.float32, device=self.device)
            out = self.forward(X_t)
            u = out[:, 0].cpu().numpy()
            v = out[:, 1].cpu().numpy()
            p = out[:, 2].cpu().numpy()
        return u, v, p