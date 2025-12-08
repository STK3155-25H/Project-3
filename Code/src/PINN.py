import math
import sys
import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from typing import Callable, Optional, Tuple, Dict, List, Union
from src import FFNN
from tqdm import tqdm
# ------------------------------------------------------------------
# 2. Optimized PINN (Overriding fit method correctly)
# ------------------------------------------------------------------
class PINN(FFNN):
    def __init__(
        self,
        dimensions,
        hidden_func: Union[Callable, nn.Module] = nn.Tanh(),
        output_func: Union[Callable, nn.Module] = nn.Identity(),
        seed=None,
        equation=None,
        derivative_spec=None,
    ):
        super().__init__(
            dimensions, hidden_func, output_func, 
            cost_func=nn.MSELoss(), seed=seed, classification=False
        )
        self.equation = equation
        self.derivative_spec = derivative_spec or []

    def _compute_derivatives(self, X, u, derivative_spec):
        if not derivative_spec: return {}
        derivs = {}
        grad_outputs = torch.ones_like(u) 

        for (dim_idx, order) in derivative_spec:
            current = u
            for _ in range(order):
                grads = torch.autograd.grad(
                    current, X, 
                    grad_outputs=grad_outputs, 
                    create_graph=True, 
                    retain_graph=True
                )[0]
                current = grads[:, dim_idx : dim_idx + 1]
                grad_outputs = torch.ones_like(current)
            derivs[(dim_idx, order)] = current
        return derivs

    def _default_pde_func(self, X):
        u = self.forward(X)
        derivs = self._compute_derivatives(X, u, self.derivative_spec)
        residual = self.equation(X, u, derivs)
        return residual if residual.dim() > 1 else residual.view(-1, 1)

    def fit(self, X_f, pde_func=None, X_b=None, u_b=None, bc_weight=1.0,
            optimizer_cls=torch.optim.Adam, optimizer_params=None,
            epochs=10000, batches=1, use_amp=False):
        
        self.train()
        X_f_t = torch.as_tensor(X_f, dtype=torch.float32, device=self.device)
        has_bc = (X_b is not None and u_b is not None)
        
        if has_bc:
            X_b_t = torch.as_tensor(X_b, dtype=torch.float32, device=self.device)
            
            # --- FIX FOR 2D/3D OUTPUTS (Navier Stokes) ---
            # Do NOT indiscriminately flatten to (-1, 1). 
            # Only flatten if input was 1D (scalar targets).
            u_b_t = torch.as_tensor(u_b, dtype=torch.float32, device=self.device)
            if u_b_t.ndim == 1:
                u_b_t = u_b_t.view(-1, 1)
            # If u_b_t is already (N, 3), we leave it alone.
            # ----------------------------------------------

        _pde_func = pde_func if pde_func else (lambda x, m: m._default_pde_func(x))
        
        if optimizer_params is None: optimizer_params = {"lr": 1e-3}
        optimizer = optimizer_cls(self.parameters(), **optimizer_params)
        
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp and self.device.type == 'cuda')

        n_f = X_f_t.size(0)
        batch_size = max(1, n_f // batches)
        mse = nn.MSELoss()
        zeros = None 

        print(f"PINN Training | BC Weight: {bc_weight} | Batch: {batch_size} | AMP: {use_amp}")

        from tqdm import tqdm
        pbar = tqdm(range(epochs), desc="Solving PDE", unit="ep")

        for e in pbar:
            perm = torch.randperm(n_f, device=self.device)
            X_f_shuffled = X_f_t[perm]
            epoch_loss = 0.0

            for i in range(0, n_f, batch_size):
                X_batch = X_f_shuffled[i : i + batch_size]
                X_batch.requires_grad_(True)

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast('cuda', enabled=use_amp and self.device.type == 'cuda'):
                    residual = _pde_func(X_batch, self)
                    
                    if zeros is None or zeros.shape != residual.shape:
                        zeros = torch.zeros_like(residual)
                    
                    pde_loss = mse(residual, zeros)
                    loss = pde_loss
                    if has_bc:
                        u_b_pred = self.forward(X_b_t)
                        # Now shapes should match: (N_b, 3) vs (N_b, 3)
                        bc_loss = mse(u_b_pred, u_b_t)
                        loss += bc_weight * bc_loss

                scaler.scale(loss).backward()
                
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                
                scaler.step(optimizer)
                scaler.update()
                
                epoch_loss += loss.item()

            if e % 10 == 0:
                pbar.set_postfix({"Loss": f"{epoch_loss/batches:.5f}"})

        return {}