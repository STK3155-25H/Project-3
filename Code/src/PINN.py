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

    # ------------------------------------------------------------------
    # PINN Training Loop (Must be indented inside PINN class!)
    # ------------------------------------------------------------------
    def fit(self, X_f, pde_func=None, X_b=None, u_b=None, bc_weight=1.0,
            optimizer_cls=torch.optim.Adam, optimizer_params=None,
            epochs=10000, batches=1, use_amp=False):
        
        self.train()
        X_f_t = torch.as_tensor(X_f, dtype=torch.float32, device=self.device)
        has_bc = (X_b is not None and u_b is not None)
        if has_bc:
            X_b_t = torch.as_tensor(X_b, dtype=torch.float32, device=self.device)
            u_b_t = torch.as_tensor(u_b, dtype=torch.float32, device=self.device).view(-1, 1)

        _pde_func = pde_func if pde_func else (lambda x, m: m._default_pde_func(x))
        
        if optimizer_params is None: optimizer_params = {"lr": 1e-3}
        optimizer = optimizer_cls(self.parameters(), **optimizer_params)
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp and self.device.type == 'cuda')

        n_f = X_f_t.size(0)
        batch_size = max(1, n_f // batches)
        mse = nn.MSELoss()
        zeros = None 

        print(f"┌── PINN Training ───────────────────────────────────────┐")
        print(f"│ BC Weight: {bc_weight:<6} | Batch: {batch_size:<5} | AMP: {str(use_amp):<5}   │")
        print(f"└────────────────────────────────────────────────────────┘")

        # TQDM Progress Bar
        pbar = tqdm(range(epochs), desc="Solving PDE", unit="ep", ncols=120)

        for e in pbar:
            perm = torch.randperm(n_f, device=self.device)
            X_f_shuffled = X_f_t[perm]
            
            # Track running losses for this epoch
            running_pde_loss = 0.0
            running_bc_loss = 0.0
            running_total_loss = 0.0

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
                    
                    # BC Loss Calculation
                    batch_bc_loss = torch.tensor(0.0, device=self.device)
                    if has_bc:
                        u_b_pred = self.forward(X_b_t)
                        batch_bc_loss = mse(u_b_pred, u_b_t)
                        loss += bc_weight * batch_bc_loss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                
                # Accumulate for logging
                running_pde_loss += pde_loss.item()
                running_bc_loss += batch_bc_loss.item()
                running_total_loss += loss.item()

            # Update Progress Bar with current Epoch Averages
            # We normalize by the number of batches
            num_updates = max(1, batches) 
            
            logs = {
                "Loss": f"{running_total_loss/num_updates:.2e}",
                "PDE": f"{running_pde_loss/num_updates:.2e}"
            }
            if has_bc:
                logs["BC"] = f"{running_bc_loss/num_updates:.2e}"
                
            pbar.set_postfix(logs)
        
        return {}