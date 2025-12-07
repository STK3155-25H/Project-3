import math
import sys
import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from typing import Callable, Optional, Tuple, Dict, List, Union
from tqdm import tqdm

# ------------------------------------------------------------------
# 1. Optimized Feed Forward Neural Network
# ------------------------------------------------------------------
class FFNN(nn.Module):
    """
    Highly optimized Feed Forward Neural Network using native PyTorch layers.
    """

    def __init__(
        self,
        dimensions: Tuple[int, ...],
        hidden_func: Union[Callable, nn.Module] = nn.Sigmoid(),
        output_func: Union[Callable, nn.Module] = nn.Identity(),
        cost_func: Callable = nn.MSELoss(),
        seed: Optional[int] = None,
        initial_weights: Optional[List[np.ndarray]] = None,
        classification: bool = False,
    ):
        super().__init__()
        
        self.dimensions = dimensions
        self.classification = classification
        self.cost_func = cost_func

        # Seeding
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Build network using nn.Sequential for C++ speed optimization
        layers = []
        
        # Ensure activations are nn.Modules
        if not isinstance(hidden_func, nn.Module):
            class FuncWrapper(nn.Module):
                def __init__(self, fn): super().__init__(); self.fn = fn
                def forward(self, x): return self.fn(x)
            self.hidden_module = FuncWrapper(hidden_func)
        else:
            self.hidden_module = hidden_func

        if not isinstance(output_func, nn.Module):
             class FuncWrapper(nn.Module):
                def __init__(self, fn): super().__init__(); self.fn = fn
                def forward(self, x): return self.fn(x)
             self.output_module = FuncWrapper(output_func)
        else:
            self.output_module = output_func

        # Construct Layers
        for i in range(len(dimensions) - 1):
            in_dim = dimensions[i]
            out_dim = dimensions[i + 1]
            
            # Linear layer handles bias internally
            layer = nn.Linear(in_dim, out_dim, bias=True)
            layers.append(layer)
            
            # Apply activation (except last layer)
            if i < len(dimensions) - 2:
                layers.append(self.hidden_module)
        
        # Add output activation
        layers.append(self.output_module)
        
        self.net = nn.Sequential(*layers)
        self.to(self.device)

        # Initialize weights
        if initial_weights is not None:
            self._set_weights_from_np(initial_weights)
        else:
            self._init_custom_weights(seed)

    def _init_custom_weights(self, seed):
        if seed is not None:
            torch.manual_seed(seed)
            
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=1.0)
                nn.init.normal_(layer.bias, mean=0.0, std=0.01)

    def _set_weights_from_np(self, weights: List[np.ndarray]):
        linear_layers = [m for m in self.net if isinstance(m, nn.Linear)]
        if len(weights) != len(linear_layers):
            raise ValueError(f"Provided {len(weights)} matrices, model has {len(linear_layers)} layers.")
        with torch.no_grad():
            for layer, w_np in zip(linear_layers, weights):
                w_tensor = torch.tensor(w_np[1:, :].T, dtype=torch.float32, device=self.device)
                b_tensor = torch.tensor(w_np[0, :], dtype=torch.float32, device=self.device)
                layer.weight.copy_(w_tensor)
                layer.bias.copy_(b_tensor)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5):
        self.eval()
        with torch.no_grad():
            X_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
            out = self.forward(X_t)
            
        if self.classification:
            y = out.cpu().numpy()
            if y.shape[1] == 1: return (y > threshold).astype(int).ravel()
            return np.argmax(y, axis=1)
        return out.cpu().numpy()

    # ------------------------------------------------------------------
    # Optimized FFNN Training Loop (Fixed NaNs and Warnings)
    # ------------------------------------------------------------------
    def fit(self, X, t, optimizer_cls=torch.optim.Adam, optimizer_params=None, 
            batches=1, epochs=100, lam_l1=0.0, lam_l2=0.0, 
            X_val=None, t_val=None, use_amp=False):
        
        self.train()
        X_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        t_t = torch.as_tensor(t, dtype=torch.float32, device=self.device)
        
        val_set = (X_val is not None and t_val is not None)
        if val_set:
            X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=self.device)
            t_val_t = torch.as_tensor(t_val, dtype=torch.float32, device=self.device)

        if optimizer_params is None: optimizer_params = {"lr": 1e-2}
        if lam_l2 > 0: optimizer_params['weight_decay'] = lam_l2
            
        optimizer = optimizer_cls(self.parameters(), **optimizer_params)
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp and self.device.type == 'cuda')

        n_samples = X_t.size(0)
        batch_size = max(1, n_samples // batches)
        
        scores = { "train_errors": np.zeros(epochs), "val_errors": np.zeros(epochs) if val_set else None }

        print(f"┌── FFNN Training ───────────────────────────────────────┐")
        print(f"│ Device: {str(self.device):<10} | AMP: {str(use_amp):<5} | Batches: {batches:<4} │")
        print(f"└────────────────────────────────────────────────────────┘")
        
        # Create progress bar
        pbar = tqdm(range(epochs), desc="Training", unit="ep", ncols=100)
        
        for e in pbar:
            indices = torch.randperm(n_samples, device=self.device)
            X_shuffled, t_shuffled = X_t[indices], t_t[indices]

            for i in range(0, n_samples, batch_size):
                X_batch = X_shuffled[i : i + batch_size]
                t_batch = t_shuffled[i : i + batch_size]

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast('cuda', enabled=use_amp and self.device.type == 'cuda'):
                    y_pred = self.forward(X_batch)
                    loss = self.cost_func(y_pred, t_batch)
                    if lam_l1 > 0:
                        l1_loss = sum(p.abs().sum() for p in self.parameters())
                        loss += lam_l1 * l1_loss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            # --- Logging ---
            # Evaluate periodically (or every epoch if fast enough)
            if e % 10 == 0 or e == epochs - 1:
                with torch.no_grad():
                    # Calculate Train Error
                    full_pred = self.forward(X_t)
                    train_err = self.cost_func(full_pred, t_t).item()
                    scores["train_errors"][e] = train_err
                    
                    # Log Dictionary
                    log_dict = {'Train': f"{train_err:.5f}"}

                    # Calculate Val Error
                    if val_set:
                        val_pred = self.forward(X_val_t)
                        val_err = self.cost_func(val_pred, t_val_t).item()
                        scores["val_errors"][e] = val_err
                        log_dict['Val'] = f"{val_err:.5f}"
                    
                    # Update progress bar description
                    pbar.set_postfix(log_dict)
            else:
                # Interpolate scores for gaps to avoid zeros if needed, 
                # or just carry forward previous logs.
                pass

        return scores