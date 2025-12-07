import numpy as np
from torch import nn
from PINN import PINN
# ------------------------------------------------------------------
# 3. Heat1D Implementation (Wrapper)
# ------------------------------------------------------------------
class Heat1D(PINN):
    def __init__(self, alpha=1.0, L=1.0, T=1.0, hidden_width=50, hidden_depth=3, seed=None):
        dims = tuple([2] + [hidden_width] * hidden_depth + [1])
        
        def equation(X, u, d):
            # X[:, 0] is x, X[:, 1] is t
            u_t = d[(1, 1)]
            u_xx = d[(0, 2)]
            return u_t - alpha * u_xx

        super().__init__(
            dimensions=dims,
            hidden_func=nn.Tanh(), # Tanh is standard for PINNs
            output_func=nn.Identity(),
            seed=seed,
            equation=equation,
            derivative_spec=[(1, 1), (0, 2)]
        )
        self.L = L
        self.T = T

    def sample_interior(self, N_f):
        x = np.random.rand(N_f, 1) * self.L
        t = np.random.rand(N_f, 1) * self.T
        return np.hstack([x, t])

    def sample_initial(self, N_ic, u0_func):
        x = np.random.rand(N_ic, 1) * self.L
        t = np.zeros_like(x)
        X = np.hstack([x, t])
        u = u0_func(x).reshape(-1, 1)
        return X, u

    def sample_boundary(self, N_bc, g0_func, gL_func):
        t = np.random.rand(N_bc, 1) * self.T
        
        # x=0
        X0 = np.hstack([np.zeros_like(t), t])
        u0 = g0_func(t).reshape(-1, 1)
        
        # x=L
        XL = np.hstack([np.ones_like(t) * self.L, t])
        uL = gL_func(t).reshape(-1, 1)
        
        return np.vstack([X0, XL]), np.vstack([u0, uL])