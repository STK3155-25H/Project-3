# ===========================================================
# pinn_solver_tf.py
# Fully object-oriented, flexible PINN solver for 1D heat equation
# Allows changing BCs and optional initial condition function
# ===========================================================

import numpy as np
import tensorflow as tf
from tqdm import tqdm

# ------------------------------------------------------------------
# Fully Object-Oriented PINN Class with configurable architecture
# ------------------------------------------------------------------
class HeatPINN:
    def __init__(self, T=0.5, bc_left=0.0, bc_right=0.0,
                 layers=[2,50,50,50,1], activation='tanh', ic_func=None):
        """
        Initialize PINN solver.

        Parameters
        ----------
        T : float
            Final simulation time.
        bc_left, bc_right : float
            Dirichlet boundary values at x=0 and x=1.
        layers : list of int
            Neural network layers including input and output dimensions.
        activation : str
            Activation function for hidden layers (e.g., 'tanh', 'relu').
        ic_func : callable, optional
            Function ic_func(x) defining the initial condition.
            If None, defaults to sin(pi*x) plus linear shift to match BCs.
        """
        self.T = T
        self.bc_left = bc_left
        self.bc_right = bc_right
        self.activation = activation
        self.ic_func = ic_func

        # Build the network
        self.model = self._build_model(layers, activation)

    # ---------------------------
    # Network construction
    # ---------------------------
    def _build_model(self, layers, activation):
        model = tf.keras.Sequential()
        for width in layers[1:-1]:
            model.add(tf.keras.layers.Dense(width, activation=activation))
        model.add(tf.keras.layers.Dense(layers[-1], activation=None))
        return model

    # ---------------------------
    # Input scaling function
    # ---------------------------
    def _scale_inputs(self, X):
        x = X[:,0:1]
        t = X[:,1:2]
        x_scaled = 2.0*x - 1.0
        t_scaled = 2.0*t/self.T - 1.0
        return tf.concat([x_scaled, t_scaled], axis=1)

    # ---------------------------
    # Sampling functions
    # ---------------------------
    def _sample_interior(self, n):
        x = np.random.rand(n,1)
        t = np.random.rand(n,1) * self.T
        X = np.hstack([x,t])
        return tf.convert_to_tensor(X, dtype=tf.float32)

    def _sample_boundary(self, n):
        t = np.random.rand(n,1) * self.T
        X_left = tf.convert_to_tensor(np.hstack([np.zeros((n,1)), t]), dtype=tf.float32)
        X_right = tf.convert_to_tensor(np.hstack([np.ones((n,1)), t]), dtype=tf.float32)
        u_left = tf.convert_to_tensor(self.bc_left*np.ones((n,1)), dtype=tf.float32)
        u_right = tf.convert_to_tensor(self.bc_right*np.ones((n,1)), dtype=tf.float32)
        return X_left, X_right, u_left, u_right

    def _sample_initial(self, n):
        x = np.random.rand(n,1)
        t = np.zeros_like(x)
        X_init = tf.convert_to_tensor(np.hstack([x,t]), dtype=tf.float32)
        if self.ic_func is None:
            # Default: sin(pi*x) + linear shift to match BCs
            u_init = tf.convert_to_tensor(np.sin(np.pi*x) + self.bc_left + (self.bc_right-self.bc_left)*x, dtype=tf.float32)
        else:
            u_init = tf.convert_to_tensor(self.ic_func(x), dtype=tf.float32)
        return X_init, u_init

    # ---------------------------
    # PDE residual computation
    # ---------------------------
    def _pde_residual(self, X):
        X_scaled = self._scale_inputs(X)
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch(X_scaled)
            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch(X_scaled)
                u = self.model(X_scaled)
            u_x = tape1.gradient(u, X_scaled)[:,0:1]
        u_xx = tape2.gradient(u_x, X_scaled)[:,0:1]
        u_t = tape1.gradient(u, X_scaled)[:,1:2]
        return u_t - u_xx

    # ---------------------------
    # Training function with tqdm progress bar
    # ---------------------------
    def train(self, n_epochs=5000, n_interior=1000, n_bc=200, n_ic=200, lr=1e-3, verbose=True):
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        iterator = tqdm(range(n_epochs), desc="Training PINN", ncols=100)

        for epoch in iterator:
            with tf.GradientTape() as tape:
                # Interior PDE loss
                X_interior = self._sample_interior(n_interior)
                f = self._pde_residual(X_interior)
                loss_pde = tf.reduce_mean(tf.square(f))

                # Boundary loss
                X_left, X_right, u_left, u_right = self._sample_boundary(n_bc)
                loss_bc = tf.reduce_mean(tf.square(self.model(self._scale_inputs(X_left))-u_left)) + \
                          tf.reduce_mean(tf.square(self.model(self._scale_inputs(X_right))-u_right))

                # Initial condition loss
                X_init, u_init = self._sample_initial(n_ic)
                loss_ic = tf.reduce_mean(tf.square(self.model(self._scale_inputs(X_init))-u_init))

                # Total loss
                loss = loss_pde + loss_bc + loss_ic

            grads = tape.gradient(loss, self.model.trainable_variables)
            optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

            if verbose:
                iterator.set_postfix({"loss": f"{loss.numpy():.3e}"})

    # ---------------------------
    # Prediction function
    # ---------------------------
    def predict(self, x, t):
        X = np.array([[xi,ti] for ti in t for xi in x], dtype=np.float32)
        X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
        X_scaled = self._scale_inputs(X_tensor)
        u_pred = self.model(X_scaled).numpy()
        return u_pred.reshape(len(t), len(x))
