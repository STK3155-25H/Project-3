# my_package/__init__.py
from .FFNN import FFNN
from .PINN import PINN
from .Heat1D import Heat1D
from .Stokes import NavierStokes2D
from .Euler import EulerHeat1D

# # You can also optionally define __all__ to control wildcard imports (from my_package import *)
# __all__ = ["MyClass"]