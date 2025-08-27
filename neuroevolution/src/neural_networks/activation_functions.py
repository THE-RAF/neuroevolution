"""
Activation functions for neural networks.
"""
import numpy as np
from typing import Callable, Dict, List

def relu(x: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit activation."""
    return np.maximum(0, x)

def tanh(x: np.ndarray) -> np.ndarray:
    """Hyperbolic tangent activation."""
    return np.tanh(x)

def sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoid activation."""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip to prevent overflow

def bounded_relu(x: np.ndarray) -> np.ndarray:
    """ReLU bounded between -1 and 1."""
    return np.minimum(1, np.maximum(-1, x))

def linear(x: np.ndarray) -> np.ndarray:
    """Linear activation function (identity function)."""
    return x

# Registry for string-based activation function lookup
ACTIVATION_FUNCTIONS: Dict[str, Callable] = {
    'relu': relu,
    'tanh': tanh,
    'sigmoid': sigmoid,
    'bounded_relu': bounded_relu,
    'linear': linear,
}

def get_activation_function(name: str) -> Callable:
    """
    Get activation function by string name.
    
    Args:
        name: Name of the activation function
        
    Returns:
        Activation function
        
    Raises:
        ValueError: If activation function name is not recognized
    """
    if name not in ACTIVATION_FUNCTIONS:
        available = list(ACTIVATION_FUNCTIONS.keys())
        raise ValueError(f"Unknown activation function '{name}'. Available: {available}")
    
    return ACTIVATION_FUNCTIONS[name]

def list_activation_functions() -> List[str]:
    """Return list of available activation function names."""
    return list(ACTIVATION_FUNCTIONS.keys())
