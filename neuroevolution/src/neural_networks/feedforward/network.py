"""
Neural network implementation for neuroevolution.
"""
import numpy as np
from copy import deepcopy
from typing import List, Callable, Optional

class FeedForwardNetwork:
    """
    A feedforward neural network with configurable architecture and activation functions.
    
    Supports arbitrary network shapes and activation functions.
    Designed for neuroevolution - parameters can be set externally.
    
    Attributes:
        shape: List of layer sizes [input, hidden1, hidden2, ..., output]
        activation_function: Function applied to hidden layer outputs
        output_activation_function: Function applied to output layer
        weights: List of 2D arrays (matrices) connecting adjacent layers
        biases: List of 1D arrays (vectors) for each non-input layer
    
    Structure:
        weights[i] is a 2D array with shape (shape[i], shape[i+1])
        biases[i] is a 1D array with shape (shape[i+1],)
    
    Example for shape=[3, 5, 2]:
        weights[0]: (3, 5) matrix → 15 parameters
        weights[1]: (5, 2) matrix → 10 parameters  
        biases[0]: (5,) vector → 5 parameters
        biases[1]: (2,) vector → 2 parameters
        Total: 32 parameters
    """
    
    def __init__(self, 
                 shape: List[int], 
                 activation_function: Callable,
                 weights: Optional[List[np.ndarray]] = None,
                 biases: Optional[List[np.ndarray]] = None,
                 output_activation_function: Optional[Callable] = None):
        """
        Initialize neural network.
        
        Args:
            shape: List of layer sizes [input, hidden1, hidden2, ..., output]
            activation_function: Activation function to use for hidden layers
            weights: Optional pre-computed weights (if None, random initialization)
            biases: Optional pre-computed biases (if None, random initialization)
            output_activation_function: Optional activation function for output layer (if None, uses activation_function)
        """
        self.shape = shape
        self.activation_function = activation_function
        self.output_activation_function = output_activation_function if output_activation_function is not None else activation_function
        
        if weights is not None and biases is not None:
            self.weights = weights
            self.biases = biases
        else:
            # Random initialization with standard bounds
            self.weights = [
                np.random.uniform(-1, 1, size=(shape[i], shape[i + 1])) 
                for i in range(len(shape) - 1)
            ]
            self.biases = [
                np.random.uniform(-1, 1, size=shape[i]) 
                for i in range(1, len(shape))
            ]

    def feedforward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass through the network.
        
        Args:
            input_data: Input vector
            
        Returns:
            Output vector
        """
        output = deepcopy(input_data)
        
        # Process all layers except the last one
        for weights, biases in zip(self.weights[:-1], self.biases[:-1]):
            output = self.activation_function(output @ weights + biases)
        
        # Process the output layer with output-specific activation
        output = self.output_activation_function(output @ self.weights[-1] + self.biases[-1])
        
        return output
    
    def set_weights(self, weights: List[np.ndarray]) -> None:
        """Set network weights."""
        self.weights = weights

    def set_biases(self, biases: List[np.ndarray]) -> None:
        """Set network biases."""
        self.biases = biases
        
    def get_total_parameters(self) -> int:
        """Get total number of parameters (weights + biases)."""
        n_weights = sum(w.size for w in self.weights)
        n_biases = sum(b.size for b in self.biases)
        return n_weights + n_biases
