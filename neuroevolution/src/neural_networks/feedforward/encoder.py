"""
Utilities for converting between parameter vectors and neural network weights/biases.
"""
import numpy as np
from typing import List, Tuple

class FeedForwardParameterEncoder:
    """
    Converts between flat parameter vectors and feedforward neural network weights/biases.
    
    Main API:
    - encode_nn_parameters_to_vector(weights, biases) → parameter_vector
    - decode_vector_to_nn_parameters(parameter_vector) → (weights, biases)
    
    Parameter Vector Layout: [all_weights, all_biases]
    - Weights: layer0→layer1, layer1→layer2, ... (row-major flattened matrices)
    - Biases: layer1_biases, layer2_biases, ... (flattened vectors)
    
    Example for network [3, 5, 2]:
    - Weights: 3×5 matrix (15 params) + 5×2 matrix (10 params) = 25 weight params
    - Biases: 5 biases + 2 biases = 7 bias params  
    - Total: 32 parameters in vector
    """
    
    def __init__(self, network_shape: List[int]):
        """
        Initialize encoder for a specific feedforward network shape.
        
        Args:
            network_shape: List of layer sizes [input, hidden1, hidden2, ..., output]
        """
        self.network_shape = network_shape
        self._calculate_parameter_counts()
    
    def encode_nn_parameters_to_vector(self, weights: List[np.ndarray], biases: List[np.ndarray]) -> np.ndarray:
        """
        Convert structured weights and biases to flat parameter vector.
        
        Args:
            weights: List of weight matrices, one per layer
            biases: List of bias vectors, one per layer (excluding input)
            
        Returns:
            Flat parameter vector containing all network parameters
        """
        # Flatten all weights and biases
        flat_weights = np.concatenate([w.flatten() for w in weights])
        flat_biases = np.concatenate([b.flatten() for b in biases])
        
        # Combine: weights first, then biases
        return np.concatenate([flat_weights, flat_biases])
    
    def decode_vector_to_nn_parameters(self, parameter_vector: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Convert flat parameter vector to structured weights and biases.
        
        Args:
            parameter_vector: Flat vector containing all network parameters
            
        Returns:
            Tuple of (weights, biases)
        """
        if len(parameter_vector) != self.total_parameters:
            raise ValueError(f"Expected {self.total_parameters} parameters, got {len(parameter_vector)}")
        
        # Split vector into weight and bias portions
        weight_vector, bias_vector = self._split_parameter_vector(parameter_vector)
        
        # Reshape into structured format
        weights = self._reshape_weights(weight_vector)
        biases = self._reshape_biases(bias_vector)
        
        return weights, biases
    
    def _split_parameter_vector(self, parameter_vector: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split flat parameter vector into weight and bias portions.
        
        Args:
            parameter_vector: Complete flat parameter vector
            
        Returns:
            Tuple of (weight_vector, bias_vector)
        """
        weight_vector = parameter_vector[:self.n_weights]
        bias_vector = parameter_vector[self.n_weights:]
        return weight_vector, bias_vector
    
    def _reshape_weights(self, weight_vector: np.ndarray) -> List[np.ndarray]:
        """
        Convert flat weight vector to structured weight matrices.
        
        Args:
            weight_vector: Flat vector containing all weights
            
        Returns:
            List of weight matrices, one per layer
        """
        weights = []
        start_index = 0
        
        for i in range(len(self.network_shape) - 1):
            layer_size = self.network_shape[i] * self.network_shape[i + 1]
            end_index = start_index + layer_size
            
            layer_weights = weight_vector[start_index:end_index].reshape(
                self.network_shape[i], self.network_shape[i + 1]
            )
            weights.append(layer_weights)
            start_index = end_index
        
        return weights
    
    def _reshape_biases(self, bias_vector: np.ndarray) -> List[np.ndarray]:
        """
        Convert flat bias vector to structured bias vectors.
        
        Args:
            bias_vector: Flat vector containing all biases
            
        Returns:
            List of bias vectors, one per layer (excluding input layer)
        """
        biases = []
        start_index = 0
        
        for i in range(1, len(self.network_shape)):
            layer_size = self.network_shape[i]
            end_index = start_index + layer_size
            
            layer_biases = bias_vector[start_index:end_index]
            biases.append(layer_biases)
            start_index = end_index
        
        return biases
    
    def _calculate_parameter_counts(self):
        """Calculate and store all parameter counts for the network."""
        self.n_weights = sum(
            self.network_shape[i] * self.network_shape[i+1] 
            for i in range(len(self.network_shape) - 1)
        )
        self.n_biases = sum(self.network_shape[1:])
        self.total_parameters = self.n_weights + self.n_biases