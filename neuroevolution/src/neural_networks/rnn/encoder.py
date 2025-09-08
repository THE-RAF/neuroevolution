"""
Utilities for converting between parameter vectors and RNN network parameters.
"""
import numpy as np
from typing import List, Tuple

class RNNParameterEncoder:
    """
    Converts between flat parameter vectors and RNN network parameters.
    
    Main API:
    - encode_rnn_parameters_to_vector(wxh, whh, why, bh, by) → parameter_vector
    - decode_vector_to_rnn_parameters(parameter_vector) → (wxh, whh, why, bh, by)
    
    Parameter Vector Layout: [Wxh_flat, Whh_flat, Why_flat, bh, by]
    
    Example for RNN(input=3, hidden=5, output=2):
    - Wxh: 3×5 matrix (15 params)
    - Whh: 5×5 matrix (25 params)  
    - Why: 5×2 matrix (10 params)
    - bh: 5 biases (5 params)
    - by: 2 biases (2 params)
    - Total: 57 parameters in vector
    """
    
    def __init__(self, network_shape: List[int]):
        """
        Initialize encoder for specific RNN architecture.
        
        Args:
            network_shape: RNN shape [input_size, hidden_size, output_size]
        """
        if len(network_shape) != 3:
            raise ValueError("RNN currently supports only single hidden layer: [input_size, hidden_size, output_size].")
        
        self.network_shape = network_shape
        self.input_size = network_shape[0]
        self.hidden_size = network_shape[1]
        self.output_size = network_shape[2]
        self._calculate_parameter_counts()
    
    def encode_rnn_parameters_to_vector(self, 
                                      wxh: np.ndarray, 
                                      whh: np.ndarray, 
                                      why: np.ndarray,
                                      bh: np.ndarray, 
                                      by: np.ndarray) -> np.ndarray:
        """
        Convert structured RNN parameters to flat parameter vector.
        
        Args:
            wxh: Input-to-hidden weights (input_size × hidden_size)
            whh: Hidden-to-hidden weights (hidden_size × hidden_size)
            why: Hidden-to-output weights (hidden_size × output_size)
            bh: Hidden bias vector (hidden_size,)
            by: Output bias vector (output_size,)
            
        Returns:
            Flat parameter vector containing all RNN parameters
        """
        # Flatten all matrices and vectors
        wxh_flat = wxh.flatten()
        whh_flat = whh.flatten()
        why_flat = why.flatten()
        bh_flat = bh.flatten()
        by_flat = by.flatten()
        
        # Concatenate in order: [Wxh, Whh, Why, bh, by]
        return np.concatenate([wxh_flat, whh_flat, why_flat, bh_flat, by_flat])
    
    def decode_vector_to_rnn_parameters(self, parameter_vector: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Convert flat parameter vector to structured RNN parameters.
        
        Args:
            parameter_vector: Flat vector containing all RNN parameters
            
        Returns:
            Tuple of (wxh, whh, why, bh, by)
        """
        if len(parameter_vector) != self.total_parameters:
            raise ValueError(f"Expected {self.total_parameters} parameters, got {len(parameter_vector)}")
        
        # Split parameter vector into components
        start_idx = 0
        
        # Extract Wxh
        end_idx = start_idx + self.n_wxh
        wxh = parameter_vector[start_idx:end_idx].reshape(self.input_size, self.hidden_size)
        start_idx = end_idx
        
        # Extract Whh  
        end_idx = start_idx + self.n_whh
        whh = parameter_vector[start_idx:end_idx].reshape(self.hidden_size, self.hidden_size)
        start_idx = end_idx
        
        # Extract Why
        end_idx = start_idx + self.n_why
        why = parameter_vector[start_idx:end_idx].reshape(self.hidden_size, self.output_size)
        start_idx = end_idx
        
        # Extract bh
        end_idx = start_idx + self.n_bh
        bh = parameter_vector[start_idx:end_idx]
        start_idx = end_idx
        
        # Extract by
        end_idx = start_idx + self.n_by
        by = parameter_vector[start_idx:end_idx]
        
        return wxh, whh, why, bh, by
    
    def _calculate_parameter_counts(self):
        """Calculate and store all parameter counts for the RNN."""
        self.n_wxh = self.input_size * self.hidden_size
        self.n_whh = self.hidden_size * self.hidden_size
        self.n_why = self.hidden_size * self.output_size
        self.n_bh = self.hidden_size
        self.n_by = self.output_size
        self.total_parameters = self.n_wxh + self.n_whh + self.n_why + self.n_bh + self.n_by