"""
RNN network implementation for neuroevolution.
"""
import numpy as np
from copy import deepcopy
from typing import List, Callable, Optional

class RNNNetwork:
    """
    A vanilla RNN with internal state management.
    
    Designed for neuroevolution with clean API for RL applications.
    Hidden state is managed internally - no manual state passing required.
    
    Architecture:
        input -> Wxh -> hidden_state -> Why -> output
                  ^           |
                  |___ Whh <__|
    
    Parameters:
        Wxh: input_to_hidden weights (input_size × hidden_size)
        Whh: hidden_to_hidden weights (hidden_size × hidden_size) 
        Why: hidden_to_output weights (hidden_size × output_size)
        bh: hidden bias (hidden_size,)
        by: output bias (output_size,)
    
    Usage:
        rnn = RNNNetwork(input_size=4, hidden_size=10, output_size=2)
        
        # RL-style usage
        rnn.reset_hidden_state()
        for step in episode:
            action = rnn.forward_single(observation)
            
        # Sequence processing
        outputs = rnn.forward_sequence(sequence)
    """
    
    def __init__(self, 
                 shape: List[int],
                 activation_function: Callable,
                 output_activation_function: Optional[Callable] = None,
                 wxh: Optional[np.ndarray] = None,
                 whh: Optional[np.ndarray] = None,
                 why: Optional[np.ndarray] = None,
                 bh: Optional[np.ndarray] = None,
                 by: Optional[np.ndarray] = None):
        """
        Initialize RNN network.
        
        Args:
            shape: Network shape [input_size, hidden_size, output_size]
            activation_function: Activation function for hidden layer
            output_activation_function: Optional activation for output layer
            wxh, whh, why, bh, by: Optional pre-computed parameters
        """
        if len(shape) != 3:
            raise ValueError("RNN currently supports only single hidden layer: [input_size, hidden_size, output_size]. Multi-layer RNNs coming in future versions.")
        
        self.shape = shape
        self.input_size = shape[0]
        self.hidden_size = shape[1]
        self.output_size = shape[2]
        self.activation_function = activation_function
        self.output_activation_function = output_activation_function if output_activation_function is not None else activation_function
        
        # Initialize parameters
        if all(param is not None for param in [wxh, whh, why, bh, by]):
            self.wxh = wxh
            self.whh = whh  
            self.why = why
            self.bh = bh
            self.by = by
        else:
            # Random initialization with standard bounds
            self.wxh = np.random.uniform(-1, 1, size=(self.input_size, self.hidden_size))
            self.whh = np.random.uniform(-1, 1, size=(self.hidden_size, self.hidden_size))
            self.why = np.random.uniform(-1, 1, size=(self.hidden_size, self.output_size))
            self.bh = np.random.uniform(-1, 1, size=self.hidden_size)
            self.by = np.random.uniform(-1, 1, size=self.output_size)
        
        # Initialize hidden state
        self.hidden_state = np.zeros(self.hidden_size)
    
    def forward_single(self, input_step: np.ndarray) -> np.ndarray:
        """
        Process single timestep and update internal hidden state.
        
        Perfect for RL: action = rnn.forward_single(observation)
        
        Args:
            input_step: Input vector for this timestep
            
        Returns:
            Output vector for this timestep
        """
        # Ensure input is 1D
        if input_step.ndim == 2 and input_step.shape[0] == 1:
            input_step = input_step[0]
        
        # RNN cell computation
        # h_t = activation(x_t @ Wxh + h_{t-1} @ Whh + bh)
        hidden_input = input_step @ self.wxh + self.hidden_state @ self.whh + self.bh
        self.hidden_state = self.activation_function(hidden_input)
        
        # Output computation
        # y_t = output_activation(h_t @ Why + by)
        output = self.output_activation_function(self.hidden_state @ self.why + self.by)
        
        return output
    
    def forward_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """
        Process entire sequence and return all outputs.
        
        Resets hidden state at start, then processes each timestep.
        
        Args:
            sequence: Input sequence (sequence_length × input_size)
            
        Returns:
            Output sequence (sequence_length × output_size)
        """
        # Reset hidden state for new sequence
        self.reset_hidden_state()
        
        outputs = []
        for timestep in sequence:
            output = self.forward_single(timestep)
            outputs.append(output)
        
        return np.array(outputs)
    
    def reset_hidden_state(self) -> None:
        """Reset hidden state to zeros. Call before new sequence/episode."""
        self.hidden_state = np.zeros(self.hidden_size)
    
    def get_total_parameters(self) -> int:
        """Get total number of parameters in the network."""
        return (self.input_size * self.hidden_size +      # Wxh
                self.hidden_size * self.hidden_size +     # Whh  
                self.hidden_size * self.output_size +     # Why
                self.hidden_size +                        # bh
                self.output_size)                         # by