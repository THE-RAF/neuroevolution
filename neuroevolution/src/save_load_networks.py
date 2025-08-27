"""
Save and load functionality for neural networks.
"""
import pickle
import os
from typing import Union
from .neural_networks import FeedForwardNetwork

def save_network(network: FeedForwardNetwork, filename: str) -> None:
    """
    Save a neural network to a pickle file.
    
    Args:
        network: FeedForwardNetwork to save
        filename: Path to save file
    """
    with open(filename, 'wb') as f:
        pickle.dump(network, f)

def load_network(filename: str) -> Union[FeedForwardNetwork, None]:
    """
    Load a neural network from a pickle file.
    
    Args:
        filename: Path to load file
        
    Returns:
        FeedForwardNetwork if successful, None if file doesn't exist
    """
    if not os.path.exists(filename):
        print(f'Network file {filename} does not exist')
        return None
    
    with open(filename, 'rb') as f:
        return pickle.load(f)
