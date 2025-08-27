"""
Neural network implementations for neuroevolution.

Available network types:
- feedforward: Feed-forward neural networks
"""

from .feedforward.network import FeedForwardNetwork
from .feedforward.encoder import FeedForwardParameterEncoder

__all__ = [
    'FeedForwardNetwork',
    'FeedForwardParameterEncoder'
]
