"""
Main neuroevolution implementation using genetic algorithms.
"""
import numpy as np
from typing import Callable, List, Optional, Dict, Any
from genetic_algorithm import optimize

from .neural_networks import FeedForwardNetwork, FeedForwardParameterEncoder
from .neural_networks.rnn.network import RNNNetwork
from .neural_networks.rnn.encoder import RNNParameterEncoder

class NeuroEvolution:
    """
    Optimize neural network parameters using genetic algorithms.
    
    This class handles the conversion between neural network parameters
    and genetic algorithm parameter vectors, providing a clean interface
    for evolving neural networks.
    
    This is an internal implementation class - users should use the
    train_network() function from the main module.
    """
    
    def __init__(self, 
                 network_shape: List[int],
                 activation_function: Callable,
                 fitness_function: Callable,
                 parameter_bounds: List[float] = [-2, 2],
                 output_activation_function: Optional[Callable] = None):
        """
        Initialize neuroevolution.
        
        Args:
            network_shape: List of layer sizes [input, hidden1, hidden2, ..., output]
            activation_function: Activation function to use for hidden layers
            fitness_function: Function that takes a FeedForwardNetwork and returns fitness
            parameter_bounds: [min, max] bounds for all network parameters
            output_activation_function: Optional activation function for output layer
        """
        self.network_shape = network_shape
        self.activation_function = activation_function
        self.output_activation_function = output_activation_function
        self.fitness_function = fitness_function
        self.parameter_bounds = parameter_bounds
        
        # Initialize parameter encoder
        self.encoder = FeedForwardParameterEncoder(network_shape)
    
    def _parameter_fitness_function(self, parameter_vector: np.ndarray) -> float:
        """
        Fitness function that takes parameter vector and returns fitness.
        
        This is the bridge between the GA (which works with parameter vectors)
        and the user's fitness function (which works with neural networks).
        
        Args:
            parameter_vector: Flat parameter vector from GA
            
        Returns:
            Fitness value
        """
        # Convert parameter vector to neural network
        network = self.create_network_from_flat_vector(parameter_vector)
        
        # Evaluate network using user's fitness function
        return self.fitness_function(network)
    
    def create_network_from_flat_vector(self, parameter_vector: np.ndarray) -> FeedForwardNetwork:
        """
        Create a neural network from a parameter vector.
        
        Args:
            parameter_vector: Flat parameter vector
            
        Returns:
            FeedForwardNetwork instance
        """
        weights, biases = self.encoder.decode_vector_to_nn_parameters(parameter_vector)
        
        return FeedForwardNetwork(
            shape=self.network_shape,
            activation_function=self.activation_function,
            weights=weights,
            biases=biases,
            output_activation_function=self.output_activation_function
        )
    
    def optimize_nn(self, 
                 population_size: int = 100,
                 generations: int = 200,
                 crossover_rate: float = 0.8,
                 mutation_rate: float = 0.1,
                 selection_method: str = 'tournament',
                 tournament_k: int = 3,
                 elitism_number: int = 1,
                 hard_to_soft_mutation_ratio: float = 0.5,
                 soft_mutation_range = (0.9, 1.1)) -> Dict[str, Any]:
        """
        Optimize the neural network using genetic algorithm.
        
        Args:
            population_size: Number of networks in the population
            generations: Number of generations to evolve
            crossover_rate: Probability of crossover (0.0 to 1.0)
            mutation_rate: Probability of mutation (0.0 to 1.0)
            selection_method: 'tournament' or 'roulette'
            tournament_k: Tournament size for tournament selection
            elitism_number: Number of best networks to preserve each generation
            hard_to_soft_mutation_ratio: Ratio of hard vs soft mutations (0.0 to 1.0)
            soft_mutation_range: (min, max) multiplier range for soft mutations
            
        Returns:
            Dict containing optimization results with best network
        """
        # Use the genetic algorithm to optimize parameters
        result = optimize(
            fitness_function=self._parameter_fitness_function,
            num_parameters=self.encoder.total_parameters,
            parameter_bounds=self.parameter_bounds,
            population_size=population_size,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            selection_method=selection_method,
            tournament_k=tournament_k,
            elitism_number=elitism_number,
            hard_to_soft_mutation_ratio=hard_to_soft_mutation_ratio,
            soft_mutation_range=soft_mutation_range
        )
        
        # Convert best solution to neural network
        best_network = self.create_network_from_flat_vector(result['best_solution'])
        
        # Add network-specific information to result
        result['best_network'] = best_network
        result['network_shape'] = self.network_shape
        result['total_parameters'] = self.encoder.total_parameters
        
        return result


class NeuroEvolutionRNN:
    """
    Optimize RNN network parameters using genetic algorithms.
    
    This class handles the conversion between RNN parameters
    and genetic algorithm parameter vectors, providing a clean interface
    for evolving RNN networks.
    
    This is an internal implementation class - users should use the
    train_rnn_network() function from the main module.
    """
    
    def __init__(self, 
                 network_shape: List[int],
                 activation_function: Callable,
                 fitness_function: Callable,
                 parameter_bounds: List[float] = [-2, 2],
                 output_activation_function: Optional[Callable] = None):
        """
        Initialize RNN neuroevolution.
        
        Args:
            network_shape: RNN shape [input_size, hidden_size, output_size]
            activation_function: Activation function for hidden layer
            fitness_function: Function that takes an RNNNetwork and returns fitness
            parameter_bounds: [min, max] bounds for all network parameters
            output_activation_function: Optional activation function for output layer
        """
        self.network_shape = network_shape
        self.activation_function = activation_function
        self.output_activation_function = output_activation_function
        self.fitness_function = fitness_function
        self.parameter_bounds = parameter_bounds
        
        # Initialize parameter encoder
        self.encoder = RNNParameterEncoder(network_shape)
    
    def _parameter_fitness_function(self, parameter_vector: np.ndarray) -> float:
        """
        Fitness function that takes parameter vector and returns fitness.
        
        This is the bridge between the GA (which works with parameter vectors)
        and the user's fitness function (which works with RNN networks).
        
        Args:
            parameter_vector: Flat parameter vector from GA
            
        Returns:
            Fitness value
        """
        # Convert parameter vector to RNN network
        rnn_network = self.create_rnn_from_flat_vector(parameter_vector)
        
        # Evaluate network using user's fitness function
        return self.fitness_function(rnn_network)
    
    def create_rnn_from_flat_vector(self, parameter_vector: np.ndarray) -> RNNNetwork:
        """
        Create an RNN network from a parameter vector.
        
        Args:
            parameter_vector: Flat parameter vector
            
        Returns:
            RNNNetwork instance
        """
        wxh, whh, why, bh, by = self.encoder.decode_vector_to_rnn_parameters(parameter_vector)
        
        return RNNNetwork(
            shape=self.network_shape,
            activation_function=self.activation_function,
            output_activation_function=self.output_activation_function,
            wxh=wxh,
            whh=whh,
            why=why,
            bh=bh,
            by=by
        )
    
    def optimize_rnn(self, 
                     population_size: int = 100,
                     generations: int = 200,
                     crossover_rate: float = 0.8,
                     mutation_rate: float = 0.1,
                     selection_method: str = 'tournament',
                     tournament_k: int = 3,
                     elitism_number: int = 1,
                     hard_to_soft_mutation_ratio: float = 0.5,
                     soft_mutation_range = (0.9, 1.1)) -> Dict[str, Any]:
        """
        Optimize the RNN network using genetic algorithm.
        
        Args:
            population_size: Number of networks in the population
            generations: Number of generations to evolve
            crossover_rate: Probability of crossover (0.0 to 1.0)
            mutation_rate: Probability of mutation (0.0 to 1.0)
            selection_method: 'tournament' or 'roulette'
            tournament_k: Tournament size for tournament selection
            elitism_number: Number of best networks to preserve each generation
            hard_to_soft_mutation_ratio: Ratio of hard vs soft mutations (0.0 to 1.0)
            soft_mutation_range: (min, max) multiplier range for soft mutations
            
        Returns:
            Dict containing optimization results with best RNN network
        """
        # Use the genetic algorithm to optimize parameters
        result = optimize(
            fitness_function=self._parameter_fitness_function,
            num_parameters=self.encoder.total_parameters,
            parameter_bounds=self.parameter_bounds,
            population_size=population_size,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            selection_method=selection_method,
            tournament_k=tournament_k,
            elitism_number=elitism_number,
            hard_to_soft_mutation_ratio=hard_to_soft_mutation_ratio,
            soft_mutation_range=soft_mutation_range
        )
        
        # Convert best solution to RNN network
        best_rnn = self.create_rnn_from_flat_vector(result['best_solution'])
        
        # Add RNN-specific information to result
        result['best_network'] = best_rnn
        result['network_shape'] = self.network_shape
        result['total_parameters'] = self.encoder.total_parameters
        
        return result
