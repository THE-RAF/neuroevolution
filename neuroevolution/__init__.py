"""
Neuroevolution - Neural Network Optimization using Genetic Algorithms

A clean, professional neuroevolution implementation that builds on the genetic-algorithm 
package to optimize neural network parameters using evolutionary strategies.

Simple API - just like genetic_algorithm.optimize():
    from neuroevolution import train_network
    
    def fitness_function(network):
        # Test network performance and return fitness score
        return score
    
    # Ultra-clean interface - no imports needed!
    result = train_network(
        fitness_function=fitness_function,
        network_shape=[4, 10, 10, 2],
        activation_function='tanh',  # Just the string name
        population_size=100,
        generations=200,
        plot_training_history=True
    )
    
    best_network = result['best_network']
    print(f"Best fitness: {result['best_fitness']}")

Available activation functions:
    'relu', 'tanh', 'sigmoid', 'bounded_relu', 'linear'
    
Advanced usage (save/load networks):
    from neuroevolution import save_network, load_network
    
    save_network(best_network, 'my_network.pkl')
    loaded_net = load_network('my_network.pkl')
"""

from typing import List, Callable, Dict, Any, Union
from .src.neuroevolution import NeuroEvolution, NeuroEvolutionRNN
from .src.neural_networks.activation_functions import get_activation_function
from .src.save_load_networks import save_network, load_network

def train_network(
    fitness_function: Callable,
    network_shape: List[int],
    activation_function: Union[str, Callable],
    population_size: int = 100,
    generations: int = 200,
    parameter_bounds: List[float] = [-2, 2],
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.1,
    selection_method: str = 'tournament',
    tournament_k: int = 3,
    elitism_number: int = 1,
    hard_to_soft_mutation_ratio: float = 0.5,
    soft_mutation_range = (0.9, 1.1),
    plot_training_history: bool = False,
    output_activation_function: Union[str, Callable, None] = None
) -> Dict[str, Any]:
    """
    Train a neural network using genetic algorithms.
    
    This function provides a simple interface for neuroevolution, similar to
    the genetic_algorithm.optimize() function. It handles all the complexity
    of parameter encoding, GA setup, and result formatting internally.
    
    Args:
        fitness_function: Function that takes a FeedForwardNetwork and returns fitness (float)
        network_shape: List of layer sizes [input, hidden1, hidden2, ..., output]
        activation_function: Activation function name ('relu', 'tanh', 'sigmoid', 'bounded_relu', 'linear') 
                            or custom function for hidden layers
        population_size: Number of networks in the population
        generations: Number of generations to evolve
        parameter_bounds: [min, max] bounds for all network parameters
        crossover_rate: Probability of crossover (0.0 to 1.0)
        mutation_rate: Probability of mutation (0.0 to 1.0)
        selection_method: 'tournament' or 'roulette'
        tournament_k: Tournament size for tournament selection
        elitism_number: Number of best networks to preserve each generation
        hard_to_soft_mutation_ratio: Ratio of hard vs soft mutations (0.0 to 1.0)
        soft_mutation_range: (min, max) multiplier range for soft mutations
        plot_training_history: Whether to automatically plot fitness evolution
        output_activation_function: Optional activation function for output layer (if None, uses activation_function)
    
    Returns:
        Dict containing:
            - 'best_network': Best FeedForwardNetwork found
            - 'best_fitness': Best fitness achieved
            - 'best_fitnesses': List of best fitness per generation
            - 'mean_fitnesses': List of mean fitness per generation  
            - 'min_fitnesses': List of minimum fitness per generation
            - 'generations': Number of generations completed
            - 'network_shape': Original network shape
            - 'total_parameters': Number of parameters optimized
    """
    # Convert string activation to function if needed
    if isinstance(activation_function, str):
        activation_function = get_activation_function(activation_function)
    
    # Convert string output activation to function if needed
    if isinstance(output_activation_function, str):
        output_activation_function = get_activation_function(output_activation_function)
    
    # Create neuroevolution instance (internal only)
    ne = NeuroEvolution(
        network_shape=network_shape,
        activation_function=activation_function,
        fitness_function=fitness_function,
        parameter_bounds=parameter_bounds,
        output_activation_function=output_activation_function
    )
    
    # Run optimization
    result = ne.optimize_nn(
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
    
    # Plot training history if requested
    if plot_training_history:
        from genetic_algorithm import plot_fitness_history
        plot_fitness_history(result, title="Neuroevolution Training History")
    
    return result

def train_rnn_network(
    fitness_function: Callable,
    network_shape: List[int],
    activation_function: Union[str, Callable] = 'tanh',
    output_activation_function: Union[str, Callable, None] = None,
    population_size: int = 100,
    generations: int = 200,
    parameter_bounds: List[float] = [-2, 2],
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.1,
    selection_method: str = 'tournament',
    tournament_k: int = 3,
    elitism_number: int = 1,
    hard_to_soft_mutation_ratio: float = 0.5,
    soft_mutation_range = (0.9, 1.1),
    plot_training_history: bool = False
) -> Dict[str, Any]:
    """
    Train an RNN network using genetic algorithms.
    
    This function provides a simple interface for RNN neuroevolution, similar to
    the train_network() function but for recurrent neural networks.
    
    Args:
        fitness_function: Function that takes an RNNNetwork and returns fitness (float)
        network_shape: RNN shape [input_size, hidden_size, output_size]
        activation_function: Activation function name ('relu', 'tanh', 'sigmoid', 'bounded_relu', 'linear') 
                            or custom function for hidden layer
        output_activation_function: Optional activation function for output layer (if None, uses activation_function)
        population_size: Number of networks in the population
        generations: Number of generations to evolve
        parameter_bounds: [min, max] bounds for all network parameters
        crossover_rate: Probability of crossover (0.0 to 1.0)
        mutation_rate: Probability of mutation (0.0 to 1.0)
        selection_method: 'tournament' or 'roulette'
        tournament_k: Tournament size for tournament selection
        elitism_number: Number of best networks to preserve each generation
        hard_to_soft_mutation_ratio: Ratio of hard vs soft mutations (0.0 to 1.0)
        soft_mutation_range: (min, max) multiplier range for soft mutations
        plot_training_history: Whether to automatically plot fitness evolution
    
    Returns:
        Dict containing:
            - 'best_network': Best RNNNetwork found
            - 'best_fitness': Best fitness achieved
            - 'best_fitnesses': List of best fitness per generation
            - 'mean_fitnesses': List of mean fitness per generation  
            - 'min_fitnesses': List of minimum fitness per generation
            - 'generations': Number of generations completed
            - 'network_shape': RNN architecture [input, hidden, output]
            - 'total_parameters': Number of parameters optimized
    """
    # Convert string activation to function if needed
    if isinstance(activation_function, str):
        activation_function = get_activation_function(activation_function)
    
    # Convert string output activation to function if needed
    if isinstance(output_activation_function, str):
        output_activation_function = get_activation_function(output_activation_function)
    
    # Create RNN neuroevolution instance (internal only)
    rnn_ne = NeuroEvolutionRNN(
        network_shape=network_shape,
        activation_function=activation_function,
        fitness_function=fitness_function,
        parameter_bounds=parameter_bounds,
        output_activation_function=output_activation_function
    )
    
    # Run optimization
    result = rnn_ne.optimize_rnn(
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
    
    # Plot training history if requested
    if plot_training_history:
        from genetic_algorithm import plot_fitness_history
        plot_fitness_history(result, title="RNN Neuroevolution Training History")
    
    return result

__all__ = [
    'train_network',
    'train_rnn_network',
    'save_network', 
    'load_network'
]
