# Neuroevolution - Neural Network Evolution using Genetic Algorithms

A clean, professional neuroevolution implementation that uses genetic algorithms to optimize neural network parameters.

## Features

- **Simple API**: Single `train_network()` and `train_rnn_network()` functions with sensible defaults
- **Flexible Architecture**: Configure network shapes, activation functions, and evolution parameters
- **Multiple Network Types**: Feedforward and Recurrent Neural Networks (RNNs)
- **Multiple Activation Functions**: ReLU, Tanh, Sigmoid, Bounded ReLU, and Linear activations
- **Separate Output Activation**: Different activation functions for hidden and output layers
- **Built-in Visualization**: Automatic fitness tracking and plotting via genetic-algorithm
- **Save/Load Networks**: Persistent network storage and retrieval

## Quick Start

```python
from neuroevolution import train_network
import numpy as np

# XOR problem data
X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_train = np.array([[0], [1], [1], [0]])

def fitness_function(network):
    # Evaluate network performance and return fitness score
    total_fitness = 0
    for i in range(len(X_train)):
        prediction = network.feedforward(X_train[i].reshape(1, -1))
        target = y_train[i, 0]
        if target == 1:
            total_fitness += prediction[0, 0]  # Want high probability
        else:
            total_fitness += 1 - prediction[0, 0]  # Want low probability
    return total_fitness

# Train neural network
result = train_network(
    fitness_function=fitness_function,
    network_shape=[2, 8, 1],  # 2 inputs, 8 hidden, 1 output
    activation_function='tanh',
    output_activation_function='sigmoid',
    population_size=100,
    generations=200,
    plot_training_history=True  # Shows fitness evolution plot
)

best_network = result['best_network']
print(f"Best fitness: {result['best_fitness']}")
```

### RNN Example

```python
from neuroevolution import train_rnn_network
import numpy as np

# Sine wave sequence data
length = 30
t = np.linspace(0, length * 0.1 * 2 * np.pi, length + 1)
wave = np.sin(t)
input_seq = wave[:-1].reshape(-1, 1)
target_seq = wave[1:].reshape(-1, 1)

def fitness_function(rnn_network):
    # Evaluate RNN performance and return fitness score
    predictions = rnn_network.forward_sequence(input_seq)
    mse = np.mean((predictions - target_seq) ** 2)
    return 1.0 / (1.0 + mse * 100)

# Train RNN
result = train_rnn_network(
    fitness_function=fitness_function,
    network_shape=[1, 12, 1],  # input, hidden, output
    activation_function='tanh',
    output_activation_function='linear',
    population_size=100,
    generations=200,
    plot_training_history=True
)

best_rnn = result['best_network']
print(f"Best fitness: {result['best_fitness']}")
```

## Installation

Requires the genetic-algorithm module and standard scientific packages:

```bash
pip install git+https://github.com/THE-RAF/neuroevolution.git
```

## API Reference

### train_network()

Main feedforward neural network training function with the following parameters:

- `fitness_function`: Function to optimize (takes FeedForwardNetwork, returns float)
- `network_shape`: List of layer sizes [input, hidden1, hidden2, ..., output]
- `activation_function`: Activation function name or callable for hidden layers
- `population_size`: Number of networks in population (default: 100)
- `generations`: Number of generations to evolve (default: 200)
- `parameter_bounds`: `[min, max]` bounds for all network parameters (default: [-2, 2])
- `crossover_rate`: Probability of crossover (default: 0.8)
- `mutation_rate`: Probability of mutation (default: 0.1)
- `selection_method`: `'tournament'` or `'roulette'` (default: 'tournament')
- `tournament_k`: Tournament size for tournament selection (default: 3)
- `elitism_number`: Number of best networks to preserve (default: 1)
- `hard_to_soft_mutation_ratio`: Ratio of hard vs soft mutations (default: 0.5)
- `soft_mutation_range`: `(min, max)` multiplier range for soft mutations (default: (0.9, 1.1))
- `plot_training_history`: Whether to automatically show fitness evolution plot (default: False)
- `output_activation_function`: Optional activation function for output layer (default: None, uses activation_function)

### train_rnn_network()

Main RNN training function with the following parameters:

- `fitness_function`: Function to optimize (takes RNNNetwork, returns float)
- `network_shape`: RNN shape [input_size, hidden_size, output_size]
- `activation_function`: Activation function name or callable for hidden layer
- `output_activation_function`: Optional activation function for output layer (default: None, uses activation_function)
- Other parameters same as `train_network()`

### Available Activation Functions

String names that can be used for `activation_function` and `output_activation_function`:

- `'relu'`: Rectified Linear Unit (max(0, x))
- `'tanh'`: Hyperbolic tangent
- `'sigmoid'`: Logistic sigmoid (1 / (1 + exp(-x)))
- `'bounded_relu'`: ReLU bounded between -1 and 1
- `'linear'`: Linear activation (identity function)

### Return Value

Returns a dictionary with:
- `'best_network'`: Best network found (FeedForwardNetwork or RNNNetwork)
- `'best_fitness'`: Best fitness value achieved
- `'best_fitnesses'`: List of best fitness per generation
- `'mean_fitnesses'`: List of mean fitness per generation  
- `'min_fitnesses'`: List of minimum fitness per generation
- `'generations'`: Number of generations completed
- `'network_shape'`: Original network architecture
- `'total_parameters'`: Number of parameters optimized

### Save/Load Functions

```python
from neuroevolution import save_network, load_network

# Save trained network
save_network(best_network, 'my_network.pkl')

# Load network later
loaded_network = load_network('my_network.pkl')
```

## Examples

The `examples/` directory contains focused examples showing different features:

- `simple_regression_example.py`: Basic regression with function approximation
- `xor_classification_example.py`: Classic XOR problem with decision surface visualization
- `full_parameters_example.py`: Comprehensive parameter usage demonstration
- `save_load_example.py`: Network persistence functionality
- `simple_rnn_example.py`: Basic RNN sequence prediction
- `rnn_rl_usage_example.py`: RNN with RL-style single-step processing
- `rnn_save_load_example.py`: RNN persistence functionality

Run any example with:
```bash
python -m neuroevolution.examples.simple_regression_example
```

## Algorithm Details

This neuroevolution implementation:

- **Parameter Encoding**: Converts neural network weights and biases to flat parameter vectors
- **Genetic Evolution**: Uses genetic-algorithm module to optimize parameter vectors
- **Network Decoding**: Reconstructs neural networks from evolved parameter vectors
- **Fitness Evaluation**: User-defined fitness function evaluates complete networks
- **Architecture Support**: Arbitrary feedforward and single-layer RNN shapes with configurable activations

## Network Architecture

### FeedForwardNetwork Structure

```python
network = FeedForwardNetwork(
    shape=[input_size, hidden1_size, hidden2_size, output_size],
    activation_function=tanh,  # Applied to hidden layers
    output_activation_function=sigmoid  # Applied to output layer
)

# Forward pass
output = network.feedforward(input_data)
```

### RNNNetwork Structure

```python
rnn = RNNNetwork(
    shape=[input_size, hidden_size, output_size],
    activation_function=tanh,  # Applied to hidden layer
    output_activation_function=linear  # Applied to output layer
)

# Sequence processing
outputs = rnn.forward_sequence(sequence)

# RL-style single-step processing
rnn.reset_hidden_state()
for step in episode:
    action = rnn.forward_single(observation)
```

### Parameter Layout

For network shape `[3, 5, 2]`:
- **Weights**: 3×5 matrix (15 params) + 5×2 matrix (10 params) = 25 weight parameters
- **Biases**: 5 biases + 2 biases = 7 bias parameters  
- **Total**: 32 parameters in optimization vector

## Algorithm Pseudocode

Here's a high-level overview of the neuroevolution process:

```
FUNCTION train_network/train_rnn_network(fitness_function, network_shape, activation_function, ...):
    1. VALIDATE all input parameters (shapes, activations, bounds, etc.)
    
    2. CREATE parameter encoder:
       - FeedForwardParameterEncoder OR RNNParameterEncoder for network_shape
       - Calculate total_parameters needed
    
    3. CREATE neuroevolution instance:
       - NeuroEvolution OR NeuroEvolutionRNN with network_shape, activations, fitness_function
       - Internal parameter_fitness_function bridges GA ↔ networks
    
    4. DEFINE parameter_fitness_function:
       a) DECODE parameter_vector → FeedForwardNetwork OR RNNNetwork
       b) EVALUATE network using user fitness_function
       c) RETURN fitness score
    
    5. RUN genetic algorithm:
       - Call optimize() from genetic-algorithm module
       - Optimize total_parameters within parameter_bounds
       - Use parameter_fitness_function as bridge
    
    6. DECODE best solution:
       - Convert best parameter_vector → best_network
       - Add network-specific metadata to results
    
    7. RETURN results dictionary:
       - best_network: FeedForwardNetwork OR RNNNetwork instance
       - fitness histories and evolution statistics
       - network architecture information

PARAMETER ENCODING/DECODING:
    FEEDFORWARD:
        ENCODE: weights_list + biases_list → flat_parameter_vector
        DECODE: flat_parameter_vector → weights_list + biases_list
    
    RNN:
        ENCODE: wxh + whh + why + bh + by → flat_parameter_vector
        DECODE: flat_parameter_vector → (wxh, whh, why, bh, by)

NETWORK FORWARD PASS:
    FEEDFORWARD:
        INPUT: input_data
        output = input_data
        
        FOR each hidden layer:
            output = activation_function(output @ weights[i] + biases[i])
        
        # Output layer with separate activation
        output = output_activation_function(output @ weights[-1] + biases[-1])
        
        RETURN output
    
    RNN:
        INPUT: input_step (single timestep) OR sequence (multiple timesteps)
        
        SINGLE STEP (forward_single):
            hidden_input = input_step @ wxh + hidden_state @ whh + bh
            hidden_state = activation_function(hidden_input)
            output = output_activation_function(hidden_state @ why + by)
            RETURN output
        
        SEQUENCE (forward_sequence):
            reset_hidden_state()
            FOR each timestep in sequence:
                output_t = forward_single(timestep)
            RETURN all_outputs

FITNESS EVALUATION BRIDGE:
    FUNCTION parameter_fitness_function(parameter_vector):
        network = decode_vector_to_network(parameter_vector)
        fitness = user_fitness_function(network)
        RETURN fitness
```

## License

This neuroevolution module is provided as-is for educational and research purposes.
