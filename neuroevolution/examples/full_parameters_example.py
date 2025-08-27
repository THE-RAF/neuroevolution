"""
Complete Parameters Example.

Demonstrates all available parameters in train_network() function.
Shows how to use every option for maximum control over the evolution process.
"""
import numpy as np
from neuroevolution import train_network

# Simple data: approximate f(x) = sin(x)
X_train = np.linspace(0, np.pi, 20).reshape(-1, 1)
y_train = np.sin(X_train)

def fitness_function(network):
    """Fitness function with some noise tolerance."""
    predictions = np.array([network.feedforward(x) for x in X_train])
    mse = np.mean((predictions.flatten() - y_train.flatten()) ** 2)
    return -mse

# Train network using ALL available parameters
result = train_network(
    # Required parameters
    fitness_function=fitness_function,
    network_shape=[1, 6, 4, 1],                    # Input -> Hidden1 -> Hidden2 -> Output
    activation_function='relu',                     # Hidden layers use ReLU
    
    # GA parameters
    population_size=50,                             # Number of networks per generation
    generations=100,                                # Number of evolution cycles
    parameter_bounds=[-3, 3],                       # Range for network parameters
    
    # Evolution operators
    crossover_rate=0.75,                           # 75% chance of crossover
    mutation_rate=0.15,                            # 15% chance of mutation
    selection_method='tournament',                  # Tournament vs roulette selection
    tournament_k=4,                                # Tournament size (if using tournament)
    elitism_number=2,                              # Keep 2 best networks each generation
    
    # Mutation parameters
    hard_to_soft_mutation_ratio=0.3,               # 30% hard mutations, 70% soft
    soft_mutation_range=(0.8, 1.2),               # Soft mutation multiplier range
    
    # Output and visualization
    output_activation_function='tanh',              # Output layer uses tanh (different from hidden)
    plot_training_history=True                      # Show fitness evolution plot
)

# Display comprehensive results
print(f"Training completed successfully!")
print(f"Network architecture: {result['network_shape']}")
print(f"Total parameters optimized: {result['total_parameters']}")
print(f"Generations completed: {result['generations']}")
print(f"Best fitness achieved: {result['best_fitness']:.4f}")
print(f"Final MSE: {-result['best_fitness']:.4f}")

# Test the evolved network
best_network = result['best_network']
test_values = [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi]

print("\nNetwork predictions vs expected:")
print("x      | sin(x)  | Network | Error")
print("-------|---------|---------|-------")
for x in test_values:
    expected = np.sin(x)
    prediction = best_network.feedforward(np.array([[x]]))[0][0]
    error = abs(prediction - expected)
    print(f"{x:6.2f} | {expected:7.3f} | {prediction:7.3f} | {error:.3f}")

print(f"\nFitness evolution summary:")
print(f"Initial best fitness: {result['best_fitnesses'][0]:.4f}")
print(f"Final best fitness: {result['best_fitnesses'][-1]:.4f}")
print(f"Total improvement: {result['best_fitnesses'][-1] - result['best_fitnesses'][0]:.4f}")
