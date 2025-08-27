"""
Simple regression example using neuroevolution.

Evolves a neural network to approximate the function f(x) = x^2.
"""
import numpy as np
from neuroevolution import train_network

# Generate training data: f(x) = x^2
X_train = np.linspace(-2, 2, 50).reshape(-1, 1)
y_train = X_train ** 2

def fitness_function(network):
    """Evaluate network on regression task."""
    predictions = np.array([network.feedforward(x) for x in X_train])
    mse = np.mean((predictions.flatten() - y_train.flatten()) ** 2)
    return -mse  # Minimize MSE

result = train_network(
    fitness_function=fitness_function,
    network_shape=[1, 8, 1],
    activation_function='tanh',
    output_activation_function='linear',
    population_size=30,
    generations=100
)

# Test the evolved network
best_network = result['best_network']
test_x = 1.5
prediction = best_network.feedforward(np.array([[test_x]]))
expected = test_x ** 2

print(f"Best MSE: {-result['best_fitness']:.4f}")
print(f"f({test_x}) = {prediction[0][0]:.3f}")
print(f"Expected: {expected:.3f}")
